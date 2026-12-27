"""Newton: a body-frame external force keeps a fixed world direction across solver substeps.

A Crazyflie (one base body, four propeller bodies on revolute joints) hovers on forces applied
to the propeller bodies along their own z axis. A short push starts a rotation. After the push
the forces are symmetric again, so the rotation rate should hold.

Scenarios (``--scenario``):

``roll``  one propeller gets 20 % more force for 0.1 s. The drone then rotates about a
          horizontal axis, so the propeller forces act away from the centre of mass in a
          direction that turns with the drone.
``yaw``   a torque about the base body's z axis for 0.1 s. The drone then rotates about the
          direction of the propeller forces, so their world direction does not change.

By default the forces go through the asset's wrench composer, as in any Isaac Lab script.
With ``--per_substep`` they are instead added by a callback registered with
``register_state_force_callback``, which rotates them with the body pose of the current
substep. That is the behaviour a fix would give.

Run, from an Isaac Lab checkout::

    python repro.py --num_substeps 1
    python repro.py --num_substeps 4
    python repro.py --num_substeps 4 --per_substep

Only Newton is used. The propeller joints start at rest, so there is no gyroscopic effect.
"""

import argparse
from types import SimpleNamespace

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--num_substeps", type=int, default=4, help="Newton solver substeps per physics step.")
parser.add_argument("--scenario", choices=["roll", "yaw"], default="roll", help="Which push starts the rotation.")
parser.add_argument("--integrator", choices=["euler", "rk4", "implicitfast"], default="euler", help="MJWarp integrator.")
parser.add_argument(
    "--per_substep",
    action="store_true",
    help="Apply the forces from a state-force callback that rotates them with the current body pose.",
)
parser.add_argument("--sim_device", type=str, default="cuda:0", help="Simulation device, e.g. cuda:0 or cpu.")
add_launcher_args(parser)
args_cli = parser.parse_args()

import numpy as np
import torch
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

DT = 0.01  # physics step [s]
GRAVITY = 9.81  # [m/s^2]
STEPS = 500  # 5 s
PULSE_STEPS = range(50, 60)  # 0.5 s to 0.6 s
PULSE_FRACTION = 0.2  # roll: extra force on one propeller, as a fraction of hover
YAW_TORQUE = 1.0e-3  # yaw: torque about the base body's z axis [N m]
PRINT_AT_STEPS = (60, 100, 200, 500)
FIT_STEPS = (60, 300)  # the decay is fitted between 0.6 s and 3 s

# The Crazyflie config of Isaac Lab v3.1.0 (isaaclab_assets/robots/quadcopter.py), without the
# PhysX-only properties and with the propeller joints at rest.
CRAZYFLIE_CFG = ArticulationCfg(
    prim_path="/World/Origin.*/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/Bitcraze/Crazyflie/cf2x.usd",
        articulation_props=[NewtonArticulationCfg(self_collision_enabled=False)],
        copy_from_source=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5), joint_pos={".*": 0.0}, joint_vel={".*": 0.0}),
    actuators={"dummy": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=0.0, damping=0.0)},
)


@wp.kernel
def add_body_frame_wrench(
    body_q: wp.array(dtype=wp.transformf),
    model_body_ids: wp.array(dtype=wp.int32),
    force_b: wp.array(dtype=wp.vec3f),
    torque_b: wp.array(dtype=wp.vec3f),
    body_f: wp.array(dtype=wp.spatial_vectorf),
):
    """Add a body-frame force and torque at each body's centre of mass, using the current body rotation."""
    i = wp.tid()
    body = model_body_ids[i]
    rot = wp.transform_get_rotation(body_q[body])
    body_f[body] = body_f[body] + wp.spatial_vector(
        wp.quat_rotate(rot, force_b[i]), wp.quat_rotate(rot, torque_b[i]), wp.float32
    )


def build(cfg, sim):
    """Construct the object a config describes, on main and on v3.1.0."""
    try:
        return instantiate(cfg, sim)  # main: assets and scenes take the simulation context
    except TypeError:
        return instantiate(cfg)  # v3.1.0


def inertia_and_propeller_height(robot, prop_ids) -> tuple[np.ndarray, float]:
    """Inertia tensor of the whole drone about its centre of mass [kg m^2] and the mean height [m] of the
    propeller bodies' centres of mass above it.

    Must be called while the drone is upright with the joints at zero, so that the body frames
    are aligned with the world frame.
    """
    data = robot.data
    mass = data.body_mass.torch[0].detach().cpu().numpy().astype(np.float64)
    inertia = data.body_inertia.torch[0].detach().cpu().numpy().astype(np.float64).reshape(-1, 3, 3)
    com = (
        data.body_link_pos_w.torch[0].detach().cpu().numpy().astype(np.float64)
        + data.body_com_pos_b.torch[0].detach().cpu().numpy().astype(np.float64).reshape(len(mass), -1)[:, :3]
    )
    centre = (mass[:, None] * com).sum(0) / mass.sum()
    total = np.zeros((3, 3))
    for m, body_inertia, position in zip(mass, inertia, com):
        d = position - centre
        total += body_inertia + m * (d @ d * np.eye(3) - np.outer(d, d))
    return total, float((com[prop_ids].mean(0) - centre)[2])


def predicted_time_constant(inertia: np.ndarray, height: float, axis: np.ndarray, total_force: float) -> float:
    """First-order estimate [s] of the decay caused by a force direction that is stale on later substeps.

    Substep i of n uses the force direction of the start of the step and the body poses of
    i/n of a step later, so the direction is stale by ``lag = DT (n - 1) / (2 n)`` on average.
    The propeller forces sum to ``total_force`` along the stale body z axis and act at a mean
    ``height`` above the centre of mass along the current one. For a rotation rate ``w`` about
    a horizontal axis this is a torque ``-height total_force lag w``, so the rate decays with
    time constant ``I / (height total_force lag)``, with ``I`` the inertia about the rotation
    axis. Infinite with one substep.
    """
    lag = DT * (args_cli.num_substeps - 1) / (2 * args_cli.num_substeps)
    if lag == 0.0:
        return float("inf")
    return float(axis @ inertia @ axis) / (height * total_force * lag)


def main():
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(integrator=args_cli.integrator), num_substeps=args_cli.num_substeps
    )
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.sim_device, dt=DT, gravity=(0.0, 0.0, -GRAVITY), physics=physics)
    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=0.0)
    scene_cfg.world = AssetBaseCfg(prim_path="/World")

    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args_cli):
        sim = SimulationContext(sim_cfg)
        sim_utils.create_prim("/World/Origin1", "Xform", translation=(0.0, 0.0, 0.0))
        robot = build(CRAZYFLIE_CFG, sim)
        _scene = build(scene_cfg, sim)
        sim.reset()
        robot.update(DT)

        body_names = list(robot.body_names)
        prop_ids, prop_names = robot.find_bodies("m.*_prop")
        base_id = next(i for i in range(robot.num_bodies) if i not in prop_ids)
        mass = float(robot.data.body_mass.torch[0].sum())
        hover = mass * GRAVITY / len(prop_ids)
        print(f"[REPRO] bodies {body_names}, propellers {list(prop_names)}")
        inertia, height = inertia_and_propeller_height(robot, prop_ids)
        print(f"[REPRO] total mass {mass:.6f} kg, hover force per propeller {hover:.6f} N")
        print(
            f"[REPRO] principal inertias about the centre of mass {np.linalg.eigvalsh(inertia).tolist()} kg m^2,"
            f" propellers {height * 1000.0:.3f} mm above the centre of mass"
        )

        # body-frame force and torque per body, in the asset's body order
        forces = torch.zeros(robot.num_instances, robot.num_bodies, 3, device=robot.device)
        torques = torch.zeros_like(forces)

        if args_cli.per_substep:
            manager = sim.backend_manager
            labels = [str(label).rsplit("/", 1)[-1] for label in manager.backend.model.body_label]
            model_body_ids = wp.array([labels.index(name) for name in body_names], dtype=wp.int32, device=robot.device)
            force_b = wp.zeros(robot.num_bodies, dtype=wp.vec3f, device=robot.device)
            torque_b = wp.zeros(robot.num_bodies, dtype=wp.vec3f, device=robot.device)

            def apply_forces(state):
                wp.launch(
                    add_body_frame_wrench,
                    dim=robot.num_bodies,
                    inputs=[state.body_q, model_body_ids, force_b, torque_b],
                    outputs=[state.body_f],
                    device=robot.device,
                )

            manager.register_state_force_callback(apply_forces)

        rate_log = [float(robot.data.root_ang_vel_b.torch[0].norm())]
        axis = None
        for step in range(STEPS):
            forces.zero_()
            torques.zero_()
            forces[:, prop_ids, 2] = hover
            if step in PULSE_STEPS:
                if args_cli.scenario == "roll":
                    forces[:, prop_ids[0], 2] = (1.0 + PULSE_FRACTION) * hover
                else:
                    torques[:, base_id, 2] = YAW_TORQUE
            if args_cli.per_substep:
                wp.copy(force_b, wp.from_torch(forces[0].contiguous(), dtype=wp.vec3f))
                wp.copy(torque_b, wp.from_torch(torques[0].contiguous(), dtype=wp.vec3f))
            else:
                # is_global=False: forces and torques are given in each body's own frame
                robot.permanent_wrench_composer.set_forces_and_torques_index(
                    forces=forces, torques=torques, is_global=False
                )
            robot.write_data_to_sim()
            sim.step()
            robot.update(DT)
            ang_vel = robot.data.root_ang_vel_b.torch[0]
            rate_log.append(float(ang_vel.norm()))
            if step + 1 == PULSE_STEPS[-1] + 1:
                axis = (ang_vel / ang_vel.norm()).detach().cpu().numpy().astype(np.float64)

        tag = (
            f"scenario={args_cli.scenario} num_substeps={args_cli.num_substeps} integrator={args_cli.integrator}"
            f" forces={'state-force callback, per substep' if args_cli.per_substep else 'wrench composer'}"
        )
        rates = np.array(rate_log)
        summary = ", ".join(f"{n * DT:.1f} s: {rates[n]:.4f}" for n in PRINT_AT_STEPS)
        print(f"[REPRO] {tag}")
        print(f"[REPRO]   rotation axis after the push (base frame) {axis.round(4).tolist()}")
        print(f"[REPRO]   rotation rate [rad/s] at t = {summary}")

        # least-squares line through ln(rate) between the two fit times
        times = np.arange(FIT_STEPS[0], FIT_STEPS[1] + 1) * DT
        slope = float(np.polyfit(times, np.log(rates[FIT_STEPS[0] : FIT_STEPS[1] + 1]), 1)[0])
        measured = f"{-1.0 / slope:.3f} s" if slope < -1.0e-2 else "none"
        print(
            f"[REPRO]   decay between {times[0]:.1f} s and {times[-1]:.1f} s: rate of change of ln(rate)"
            f" {slope:+.5f} 1/s, time constant {measured}"
        )
        if args_cli.scenario == "roll":
            predicted = predicted_time_constant(inertia, height, axis, mass * GRAVITY)
            print(
                f"[REPRO]   estimate for the wrench composer path: inertia about the rotation axis"
                f" {float(axis @ inertia @ axis):.4e} kg m^2, time constant {predicted:.3f} s"
            )
        print("[REPRO] finished", flush=True)

if __name__ == "__main__":
    main()
