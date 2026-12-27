"""Newton: a body-frame external force keeps a fixed world direction across solver substeps.

A Crazyflie (one base body, four propeller bodies on revolute joints) hovers on forces applied
to the propeller bodies along their own z axis through the wrench composer. One propeller gets
20 % more force for 0.1 s, which starts a rotation. After that the forces are symmetric again,
so the rotation rate should hold.

Run once per substep count and compare the printed rotation rates::

    python repro.py --num_substeps 1
    python repro.py --num_substeps 4

Only Newton is used. The propeller joints start at rest, so there is no gyroscopic effect.
"""

import argparse
from types import SimpleNamespace

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--num_substeps", type=int, default=4, help="Newton solver substeps per physics step.")
parser.add_argument("--sim_device", type=str, default="cuda:0", help="Simulation device, e.g. cuda:0 or cpu.")
add_launcher_args(parser)
args_cli = parser.parse_args()

import torch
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
PULSE_FRACTION = 0.2
PRINT_AT_STEPS = (60, 100, 200, 500)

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


def build(cfg, sim):
    """Construct the object a config describes, on main and on v3.1.0."""
    try:
        return instantiate(cfg, sim)  # main: assets and scenes take the simulation context
    except TypeError:
        return instantiate(cfg)  # v3.1.0


def main():
    physics = NewtonCfg(solver_cfg=MJWarpSolverCfg(), num_substeps=args_cli.num_substeps)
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

        prop_ids, prop_names = robot.find_bodies("m.*_prop")
        mass = float(robot.data.body_mass.torch[0].sum())
        hover = mass * GRAVITY / len(prop_ids)
        print(f"[REPRO] bodies {list(robot.body_names)}, propellers {list(prop_names)}")
        print(f"[REPRO] total mass {mass:.6f} kg, hover force per propeller {hover:.6f} N")

        forces = torch.zeros(robot.num_instances, len(prop_ids), 3, device=robot.device)
        torques = torch.zeros_like(forces)
        rates = {}
        for step in range(STEPS):
            forces[:, :, 2] = hover
            if step in PULSE_STEPS:
                forces[:, 0, 2] = (1.0 + PULSE_FRACTION) * hover
            # is_global=False: the force is given in each propeller body's own frame
            robot.permanent_wrench_composer.set_forces_and_torques_index(
                forces=forces, torques=torques, body_ids=prop_ids, is_global=False
            )
            robot.write_data_to_sim()
            sim.step()
            robot.update(DT)
            if step + 1 in PRINT_AT_STEPS:
                rates[step + 1] = float(robot.data.root_ang_vel_b.torch[0].norm())

        summary = ", ".join(f"{n * DT:.1f} s: {rate:.4f}" for n, rate in rates.items())
        print(f"[REPRO] num_substeps={args_cli.num_substeps}: rotation rate [rad/s] at t = {summary}", flush=True)


if __name__ == "__main__":
    main()
