"""Step time of Newton articulations that carry body-frame wrenches.

Many Crazyflies hover on forces set on the propeller bodies through the wrench composer, as in
``repro.py``. The script times the usual loop (set forces, ``write_data_to_sim``, ``sim.step``,
``update``) so that two Isaac Lab revisions can be compared.

Run, from an Isaac Lab checkout::

    python bench.py --num_envs 4096 --num_substeps 4
"""

import argparse
import time
from types import SimpleNamespace

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--num_envs", type=int, default=4096, help="Number of drones.")
parser.add_argument("--num_substeps", type=int, default=4, help="Newton solver substeps per physics step.")
parser.add_argument("--warmup_steps", type=int, default=300, help="Steps before timing starts.")
parser.add_argument("--block_steps", type=int, default=500, help="Steps per timed block.")
parser.add_argument("--blocks", type=int, default=6, help="Number of timed blocks.")
parser.add_argument("--no_wrench", action="store_true", help="Set no forces at all (gravity off instead).")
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
from isaaclab.assets import ArticulationCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

DT = 0.01  # physics step [s]
GRAVITY = 9.81  # [m/s^2]

CRAZYFLIE_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/Bitcraze/Crazyflie/cf2x.usd",
        articulation_props=[NewtonArticulationCfg(self_collision_enabled=False)],
        copy_from_source=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5), joint_pos={".*": 0.0}, joint_vel={".*": 0.0}),
    actuators={"dummy": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=0.0, damping=0.0)},
)


def main():
    gravity = 0.0 if args_cli.no_wrench else GRAVITY
    physics = NewtonCfg(solver_cfg=MJWarpSolverCfg(), num_substeps=args_cli.num_substeps)
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.sim_device, dt=DT, gravity=(0.0, 0.0, -gravity), physics=physics)
    scene_cfg = InteractiveSceneCfg(num_envs=args_cli.num_envs, env_spacing=1.0)
    scene_cfg.robot = CRAZYFLIE_CFG

    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args_cli):
        sim = SimulationContext(sim_cfg)
        scene = instantiate(scene_cfg, sim)
        sim.reset()
        robot = scene["robot"]
        robot.update(DT)

        prop_ids, _ = robot.find_bodies("m.*_prop")
        hover = float(robot.data.body_mass.torch[0].sum()) * GRAVITY / len(prop_ids)
        forces = torch.zeros(robot.num_instances, robot.num_bodies, 3, device=robot.device)
        forces[:, prop_ids, 2] = hover
        torques = torch.zeros_like(forces)

        def run(steps: int) -> float:
            """Run ``steps`` steps and return the wall time [s], with the device queue empty at both ends."""
            wp.synchronize()
            start = time.perf_counter()
            for _ in range(steps):
                if not args_cli.no_wrench:
                    robot.permanent_wrench_composer.set_forces_and_torques_index(
                        forces=forces, torques=torques, is_global=False
                    )
                robot.write_data_to_sim()
                sim.step()
                robot.update(DT)
            wp.synchronize()
            return time.perf_counter() - start

        run(args_cli.warmup_steps)
        per_step_ms = np.array([run(args_cli.block_steps) for _ in range(args_cli.blocks)]) / args_cli.block_steps * 1e3

        height = robot.data.root_pos_w.torch[:, 2]
        print(
            f"[BENCH] num_envs={robot.num_instances} num_substeps={args_cli.num_substeps} device={args_cli.sim_device}"
            f" wrench={'none' if args_cli.no_wrench else 'body-frame, wrench composer'}"
            f" warmup={args_cli.warmup_steps} blocks={args_cli.blocks}x{args_cli.block_steps} steps"
        )
        print(f"[BENCH]   step time [ms] per block: {per_step_ms.round(4).tolist()}")
        print(
            f"[BENCH]   step time [ms]: median {np.median(per_step_ms):.4f}, min {per_step_ms.min():.4f},"
            f" max {per_step_ms.max():.4f}"
        )
        print(f"[BENCH]   root height [m] at the end: min {float(height.min()):.4f}, max {float(height.max()):.4f}")
        print("[BENCH] finished", flush=True)


if __name__ == "__main__":
    main()
