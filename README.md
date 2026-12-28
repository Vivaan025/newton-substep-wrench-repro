# Newton: body-frame wrenches and solver substeps

Reproduction for an Isaac Lab bug on the Newton backend: a body-frame external wrench set through a
wrench composer keeps the world direction it had at the start of the physics step on every solver
substep. With more than one substep, a free-floating articulation that carries a force on a link away
from its centre of mass loses its angular velocity.

## What the script does

`repro.py` spawns one Crazyflie (`cf2x.usd`) with `dt = 0.01` and gravity on. A hover force is set on
each propeller body along its own z axis through `permanent_wrench_composer`. One propeller gets
+20 % force for 0.1 s, which starts a rotation. After that the forces are symmetric, so the rotation
rate should hold. The script prints the rotation rate at 0.6 s, 1 s, 2 s and 5 s and the fitted decay.

## Run

From an Isaac Lab checkout (`main`, or v3.1.0 with `--extra isaacsim` so uv keeps the environment):

```
uv run python path/to/repro.py --num_substeps 1
uv run python path/to/repro.py --num_substeps 4
uv run python path/to/repro.py --num_substeps 4 --per_substep
```

Options:

- `--num_substeps N`: solver substeps per physics step.
- `--scenario roll|yaw`: push about a horizontal axis (affected) or about the force direction (not affected).
- `--integrator euler|rk4|implicitfast`
- `--per_substep`: apply the forces from a state-force callback that rotates them with the current
  body pose on every substep, instead of through the wrench composer.
- `--sim_device cpu`: run on CPU.

`run_all.sh <label> <python command...>` runs all 13 configurations and writes
`results/<label>/summary.txt`:

```
bash path/to/run_all.sh main uv run python
```

## Results

Rotation rate at 5.0 s in rad/s, roll scenario, wrench composer path. The rate right after the push
is about 2.85 rad/s.

| Substeps | `main` (b417cec) | v3.1.0 (ea68a5be7) | With the fix (0c2ebfc) |
| --- | --- | --- | --- |
| 1 | 2.8288 | 2.8288 | 2.8288 |
| 2 | 0.1905 | 0.1905 | 2.8242 |
| 4 | 0.0536 | 0.0536 | 2.8230 |
| 8 | 0.0310 | 0.0310 | 2.8228 |

Full output of every run:

- [results/main/summary.txt](results/main/summary.txt)
- [results/v3.1.0/summary.txt](results/v3.1.0/summary.txt)
- [results/fix2/summary.txt](results/fix2/summary.txt), run on the fix branch
  https://github.com/Vivaan025/IsaacLab/tree/newton-wrench-per-substep at 0c2ebfc
- [results/fix/summary.txt](results/fix/summary.txt), the first version of the fix at 0ec275c

## Step time

`bench.py` times the usual loop (set forces, `write_data_to_sim`, `sim.step`, `update`) for 4096
Crazyflies with body-frame forces on the propeller bodies. MJWarp on `cuda:0`, CUDA graph capture on
(the `NewtonCfg` default), 300 warm-up steps, then 6 blocks of 500 steps. Median step time in ms:

| Substeps | Without the fix | With the fix (0c2ebfc) | Difference |
| --- | --- | --- | --- |
| 1 | 0.1946 | 0.1946 | none |
| 4 | 0.7226 | 0.7257 | +0.0031 ms (+0.4 %) |

"Without the fix" is the same checkout with `articulation.py` and `kernels.py` taken from b417cec.
Output: [results/fix2/bench.txt](results/fix2/bench.txt)

All runs: Ubuntu 24.04.3, RTX 5090, driver 595.112.07.
