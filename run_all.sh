#!/usr/bin/env bash
# Run every configuration of repro.py and collect the results.
#
# Usage, from an Isaac Lab checkout:
#
#     bash ../newton-substep-wrench-repro/run_all.sh <label> <command that runs python>
#
# for example
#
#     bash ../newton-substep-wrench-repro/run_all.sh main uv run python
#     bash ../newton-substep-wrench-repro/run_all.sh v3.1.0 uv run --extra isaacsim python
#
# Logs go to results/<label>/ next to this script, and the result lines of every run to
# results/<label>/summary.txt. A run that fails is recorded and the others still run.

label="$1"
shift
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="$here/results/$label"
mkdir -p "$out"

{
    echo "label: $label"
    echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "isaac lab commit: $(git rev-parse HEAD)"
    echo "repro commit: $(git -C "$here" rev-parse HEAD)"
    echo "gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
} > "$out/summary.txt"

run() {
    name="$1"
    shift
    echo "=== $name: $*"
    "${PYTHON[@]}" "$here/repro.py" "$@" > "$out/$name.log" 2>&1
    status=$?
    {
        echo
        echo "## $name (repro.py $*) exit status $status"
        grep -a "^\[REPRO\]" "$out/$name.log"
        if ! grep -aq "^\[REPRO\] finished" "$out/$name.log"; then
            echo "DID NOT FINISH. Last lines of the log:"
            tail -n 15 "$out/$name.log"
        fi
    } >> "$out/summary.txt"
}
PYTHON=("$@")

# the effect, and how it grows with the number of substeps
for n in 1 2 4 8; do
    run "roll_sub$n" --scenario roll --num_substeps "$n"
done
# rotation about the force direction is not affected
for n in 1 4; do
    run "yaw_sub$n" --scenario yaw --num_substeps "$n"
done
# not specific to the integrator or to the GPU
run roll_sub4_rk4 --scenario roll --num_substeps 4 --integrator rk4
run roll_sub4_implicitfast --scenario roll --num_substeps 4 --integrator implicitfast
run roll_sub4_cpu --scenario roll --num_substeps 4 --sim_device cpu
# forces rotated with the current pose on every substep
for n in 1 4 8; do
    run "roll_sub${n}_per_substep" --scenario roll --num_substeps "$n" --per_substep
done
run yaw_sub4_per_substep --scenario yaw --num_substeps 4 --per_substep

echo
cat "$out/summary.txt"
