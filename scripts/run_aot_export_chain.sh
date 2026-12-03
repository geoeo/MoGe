#!/usr/bin/env bash
# Run the dataset export, AOT compile, package inference and package evaluation in
# sequence.
#
#   bash scripts/run_aot_export_chain.sh [--precision fp32|tf32|default|fp16]
#
# Meant to run inside the devcontainer. From the host:
#   devcontainer exec --workspace-folder . bash scripts/run_aot_export_chain.sh
#
# --precision is the arithmetic mode all four steps run under (see
# moge/export/precision.py); it is passed to every one of them, so the eager reference,
# the build's own check and the package runs agree. The default is fp16, which is how
# scripts/depth_inference.py runs the model on CUDA and the one mode that is compiled
# into the package: such a package computes in float16 whatever the loading process
# sets. fp32, tf32 and default are float32 modes of the running process and are not
# compiled in. Of them fp32 is the one in which the comparisons against eager are a
# verdict on the build.
#
# Three more settings are baked into a build; each has an environment variable:
#
#   RESOLUTION        image size WIDTHxHEIGHT the package accepts (default 640x480).
#                     The images are resized to it.
#   REFINE_STEPS      sparse refinement iterations (default 3; 0 leaves the refiner out)
#   RESOLUTION_LEVEL  MoGe's internal resolution, 0..9 (default 9)
#
# and CHECKPOINT selects the weights (default pretrained/moge-3-vitg.pt). The build
# goes to outputs/aoti/<checkpoint>/<precision>_<RESOLUTION>_r<REFINE_STEPS>/, or with
# a non-default RESOLUTION_LEVEL to .../<precision>_<RESOLUTION>_r<REFINE_STEPS>_l<LEVEL>/.
set -euo pipefail

precision="fp16"
while [ $# -gt 0 ]; do
    case "$1" in
        --precision)
            [ $# -ge 2 ] || { echo "--precision needs a value: fp32, tf32, default or fp16" >&2; exit 2; }
            precision="$2"
            shift 2
            ;;
        --precision=*)
            precision="${1#--precision=}"
            shift
            ;;
        -h|--help)
            sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "unknown argument: $1 (usage: $0 [--precision fp32|tf32|default|fp16])" >&2
            exit 2
            ;;
    esac
done
case "$precision" in
    fp32|tf32|default|fp16) ;;
    *) echo "--precision must be fp32, tf32, default or fp16, got '$precision'" >&2; exit 2 ;;
esac

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python="${PYTHON:-/opt/conda/envs/moge3/bin/python}"
checkpoint="${CHECKPOINT:-$repo_root/pretrained/moge-3-vitg.pt}"
resolution="${RESOLUTION:-640x480}"
refine_steps="${REFINE_STEPS:-3}"
resolution_level="${RESOLUTION_LEVEL:-9}"

model="$(basename "${checkpoint%.*}")"
tag="${precision}_${resolution}_r${refine_steps}"
[ "$resolution_level" = "9" ] || tag="${tag}_l${resolution_level}"
# The snapshot holds the eager model's depth, which depends on every one of these, so
# each combination gets its own file and they do not overwrite each other's reference.
dataset_pt2="$repo_root/outputs/dataset_depth_realm_2_100m_${model}_${tag}.pt2"
build_dir="$repo_root/outputs/aoti/$model/$tag"
model_args=(--checkpoint "$checkpoint" --refine-steps "$refine_steps" --resolution-level "$resolution_level")
export CUDA_VISIBLE_DEVICES=0

echo "[1/4] Export Dataset (.pt2) at $resolution, precision $precision"
"$python" "$repo_root/scripts/export_dataset.py" \
    --input "$repo_root/custom/realm_2_100m_w_tandem/imgs" \
    --resolution "$resolution" \
    --precision "$precision" \
    "${model_args[@]}" \
    --offset 0 \
    --count 3 \
    --output "$dataset_pt2"

echo "[2/4] AOT Compile Depth"
"$python" "$repo_root/scripts/aot_compile_depth.py" \
    --dataset-pt2 "$dataset_pt2" \
    --output-dir "$build_dir" \
    --precision "$precision" \
    "${model_args[@]}" \
    --clean

echo "[3/4] Run Depth Package"
"$python" "$repo_root/scripts/run_depth_aoti.py" \
    --package "$build_dir/moge_depth.pt2" \
    --dataset-pt2 "$dataset_pt2" \
    --precision "$precision" \
    "${model_args[@]}" \
    --benchmark --bench-iters 8 \
    --compare-eager \
    --output-dir "$repo_root/outputs/aoti_depth" \
    --clean

echo "[4/4] Evaluate Depth Package against the snapshot"
"$python" "$repo_root/scripts/evaluate_depth_aoti.py" \
    --package "$build_dir/moge_depth.pt2" \
    --dataset-pt2 "$dataset_pt2" \
    --precision "$precision"
