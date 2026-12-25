#!/bin/bash
# Self-evolution: stage 3 again from the stage-2 checkpoint, adding MLLM-selected rollouts of the
# adapted (stage-3) policy.
#   bash scripts/train_self_evolve.sh                      # libero_target
#   TARGET=libero_camera bash scripts/train_self_evolve.sh
#   TARGET=libero_bottle bash scripts/train_self_evolve.sh
set -euo pipefail
TARGET=${TARGET:-libero_target}
if [[ "$TARGET" == libero_target ]]; then
    ROLLOUTS=${ROLLOUTS:-"self_evolution/libero_target_A:5.0:True,self_evolution/libero_target_B:5.0:True,self_evolution/libero_target_C:5.0:True,self_evolution/libero_target_D:5.0:True,self_evolution/libero_target_E:5.0:True"}
    export VIDEO_DATASETS=${VIDEO_DATASETS:-"generated/libero_target_wan2.6:0.1"}
    export RUN_NAME=${RUN_NAME:-self_evolve}
elif [[ "$TARGET" == libero_camera || "$TARGET" == libero_bottle ]]; then
    ROLLOUTS=${ROLLOUTS:-"self_evolution/${TARGET}:2.0:True"}
    export VIDEO_DATASETS=${VIDEO_DATASETS:-"generated/libero_target_wan2.6:0.1,generated/${TARGET}_wan2.6:0.1"}
    export RUN_NAME=${RUN_NAME:-self_evolve_${TARGET#libero_}}
else
    echo "Unsupported target: $TARGET (libero_target, libero_camera or libero_bottle)" >&2
    exit 2
fi
DATASETS="libero/libero_spatial:1.0:True,${ROLLOUTS}" \
    exec bash "$(dirname "$0")/train_stage3.sh" "$@"
