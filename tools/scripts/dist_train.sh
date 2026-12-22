#!/usr/bin/env bash

set -x
NGPUS=$1
ID=$2
CFG=$3
PY_ARGS=${@:4}

PORT=$((ID+25000))

# 1. Dynamically names it: path/to/config.train{ID}.yaml
TRAIN_CFG="${CFG%.yaml}.train${ID}.yaml"

# 2. Safety feature: Delete the temp config file on exit, even if the script crashes
trap 'rm -f "${TRAIN_CFG}"' EXIT

# 3. Copy the config
cp "${CFG}" "${TRAIN_CFG}"

# 4. Run training
torchrun --nproc_per_node=${NGPUS} --master_port=${PORT} train.py --launcher pytorch ${PY_ARGS} --cfg_file ${TRAIN_CFG}

# Note: The 'trap' command above handles the 'rm' automatically when the script ends

# Example: ./scripts/dist_train.sh 4 1 cfgs/cqe/kitti_det.yaml
