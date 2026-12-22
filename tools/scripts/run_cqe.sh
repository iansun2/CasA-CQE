#!/usr/bin/env bash
# Fit CQE v2 out of fold and evaluate it on frozen detectors. Run from tools/:
#   bash scripts/run_cqe.sh kitti|custom F0_CKPT_DIR F1_CKPT_DIR DET_CKPT_DIR [DET_CKPT_DIR ...]
#   F0/F1_CKPT_DIR : ckpt/ of <dataset>_det_f0 / _f1 (each detector is dumped on the fold it was NOT trained on)
#   DET_CKPT_DIR   : ckpt/ of each full detector run (r1, r2, ...); CQE re-scores its val detections
# Environment: EPOCHS (val, default "46 47 48 49 50"), OOF_EPOCHS (default "46 47 48 49 50" on KITTI, "46 48 50" on custom)
# Results: ../output/cqe/<dataset>/research.tsv (3D AP_R40 Car / Ped / Cyc, their mean, 9-AP mean) and nets/cqe_seed{0,1,2}.pth
set -e
DS=$1; F0=$2; F1=$3; shift 3
CFG=cfgs/cqe/${DS}_cqe.yaml; OUT=../output/cqe/$DS
EPOCHS=${EPOCHS:-46 47 48 49 50}
if [ "$DS" = kitti ]; then OOF_EPOCHS=${OOF_EPOCHS:-46 47 48 49 50}; V=base+cascade+inten+edge+pn@w0.5@c2,3@s3
else OOF_EPOCHS=${OOF_EPOCHS:-46 48 50}; V=base+cascade+inten+edge+pn@w0.5@s3; fi

dump() {  # ckpt split out
  [ -f "$3/shard0_of1.pth" ] || python3 cqe_dump.py dump --raw --info_prefix "$DS" --cfg_file "$CFG" --ckpt "$1" --split "$2" --out "$3"
}
for e in $OOF_EPOCHS; do
  dump "$F0/checkpoint_epoch_$e.pth" train_f1 "$OUT/oof/f0_e$e/train_f1"
  dump "$F1/checkpoint_epoch_$e.pth" train_f0 "$OUT/oof/f1_e$e/train_f0"
done
RUNS=""; r=0
for d in "$@"; do
  r=$((r + 1))
  for e in $EPOCHS; do dump "$d/checkpoint_epoch_$e.pth" val "$OUT/raw/r${r}_e$e/val"; RUNS="$RUNS r${r}_e$e"; done
done
python3 cqe_research.py --dataset "$DS" --train_glob 'oof/*/*/shard0_of1.pth' --runs $RUNS --variants base_ "$V" --save "$OUT/nets"
