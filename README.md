# CasA-CQE

Code for **Cascade-Aware Re-Scoring for Solid-State LiDAR 3D Detection**.

CQE (cascade-aware quality estimation) is a small network that re-scores the final boxes of a frozen cascade 3D detector.
It reads signals that a black-box re-scorer cannot see: the proposal score, the score of every refinement stage, and how
far each stage moved the box. It also reads the raw points around each box. The detector weights never change.

> This is **not** the official CasA repository. It is built on [CasA](https://github.com/hailanyi/CasA) and
> [OpenPCDet](https://github.com/open-mmlab/OpenPCDet). For the original method, please use and cite those projects.

## Results

3D AP (R40, %) at IoU 0.7 / 0.5 / 0.5. For each run we take the best of epochs 46–50 and average over the runs.

**KITTI val, moderate (3 runs)**

| | Car | Pedestrian | Cyclist | Mean |
|---|---|---|---|---|
| Detector | 84.52 | 66.60 | 71.44 | 74.19 |
| + CQE | 84.62 | 69.52 | 74.73 | **76.29** |

**Custom solid-state LiDAR data, mean of the three difficulty levels (4–5 runs)**

| | Car | Pedestrian | Cyclist | Mean |
|---|---|---|---|---|
| Reference setting | 68.3 | 76.2 | 78.2 | 74.26 |
| + score threshold 0.01 + box voting | 70.2 | 76.5 | 78.1 | 74.94 |
| + score fusion | 70.39 | 77.14 | 79.59 | 75.71 |
| + CQE | 70.72 | 78.40 | 79.80 | **76.31** |

On KITTI, CQE re-scores only pedestrians and cyclists. With one RTX 6000 Ada, batch size 1 and one CPU thread, CQE adds
6.1 ms per frame on KITTI (40.8 → 46.9 ms) and 4.9 ms on the custom data (46.6 → 51.4 ms).

The custom dataset and the trained weights are not included in this repository.

## Installation

Tested with Ubuntu 22.04, Python 3.10, CUDA 12.1, PyTorch 2.4.1 and spconv 2.3.8.

```bash
docker build -t casa_cqe -f docker/Dockerfile docker/
docker run -it --gpus all --ipc=host -v $PWD:/workspace/CasA-CQE -v /path/to/data:/workspace/CasA-CQE/data casa_cqe bash
python3 setup.py build_ext --inplace
```

Without Docker, install the packages listed in [docker/Dockerfile](docker/Dockerfile) and
[docker/requirements.txt](docker/requirements.txt), run the last command, and add the repository to `PYTHONPATH`.

## Data

```
data/
├── kitti/
│   ├── ImageSets/          train.txt, val.txt, test.txt; train_rand.txt and train_mapping.txt (KITTI devkit, for the folds)
│   ├── training/           calib, velodyne, label_2, image_2, planes (optional)
│   └── testing/            calib, velodyne, image_2
└── custom/
    ├── ImageSets/          train.txt, val.txt
    ├── points/<id>.npy     N x 4: x, y, z, intensity
    └── labels/<id>.txt     one object per line: x y z dx dy dz heading class   (LiDAR frame)
```

From the repository root:

```bash
python3 -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos tools/cfgs/dataset_configs/kitti_dataset.yaml
python3 -m pcdet.datasets.custom_.custom_dataset create_custom_infos tools/cfgs/dataset_configs/custom_dataset.yaml
```

## Usage

Run everything below from `tools/`. The example is for KITTI; for the custom data replace `kitti` with `custom`.

**1. Train the detector.** Arguments: number of GPUs, run ID, config. Outputs go to `output/cqe/kitti_det.train1/default/`.

```bash
./scripts/dist_train.sh 4 1 cfgs/cqe/kitti_det.yaml
```

**2. Train the two out-of-fold detectors.** CQE must learn from detections on frames the detector has not seen.

```bash
python3 scripts/make_folds_kitti.py
./scripts/dist_train.sh 4 1 cfgs/cqe/kitti_det_f0.yaml --skip_eval
./scripts/dist_train.sh 4 1 cfgs/cqe/kitti_det_f1.yaml --skip_eval
```

**3. Fit CQE and evaluate it on every checkpoint.** You can pass several detector runs.

```bash
O=../output/cqe
bash scripts/run_cqe.sh kitti $O/kitti_det_f0.train1/default/ckpt $O/kitti_det_f1.train1/default/ckpt $O/kitti_det.train1/default/ckpt
```

This writes the AP values to `output/cqe/kitti/research.tsv` and the three networks to `output/cqe/kitti/nets/`.

**4. Run the full system online.** The config loads the networks from step 3.

```bash
python3 test.py --cfg_file cfgs/cqe/kitti_cqe.yaml --ckpt $O/kitti_det.train1/default/ckpt/checkpoint_epoch_50.pth --batch_size 8
```

### Configs (`tools/cfgs/cqe/`)

| Config | Purpose |
|---|---|
| `kitti_det`, `custom_det` | Detector |
| `kitti_cqe`, `custom_cqe` | Detector + CQE (evaluation only) |
| `*_det_f0`, `*_det_f1` | Out-of-fold detectors |
| `custom_ref`, `custom_vote` | First two rows of the custom table |
| `ablation/` | CQE v1, score fusion on KITTI, the two bug fixes, density channel, object thinning |

### Other tools

| Script | Purpose |
|---|---|
| `cqe_research.py` | Feature ablations and range study (`--ranges 0 20 40 60 200`) on the saved detections |
| `cqe_tables.py`, `cqe_range_table.py` | Tables from the `.tsv` results |
| `scan_pattern.py` | Measures the scan pattern for the sensor-specific `rdens` features |
| `post_replay.py` | Fast sweeps of score threshold, NMS and voting |
| `speed_bench.py` | Runtime per frame, from raw points to final boxes |

## Where to look in the code

| Part | File |
|---|---|
| CQE features and networks | `pcdet/models/model_utils/cascade_quality.py` |
| Box voting, score fusion, CQE at test time | `pcdet/models/detectors/detector3d_template.py` |
| Three-stage RoI head (DPS-MDCA) | `pcdet/models/roi_heads/casa_v_head_dat.py`, `pcdet/models/model_utils/ctrans.py` |
| BEV backbone with SE attention | `pcdet/models/backbones_2d/base_bev_backbone.py` |

## Acknowledgements

- The base detector (SE-attention BEV backbone and DPS-MDCA RoI head) comes from earlier work of our laboratory.
- The code is based on [CasA](https://github.com/hailanyi/CasA) and [OpenPCDet](https://github.com/open-mmlab/OpenPCDet).
- The re-scoring network follows [GACE](https://github.com/dschinagl/gace) (Schinagl et al., ICCV 2023).

## License

Apache License 2.0, see [LICENSE](LICENSE).
