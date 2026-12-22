"""Single-GPU, batch-1 latency benchmark, paired per frame.

How it measures:
  - raw frames are read into RAM first and there are no DataLoader workers, so disk and loader processes cannot interfere
  - the clock covers the whole path: raw points -> FOV / range crop + voxelisation (CPU) -> GPU -> detector + NMS + voting
    [+ CQE] -> boxes, scores and labels back on the CPU; every stage is also reported on its own
  - no ground truth in the batch, so the recall bookkeeping of post_processing() is not timed
  - no timers inside CQE; its cost is the paired difference to the same frame without CQE, with the order rotated per frame
Variants: det (CQE off), cqe (as implemented), cqe_gpu (box_points() keeps its output on the GPU; same numbers).
  taskset -c 0-11 python3 speed_bench.py --cfg_file <cfg> --ckpt <pth> [--cq_from <cfg with CASCADE_QUALITY>] [--out x.json]
--mode stages: sync between stages | outer: clock only at both ends | modules: per-module times of det (sync everywhere)
"""
import argparse, copy, inspect, json, os, time
import numpy as np
import torch

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.models.model_utils import cascade_quality as cq
from pcdet.utils import common_utils
from easydict import EasyDict

p = argparse.ArgumentParser()
p.add_argument('--cfg_file', required=True); p.add_argument('--ckpt', required=True); p.add_argument('--cq_from', default=None)
p.add_argument('--frames', type=int, default=500); p.add_argument('--warmup', type=int, default=50)
p.add_argument('--mode', default='stages', choices=['stages', 'outer', 'modules']); p.add_argument('--out', default=None)
p.add_argument('--threads', type=int, default=0, help='torch CPU threads, 0 = default')
a = p.parse_args()
if a.threads: torch.set_num_threads(a.threads)
cfg_from_yaml_file(a.cfg_file, cfg)
if a.cq_from:
    c2 = cfg_from_yaml_file(a.cq_from, EasyDict())
    cfg.MODEL.POST_PROCESSING.CASCADE_QUALITY = copy.deepcopy(c2.MODEL.POST_PROCESSING.CASCADE_QUALITY)
    cfg.MODEL.POST_PROCESSING.CASCADE_QUALITY.pop('CLASSES', None)
logger = common_utils.create_logger()
ds, _, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, 1, False, workers=0, logger=logger, training=False)
model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), ds)
model.load_params_from_file(a.ckpt, logger=logger, to_cpu=False)
model.cuda().eval()
cq_cfg = model.model_cfg.POST_PROCESSING.CASCADE_QUALITY

bp_cpu = cq.box_points
src = inspect.getsource(cq.box_points)
for old, new in [('return out.half().cpu(), cnt', 'return out.half(), cnt'), ('torch.zeros(K, 2, dtype=torch.long)',
                 'torch.zeros(K, 2, dtype=torch.long, device=pts.device)'), ('m.sum(1).cpu()', 'm.sum(1)'),
                 ('ok[..., 0].sum(1).cpu()', 'ok[..., 0].sum(1)')]:
    assert old in src, old
    src = src.replace(old, new)
ns = dict(cq.__dict__); exec(src, ns); bp_gpu = ns['box_points']

infos = getattr(ds, 'kitti_infos', None) or ds.custom_infos
kitti = hasattr(ds, 'kitti_infos')
ids = np.linspace(0, len(infos) - 1, a.frames + a.warmup).astype(int)
ids = np.random.RandomState(0).permutation(ids)
raw = []
for i in ids:
    s = infos[i]['point_cloud']['lidar_idx']
    raw.append((s, ds.get_lidar(s), ds.get_calib(s) if kitti else None, infos[i]['image']['image_shape'] if kitti else None))


def prep(r):
    s, pts, calib, shape = r
    if kitti and ds.dataset_cfg.FOV_POINTS_ONLY:
        pts = pts[ds.get_fov_flag(calib.lidar_to_rect(pts[:, :3]), shape, calib)]
    d = ds.prepare_data({'points': pts, 'frame_id': s})
    return ds.collate_batch([d])


sync, clock = torch.cuda.synchronize, time.perf_counter
VAR = ['det', 'cqe', 'cqe_gpu'] if a.mode != 'modules' else ['det']
mods = {}
if a.mode == 'modules':
    def hook(m, name):
        st = {}
        def pre(*_): sync(); st['t'] = clock()
        def post(*_): sync(); mods.setdefault(name, []).append((clock() - st['t']) * 1e3)
        m.register_forward_pre_hook(pre); m.register_forward_hook(post)
    for m in model.module_list: hook(m, type(m).__name__)

rec = {v: [] for v in VAR}; nbox, npts, diff = [], [], []
with torch.no_grad():
    for k, r in enumerate(raw):
        if k == a.warmup: mods.clear()
        out = {}
        for j in range(len(VAR)):
            v = VAR[(j + k) % len(VAR)]
            cq_cfg.ENABLED = v != 'det'
            cq.box_points = bp_gpu if v == 'cqe_gpu' else bp_cpu
            sync(); t = [clock()]
            b = prep(r)
            if a.mode == 'stages': t.append(clock())
            load_data_to_gpu(b)
            if a.mode == 'stages': sync(); t.append(clock())
            pred = model(b)[0][0]
            if a.mode == 'stages': sync(); t.append(clock())
            out[v] = {n: x.cpu() for n, x in pred.items()}
            t.append(clock())
            if k >= a.warmup: rec[v].append([(y - x) * 1e3 for x, y in zip(t, t[1:])] + [(t[-1] - t[0]) * 1e3])
        if k >= a.warmup:
            nbox.append(len(out['det']['pred_scores'])); npts.append(len(r[1]))
            if 'cqe' in out:
                x, y, z = (out[n]['pred_scores'] for n in VAR)
                diff.append([float((y - z).abs().max()) if len(y) else 0., float((x - y).abs().max()) if len(y) else 0.])

cols = ['prep', 'to_gpu', 'forward', 'to_cpu', 'total'] if a.mode == 'stages' else ['total']
S = lambda x: 'mean %7.2f  median %7.2f  p95 %7.2f  sd %6.2f' % (x.mean(), np.median(x), np.percentile(x, 95), x.std())
print('RESULT %s mode=%s frames=%d boxes=%.1f raw points=%.0f threads=%d cpus=%d' % (
    os.path.basename(a.cfg_file), a.mode, len(nbox), np.mean(nbox), np.mean(npts), torch.get_num_threads(), len(os.sched_getaffinity(0))))
R = {v: np.array(x) for v, x in rec.items()}
for v in VAR:
    for i, c in enumerate(cols): print('  %-8s %-8s %s' % (v, c, S(R[v][:, i])))
for v in VAR[1:]:
    i = cols.index('forward') if 'forward' in cols else 0
    print('  %-8s - det  %-8s %s' % (v, cols[i], S(R[v][:, i] - R['det'][:, i])))
if diff: print('  max |score| diff cqe vs cqe_gpu %.2e, cqe vs det %.3f' % tuple(np.max(diff, 0)))
for n, x in mods.items(): print('  module %-24s %s' % (n, S(np.array(x))))
if a.out: json.dump({'cols': cols, 'rec': {v: x.tolist() for v, x in R.items()}, 'nbox': nbox, 'npts': npts}, open(a.out, 'w'))
