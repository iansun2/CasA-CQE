"""Fast post-processing sweeps: run the network once, then replay POST_PROCESSING settings on the cached outputs.

  infer : run shard K of N of the val set (frames K, K+N, ...) on one GPU, cache the pre-NMS outputs
          python3 post_replay.py infer --cfg_file CFG --ckpt CKPT --cache DIR --shard 0 --nshard 4 [--tta fy]
  replay: merge all shards in DIR, apply each --set list (MODEL.POST_PROCESSING.* keys only), run the KITTI eval
          python3 post_replay.py replay --cfg_file CFG --cache DIR --tag TAG --sets "KEY v ..." "KEY v ..."
Only keys under MODEL.POST_PROCESSING can be replayed; anything that changes the forward pass needs a new infer
(infer --set KEY v ..., e.g. MODEL.DENSE_HEAD.POST_PROCESSING.SCORE_THRESH 0.05; pass the same --set to replay).

Caches also hold, per frame: rpn_scores (CenterHead score of each proposal, for
POST_PROCESSING.RESCORE.RPN_WEIGHT), box_num_points (LiDAR points inside each refined box, RESCORE.MIN_POINTS) and
'diag' (per-GT max 3D IoU with the proposals / refined boxes, for recall diagnostics).

--tta VIEW: test-time augmentation view, tokens joined by '+', applied to the points in this order: fx (x -> -x),
fy (y -> -y), rot<deg> (rotate about z by <deg> degrees), sc<s> (scale by s). The predicted boxes (and proposals)
are mapped back to the original frame before caching, so a view cache replays and fuses like any other cache.
"""
import argparse
import copy
import hashlib
from ast import literal_eval
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
from easydict import EasyDict

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.ops.iou3d_nms import iou3d_nms_utils
from pcdet.utils import common_utils

# batch_dict entries post_processing reads (per frame); flags are copied as-is
TENSOR_KEYS = ['batch_box_preds', 'batch_cls_preds', 'roi_labels', 'batch_pred_labels', 'batch_box_var',
               'rpn_scores', 'box_num_points']
FLAG_KEYS = ['cls_preds_normalized', 'has_class_labels']


def set_keys(kv, config):
    """Like cfg_from_list, but creates missing keys (BOX_VOTING / STAGE_VOTING are absent from the base config)."""
    for k, v in zip(kv[0::2], kv[1::2]):
        *path, last = k.split('.')
        d = config
        for sub in path:
            if sub not in d:
                d[sub] = EasyDict()  # item assignment, so EasyDict also sets the attribute (setdefault would not)
            d = d[sub]
        try:
            d[last] = literal_eval(v)
        except (ValueError, SyntaxError):
            d[last] = v


def build(args, logger):
    cfg_from_yaml_file(args.cfg_file, cfg)
    if args.set_cfgs:
        set_keys(args.set_cfgs, cfg)
    test_set, test_loader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=args.batch_size,
        dist=False, workers=args.workers, logger=logger, training=False)
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
    return test_set, test_loader, model


# ---------------------------------------------------------------- TTA views
def parse_view(view):
    """'fy+rot10+sc1.05' -> [('fy', None), ('rot', 10.0), ('sc', 1.05)] (order of application to the points)."""
    ops = []
    for t in filter(None, (view or '').split('+')):
        m = re.fullmatch(r'(fx|fy|rot|sc)(-?[\d.]*)', t)
        assert m, 'bad TTA token %s (fx, fy, rot<deg>, sc<s>)' % t
        ops.append((m.group(1), float(m.group(2)) if m.group(2) else None))
    return ops


def view_points(points, ops):
    """Forward transform of (N, 3+C) numpy points."""
    p = points.copy()
    for op, v in ops:
        if op == 'fx':
            p[:, 0] = -p[:, 0]
        elif op == 'fy':
            p[:, 1] = -p[:, 1]
        elif op == 'rot':
            a = math.radians(v); c, s = math.cos(a), math.sin(a)
            x, y = p[:, 0].copy(), p[:, 1].copy()
            p[:, 0], p[:, 1] = c * x - s * y, s * x + c * y
        elif op == 'sc':
            p[:, :3] *= v
    return p


def unview_boxes(boxes, ops):
    """Inverse transform of (..., 7+) torch boxes predicted in the view frame back to the original frame."""
    b = boxes.clone()
    for op, v in reversed(ops):
        if op == 'fx':
            b[..., 0] = -b[..., 0]; b[..., 6] = math.pi - b[..., 6]
        elif op == 'fy':
            b[..., 1] = -b[..., 1]; b[..., 6] = -b[..., 6]
        elif op == 'rot':
            a = -math.radians(v); c, s = math.cos(a), math.sin(a)
            x, y = b[..., 0].clone(), b[..., 1].clone()
            b[..., 0], b[..., 1] = c * x - s * y, s * x + c * y
            b[..., 6] = b[..., 6] + a
        elif op == 'sc':
            b[..., :6] = b[..., :6] / v
    return b


def count_points_in_boxes(pts, boxes, chunk=64):
    """pts (P, 3), boxes (M, 7) on the GPU -> (M,) number of points inside each box (boxes may overlap)."""
    out = boxes.new_zeros(boxes.shape[0])
    for i in range(0, boxes.shape[0], chunk):
        b = boxes[i:i + chunk]
        d = pts[None, :, :3] - b[:, None, :3]
        c, s = torch.cos(b[:, 6:7]), torch.sin(b[:, 6:7])
        lx = d[..., 0] * c + d[..., 1] * s
        ly = -d[..., 0] * s + d[..., 1] * c
        inside = (lx.abs() <= b[:, 3:4] / 2) & (ly.abs() <= b[:, 4:5] / 2) & (d[..., 2].abs() <= b[:, 5:6] / 2)
        out[i:i + chunk] = inside.sum(1).float()
    return out


def max_iou_per_gt(gt, boxes):
    if gt.shape[0] == 0 or boxes.shape[0] == 0:
        return gt.new_zeros(gt.shape[0])
    return iou3d_nms_utils.boxes_iou3d_gpu(gt[:, :7].contiguous(), boxes[:, :7].contiguous()).max(1)[0]


def infer(args, logger):
    test_set, test_loader, model = build(args, logger)
    # __getitem__ takes frame_id from sample_id_list[index] and points from custom_infos[index]: slice both
    assert [i['point_cloud']['lidar_idx'] for i in test_set.custom_infos] == list(test_set.sample_id_list)
    test_set.custom_infos = test_set.custom_infos[args.shard::args.nshard]
    test_set.sample_id_list = test_set.sample_id_list[args.shard::args.nshard]
    ops = parse_view(args.tta)
    if ops:  # instance attribute shadows the method; dataloader workers are forked, so they inherit it
        orig_get_lidar = test_set.get_lidar
        test_set.get_lidar = lambda idx: view_points(orig_get_lidar(idx), ops)
        logger.info('TTA view %s: %s' % (args.tta, ops))
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=False)
    model.cuda().eval()

    def stash_proposals(module, inputs):  # before the ROI head overwrites roi_scores / rois with its stage outputs
        bd = inputs[0]
        bd['rpn_scores'] = bd['roi_scores'].detach().clone()
        bd['rpn_rois'] = bd['rois'].detach().clone()
    model.roi_head.register_forward_pre_hook(stash_proposals)

    frames = []
    orig_post = model.post_processing

    def capture(batch_dict):
        pts = batch_dict['points']
        for i in range(batch_dict['batch_size']):
            boxes_view = batch_dict['batch_box_preds'][i]
            npts = count_points_in_boxes(pts[pts[:, 0] == i, 1:4], boxes_view[:, :7])
            if ops:
                batch_dict['batch_box_preds'][i] = unview_boxes(boxes_view, ops)
                batch_dict['rpn_rois'][i] = unview_boxes(batch_dict['rpn_rois'][i], ops)
            batch_dict.setdefault('box_num_points', torch.zeros_like(batch_dict['rpn_scores']))[i] = npts
            rec = {k: batch_dict[k][i].detach().cpu() for k in TENSOR_KEYS if k in batch_dict}
            rec.update({k: batch_dict[k] for k in FLAG_KEYS if k in batch_dict})
            rec['frame_id'] = batch_dict['frame_id'][i]
            if 'gt_boxes' in batch_dict:  # gt_boxes are not transformed by the TTA view (only the points are)
                gt = batch_dict['gt_boxes'][i]
                gt = gt[gt[:, 3] > 0]
                rpn_valid = batch_dict['rpn_rois'][i][batch_dict['rpn_rois'][i][:, 3] > 0]
                rec['diag'] = {'gt_boxes': gt.cpu(), 'n_rpn': int(rpn_valid.shape[0]),
                               'gt_iou_rpn': max_iou_per_gt(gt, rpn_valid).cpu(),
                               'gt_iou_box': max_iou_per_gt(gt, batch_dict['batch_box_preds'][i][:rpn_valid.shape[0]]).cpu()}
            frames.append(rec)
        return orig_post(batch_dict)
    model.post_processing = capture

    t0 = time.time()
    with torch.no_grad():
        for batch_dict in test_loader:
            load_data_to_gpu(batch_dict)
            model(batch_dict)
    out = Path(args.cache) / ('shard%d_of%d.pth' % (args.shard, args.nshard))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'ckpt': args.ckpt, 'cfg_file': args.cfg_file, 'tta': args.tta, 'set': args.set_cfgs, 'frames': frames}, out)
    logger.info('shard %d/%d: %d frames in %.1f s -> %s' % (args.shard, args.nshard, len(frames), time.time() - t0, out))


# ---------------------------------------------------------------- replay (also used by ensemble_replay.py)
def load_frames(cache, order, logger=None):
    """All shards of one cache dir -> {frame_id: record}; asserts every frame of `order` is present."""
    shards = sorted(Path(cache).glob('shard*_of*.pth'))
    frames, d = {}, None
    for f in shards:
        d = torch.load(f)
        frames.update({r['frame_id']: r for r in d['frames']})
    missing = [fid for fid in order if fid not in frames]
    assert not missing, '%d frames missing from %s (e.g. %s)' % (len(missing), cache, missing[:3])
    if logger:
        logger.info('loaded %d frames from %d shards of %s (ckpt %s, tta %s)'
                    % (len(order), len(shards), cache, d['ckpt'], d.get('tta')))
    return frames


def frame_batch(r):
    bd = {k: r[k][None].cuda() for k in TENSOR_KEYS if k in r}
    bd.update({k: r[k] for k in FLAG_KEYS if k in r})
    bd['batch_size'] = 1
    return bd


def replay_sets(args, test_set, model, order, get_batch, logger, post_fn=None):
    """For each --sets item: reset MODEL.POST_PROCESSING, apply the set, post-process every frame
    (post_fn(model, batch_dict, frame_id) -> pred_dicts, default model.post_processing), evaluate, append a line."""
    base_pp = copy.deepcopy(cfg.MODEL.POST_PROCESSING)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for s in args.sets:
        kv = s.split()
        assert all(k.startswith('MODEL.POST_PROCESSING.') for k in kv[0::2]), 'only POST_PROCESSING keys replay: %s' % s
        cfg.MODEL.POST_PROCESSING = copy.deepcopy(base_pp)
        if kv:
            set_keys(kv, cfg)
        model.model_cfg.POST_PROCESSING = cfg.MODEL.POST_PROCESSING

        t0 = time.time()
        det_annos = []
        with torch.no_grad():
            for fid in order:
                bd = get_batch(fid)
                pred_dicts = post_fn(model, bd, fid) if post_fn else model.post_processing(bd)[0]
                det_annos += test_set.generate_prediction_dicts({'frame_id': [fid]}, pred_dicts, cfg.CLASS_NAMES)
        t1 = time.time()
        result_str, _ = test_set.evaluation(det_annos, cfg.CLASS_NAMES, eval_metric=cfg.MODEL.POST_PROCESSING.EVAL_METRIC)
        v = [float(re.search(c + r" AP_R40@0\.(?:70|50), 0\.(?:70|50), 0\.(?:70|50):.*?3d\s+AP:([\d\.]+)",
                             result_str, re.S).group(1)) for c in ['Car', 'Pedestrian', 'Cyclist']]
        line = f"{args.tag:8s} {s:60s} {v[0]:.2f} {v[1]:.2f} {v[2]:.2f} {sum(v)/3:.2f}"
        logger.info('%s  (post %.1f s, eval %.1f s)' % (line, t1 - t0, time.time() - t1))
        with open(out_dir / (args.tag + '.txt'), 'a') as f:
            f.write(line + '\n')
        name = args.tag + '_' + re.sub(r'[ .]', '_', s)
        if len(name) > 200:  # file-name limit is 255 bytes; long sets get a hashed tail
            name = name[:180] + '_' + hashlib.md5(s.encode()).hexdigest()[:10]
        with open(out_dir / (name + '.result.txt'), 'w') as f:
            f.write(result_str)


def replay(args, logger):
    test_set, _, model = build(args, logger)
    model.cuda().eval()
    order = [info['point_cloud']['lidar_idx'] for info in test_set.custom_infos]
    frames = load_frames(args.cache, order, logger)
    replay_sets(args, test_set, model, order, lambda fid: frame_batch(frames[fid]), logger)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['infer', 'replay'])
    p.add_argument('--cfg_file', required=True)
    p.add_argument('--cache', required=True, help='dir holding shard*_of*.pth')
    p.add_argument('--ckpt')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--nshard', type=int, default=1)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--tta', default='', help='infer: TTA view, e.g. fy | fx | fx+fy | rot10 | sc1.05 (see module doc)')
    p.add_argument('--tag', default='replay')
    p.add_argument('--out_dir', default='../output/post_sweep')
    p.add_argument('--sets', nargs='*', default=[''], help='each item: "KEY value KEY value ..." ("" = config as is)')
    p.add_argument('--set', dest='set_cfgs', nargs='*', default=None, help='cfg overrides applied before building (both modes)')
    args = p.parse_args()
    logger = common_utils.create_logger()
    infer(args, logger) if args.mode == 'infer' else replay(args, logger)


if __name__ == '__main__':
    main()
