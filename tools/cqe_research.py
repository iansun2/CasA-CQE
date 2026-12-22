"""Offline CQE feature research on raw dumps (cqe_dump.py dump --raw), KITTI.

CQE only re-scores the final (NMS + voted) boxes, so the val boxes are fixed per checkpoint: fit the quality net on the
train-split dump, predict val scores, and run the KITTI evaluator on the cached val boxes with the new scores. No
detector forward per variant (~1 min per variant x checkpoint instead of a full test.py).

  python3 cqe_research.py --dataset kitti --train_glob 'oof/*/*/shard0_of1.pth' --runs r1_e50 \
      --variants base_ base+cascade+inten+edge+pn@w0.5@c2,3@s3
Variants are '+'-joined feature groups (COLS, NEW, PN) plus optional options: '@w0.5' = SCORE_WEIGHT 0.5,
'@t0.7,0.5,0.5' = TP IoU per class, '@e10' = 10 fit epochs, '@c2,3' = re-score Ped + Cyc only, '@s3' = 3-net ensemble. 'base_' = no CQE (detector scores).
"""
import argparse
import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models.model_utils import cascade_quality as cq
from pcdet.utils import common_utils

RAW = CFG = None  # set from --dataset
DATASETS = {  # --dataset: dump root (raw dirs below it), config whose val split / evaluator is used
    'kitti': (Path('../output/cqe/kitti'), 'cfgs/cqe/kitti_cqe.yaml'),
    'custom': (Path('../output/cqe/custom'), 'cfgs/cqe/custom_cqe.yaml')}
NC, S = 3, 3
COLS = {'base': (0, 15), 'points': (15, 28), 'cascade': (28, 42)}  # columns of the dumped 'feats' (base, points, cascade)


# ---------------------------------------------------------------- new feature groups (per frame, on GPU)
def g_inten(r):
    return cq.inten_features(r['boxes'], r['pts'], r['pts_n'])


def g_edge(r):
    return cq.edge_features(r['boxes'], r['pts'], r['pts_n'])


def g_vert(r):
    return cq.vert_features(r['boxes'], r['pts'], r['pts_n'])


def g_geo(r):
    return cq.geo_features(r['boxes'], r['pts'], r['pts_n'])


PATTERN = {}


def g_rdens(r):
    """Points in the box relative to what the scan pattern should put there (scan_pattern.py): expected = ray density
    at the box direction x solid angle of the box seen from the sensor. 4 dims: log(1 + expected), log((1 + n_in) /
    (1 + expected)), n_in / expected clipped to [0, 2], log(1 + ray density / 1e5)."""
    if 'rho' not in PATTERN:
        z = np.load(RAW.parent / 'scan_pattern.npz')
        PATTERN.update({k: torch.from_numpy(z[k]).float().cuda() for k in ['rho', 'az_edges', 'el_edges']})
    b = r['boxes']
    d2 = b[:, :2].norm(dim=1).clamp(min=0.5)
    d3 = b[:, :3].norm(dim=1).clamp(min=0.5)
    az, el = torch.rad2deg(torch.atan2(b[:, 1], b[:, 0])), torch.rad2deg(torch.atan2(b[:, 2], d2))
    ia = (torch.bucketize(az, PATTERN['az_edges']) - 1).clamp(0, PATTERN['rho'].shape[0] - 1)
    ie = (torch.bucketize(el, PATTERN['el_edges']) - 1).clamp(0, PATTERN['rho'].shape[1] - 1)
    rho = PATTERN['rho'][ia, ie]
    phi = b[:, 6] - torch.atan2(b[:, 1], b[:, 0])
    area = (b[:, 3] * torch.sin(phi).abs() + b[:, 4] * torch.cos(phi).abs()) * b[:, 5]  # silhouette seen from the sensor
    exp = rho * area / d3 ** 2
    xyz, half, inside = cq._inside(b, r['pts'], r['pts_n'])
    n = r['pts_n'].float().to(b.device)
    n_in = inside.sum(1).float() * n[:, 0] / n[:, 1].clamp(min=1)
    return torch.stack([torch.log1p(exp), torch.log((1 + n_in) / (1 + exp)), (n_in / exp.clamp(min=1e-3)).clamp(0, 2),
                        torch.log1p(rho / 1e5)], 1)


NEW = {'inten': g_inten, 'edge': g_edge,
       'vert': g_vert, 'geo': g_geo, 'rdens': g_rdens}
PN = {'pn': True, 'pnx': False}  # learned PointNet branch (not a feature column group): with / without intensity


def features(r, groups):
    fs = [r['feats'][:, COLS[g][0]:COLS[g][1]] for g in ['base', 'points', 'cascade'] if g in groups]
    fs += [NEW[g](r) for g in groups if g in NEW]
    return torch.cat(fs, 1)


# ---------------------------------------------------------------- data
GPU_KEYS = ['feats', 'boxes', 'labels', 'scores', 'iou', 'tp', 'pts', 'pts_n']


def load(run, split, path=None):
    r = torch.load(path or RAW / run / split / 'shard0_of1.pth', weights_only=False)
    frames = [f for f in r['frames'] if f['boxes'].shape[0] > 0]
    for f in frames:
        for k in GPU_KEYS:
            f[k] = f[k].cuda()
    return frames


def build_feats(frames, groups):
    for f in frames:
        f['x'] = features(f, groups).float()


# ---------------------------------------------------------------- fit / predict
def sigmoid_focal(logit, target, alpha=0.25, gamma=2.0):
    p = torch.sigmoid(logit)
    ce = F.binary_cross_entropy_with_logits(logit, target, reduction='none')
    pt = p * target + (1 - p) * (1 - target)
    return ((alpha * target + (1 - alpha) * (1 - target)) * (1 - pt) ** gamma * ce).sum()


def fit(train, opts, seed=0):
    torch.manual_seed(seed)
    D = train[0]['x'].shape[1]
    if 'pn' in opts:
        net = cq.PNQualityNet(D, NC, inten=opts['pn']).cuda()
        q = net.q  # PointNet dims stay unnormalised (mean 0, std 1)
    else:
        net = q = cq.CascadeQualityNet(D, NC, use_context=False).cuda()
    x = torch.cat([f['x'] for f in train])
    q.feat_mean[:D].copy_(x.mean(0)); q.feat_std[:D].copy_(x.std(0).clamp(min=1e-3))
    h = opts.get('h', 0.0)
    epochs, fps, lr = opts.get('e', 5), 16, 1e-3
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=opts.get('wd', 0.0))
    steps = epochs * ((len(train) + fps - 1) // fps)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    thr = torch.tensor(opts.get('thr', [0.7, 0.5, 0.5]), device='cuda')
    order = list(range(len(train)))
    for ep in range(epochs):
        random.Random(ep + 100 * seed).shuffle(order)
        net.train()
        for i in range(0, len(order), fps):
            loss, n = 0.0, 0
            for j in order[i:i + fps]:
                f = train[j]
                logit, iou = forward(net, f)
                m = f['scores'] >= h  # '@h': fit only on boxes the detector already scores >= h
                tp = (f['iou'] >= thr[f['labels'] - 1]).float()
                loss = loss + sigmoid_focal(logit[m], tp[m]) + 0.5 * (iou[m] - f['iou'][m]).abs().sum()
                n += int(m.sum())
            opt.zero_grad(); (loss / max(n, 1)).backward(); opt.step(); sched.step()
    return net.eval()


def forward(net, f):
    if isinstance(net, cq.PNQualityNet):
        return net(f['x'], f['boxes'], f['labels'], f['pts'], f['pts_n'])
    return net(f['x'], f['boxes'], f['labels'])


@torch.no_grad()
def predict(net, frames, w, h=0.0):
    out = []
    for f in frames:
        logit, _ = forward(net, f)
        s = f['scores'].clamp(min=1e-6) ** (1 - w) * torch.sigmoid(logit) ** w
        out.append(torch.where(f['scores'] >= h, s, f['scores']).cpu().numpy())  # '@h': others keep the det score
    return out


# ---------------------------------------------------------------- KITTI eval on cached boxes
class Evaluator:
    def __init__(self, logger):
        cfg_from_yaml_file(CFG, cfg)
        self.ds, _, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, 1, False, workers=0, logger=logger,
                                         training=False)
        self.kitti = hasattr(self.ds, 'kitti_infos')
        self.infos = self.ds.kitti_infos if self.kitti else self.ds.custom_infos
        self.ids = [i['point_cloud']['lidar_idx'] for i in self.infos]
        self.cache = {}

    def annos(self, run, frames):
        if run not in self.cache:
            by_id = {f['frame_id']: f for f in frames}
            annos = []
            for info, fid in zip(self.infos, self.ids):
                f = by_id.get(fid)
                pd = {'pred_boxes': f['boxes'] if f else torch.zeros(0, 7),
                      'pred_scores': f['scores'] if f else torch.zeros(0),
                      'pred_labels': f['labels'] if f else torch.zeros(0, dtype=torch.long)}
                bd = {'frame_id': [fid]}
                if self.kitti:
                    bd.update({'calib': [self.ds.get_calib(fid)], 'image_shape': [info['image']['image_shape']]})
                annos.append(self.ds.generate_prediction_dicts(bd, [pd], cfg.CLASS_NAMES)[0])
            self.cache[run] = (annos, [by_id.get(fid) is not None for fid in self.ids])
        return self.cache[run]

    @staticmethod
    def _keep(d, m, n):
        return {k: (v[m] if isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == n else v) for k, v in d.items()}

    def _gt_in_range(self, lo, hi):
        """GT annos restricted to BEV range [lo, hi) (KITTI DontCare regions are kept)."""
        out = []
        for info in self.infos:
            a = info['annos']
            if self.kitti:
                dc = a['name'] == 'DontCare'
                dist = np.linalg.norm(a['location'][:, [0, 2]], axis=1)
                m = dc | ((dist >= lo) & (dist < hi))
                b = self._keep(a, m, len(m))
                b['gt_boxes_lidar'] = a['gt_boxes_lidar'][m[~dc]]
            else:
                dist = np.linalg.norm(a['gt_boxes_lidar'][:, :2], axis=1)
                b = self._keep(a, (dist >= lo) & (dist < hi), len(dist))
            out.append(dict(info, annos=b))
        return out

    def __call__(self, run, frames, scores=None, rng=None):
        """rng = (lo, hi): AP of the GT and the detections in that BEV range only."""
        annos, has = self.annos(run, frames)
        annos = copy.deepcopy(annos)
        if scores is not None:
            it = iter(scores)
            for a, h in zip(annos, has):
                if h:
                    a['score'] = next(it)
        attr = 'kitti_infos' if self.kitti else 'custom_infos'
        if rng is not None:
            annos = [self._keep(a, (np.linalg.norm(a['boxes_lidar'][:, :2], axis=1) >= rng[0]) &
                                (np.linalg.norm(a['boxes_lidar'][:, :2], axis=1) < rng[1]), len(a['score']))
                     for a in annos]
            setattr(self.ds, attr, self._gt_in_range(*rng))
        try:
            _, d = self.ds.evaluation(annos, cfg.CLASS_NAMES, eval_metric='kitti')
        finally:
            setattr(self.ds, attr, self.infos)
        m = [d['%s_3d/moderate_R40' % c] for c in ['Car', 'Pedestrian', 'Cyclist']]
        a9 = np.mean([d['%s_3d/%s_R40' % (c, l)] for c in ['Car', 'Pedestrian', 'Cyclist']
                      for l in ['easy', 'moderate', 'hard']])
        return m + [np.mean(m), a9]


def parse_variant(v):
    groups, *opt = v.split('@')
    o = {}
    for s in opt:
        if s.startswith('w'):
            o['w'] = float(s[1:])
        elif s.startswith('e'):
            o['e'] = int(s[1:])
        elif s.startswith('wd'):
            o['wd'] = float(s[2:])
        elif s.startswith('t'):
            o['thr'] = [float(x) for x in s[1:].split(',')]
        elif s.startswith('h'):  # fit on and re-score only boxes with det score >= h
            o['h'] = float(s[1:])
        elif s.startswith('s'):
            o['seeds'] = int(s[1:])
        elif s.startswith('c'):  # re-score only these classes (1 Car, 2 Ped, 3 Cyc); others keep the detector score
            o['cls'] = [int(x) for x in s[1:].split(',')]
    groups = groups.split('+')
    for g in PN:
        if g in groups:
            o['pn'] = PN[g]
    return [g for g in groups if g not in PN], o


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--variants', nargs='+', required=True)
    p.add_argument('--out', default=None, help='default: <dump root>/research.tsv')
    p.add_argument('--save', default=None, help='save the nets for CASCADE_QUALITY.CKPT: DIR/cqe_seed<k>.pth (one variant only)')
    p.add_argument('--train_glob', default=None, help="fit on these dumps instead of the run's own train dump, glob "
                   "under the dump root, e.g. 'oof/*/*/shard0_of1.pth' (out-of-fold detectors, scripts/run_cqe.sh)")
    p.add_argument('--raw', default='raw', help='directory of the val dumps below the dump root')
    p.add_argument('--dataset', default='kitti', choices=list(DATASETS))
    p.add_argument('--ranges', type=float, nargs='*', default=[],
                   help='also report AP per BEV range bin, e.g. 0 20 40 200 (variant name gets |r<lo>-<hi>)')
    args = p.parse_args()
    global RAW, CFG
    RAW, CFG = DATASETS[args.dataset][0] / args.raw, DATASETS[args.dataset][1]
    args.out = args.out or str(RAW.parent / 'research.tsv')
    if args.save:
        assert len(set(args.variants) - {'base_'}) == 1 and (args.train_glob or len(args.runs) == 1), '--save needs one variant (and one run when fit in-sample)'
    logger = common_utils.create_logger()
    ev = Evaluator(logger)
    oof, nets = None, {}  # with --train_glob the fit does not depend on the run: one net per (variant, seed)
    for run in args.runs:
        t0 = time.time()
        if args.train_glob:  # out-of-fold detections: shared by every run, loaded once
            if oof is None:
                oof = [f for path in sorted(RAW.parent.glob(args.train_glob)) for f in load(None, None, path)]
                logger.info('train = %d frames from %s' % (len(oof), args.train_glob))
            train, val = oof, load(run, 'val')
        else:
            train = load(run, 'train') if set(args.variants) - {'base_'} else []  # base_ only: no train dump needed
            val = load(run, 'val')
        logger.info('%s: %d train / %d val frames (%.0f s)' % (run, len(train), len(val), time.time() - t0))
        for v in args.variants:
            t0 = time.time()
            if v == 'base_':
                sc = None
                res = ev(run, val)
            else:
                groups, o = parse_variant(v)
                build_feats(train, groups); build_feats(val, groups)
                preds = []
                for s in range(o.get('seeds', 1)):  # ensemble of nets with different init: mean probability
                    key = (tuple(groups), s, *[str(o.get(k)) for k in ("pn", "h", "e", "thr", "wd")])  # @w / @c only change predict
                    if args.train_glob and key in nets:
                        net = nets[key]
                    else:
                        net = fit(train, o, seed=s)
                        if args.train_glob:
                            nets[key] = net
                    if args.save:  # one file per seed; a CKPT list in the config = the @s ensemble
                        Path(args.save).mkdir(parents=True, exist_ok=True)
                        torch.save({'state_dict': net.state_dict(), 'groups': v.split('@')[0].split('+')},
                                   Path(args.save) / ('cqe_seed%d.pth' % s))
                    preds.append(predict(net, val, o.get('w', 1.0), o.get('h', 0.0)))
                sc = [np.mean([pp[i] for pp in preds], 0) for i in range(len(val))]
                if 'cls' in o:
                    sc = [np.where(np.isin(f['labels'].cpu().numpy(), o['cls']), s_, f['scores'].cpu().numpy())
                          for f, s_ in zip(val, sc)]
                res = ev(run, val, sc)
            tag = args.raw + ('|' + args.train_glob if args.train_glob else '')
            lines = ['%s\t%s\t%s\t%s' % (tag, run, v, '\t'.join('%.2f' % x for x in res))]
            for lo, hi in zip(args.ranges[:-1], args.ranges[1:]):  # same scores, GT + detections in [lo, hi) m only
                rr = ev(run, val, sc, rng=(lo, hi))
                lines.append('%s\t%s\t%s|r%g-%g\t%s' % (tag, run, v, lo, hi, '\t'.join('%.2f' % x for x in rr)))
            logger.info('%s   (%.0f s)' % ('\n'.join(lines), time.time() - t0))
            with open(args.out, 'a') as fo:
                fo.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
