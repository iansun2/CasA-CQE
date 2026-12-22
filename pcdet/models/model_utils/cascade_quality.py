"""Cascade-aware quality estimation (CQE): re-scores the final detections of a cascade two-stage detector.

Builds on GACE (Schinagl et al., "GACE: Geometry Aware Confidence Enhancement for Black-Box 3D Object Detectors on
LiDAR-Data", ICCV 2023): a small network, trained after the detector on the detector's own detections of the training
set, predicts from per-box geometry and neighbour context whether a detection is a true positive. GACE treats the
detector as a black box. CQE additionally reads the cascade's internal signals, which a black-box module cannot see:
the RPN (CenterHead) score, every stage's score, and how much the box moved / how consistent the stages are
(proposal -> stage boxes -> fused box -> voted box). "Demystifying IoU score prediction in 3D LiDAR-based object
detectors" (AVSS 2025) finds geometric features essential for predicting localisation quality; the stage-consistency
features are geometric evidence of that kind that only the cascade provides.

Feature groups (MODEL.POST_PROCESSING.CASCADE_QUALITY.GROUPS, for ablations):
    base     box centre / size / heading, range, viewing angle, class, detector score              15
    points   LiDAR points inside the box: log count, canonical (box-frame, size-normalised) xyz
             mean / std / min / max (GACE)                                                         13
    cascade  RPN score, S stage scores and their std, IoU(proposal, final), IoU of consecutive
             stages, centre drift / size ratio / heading change proposal -> final, voting shift   9 + 2S - 1
    inten    points around the box incl. intensity: in-box / shell density, intensity stats, occupancy (KITTI)   19
    edge     localisation evidence: points just outside each face, in-box extent, gaps to the box faces           19
    pn / pnx PointNet over the raw points around the box (with / without intensity), learned jointly   (network branch)
    context  neighbours within RADIUS (GACE): relative position, heading difference, class and the
             neighbour's instance embedding, max-pooled                                     (network branch)
Network (GACE): H_I instance MLP -> 128, H_C neighbour MLP -> 64 (max-pooled), H_F -> (TP logit, IoU).
KITTI (tools/cqe_research.py): fit on out-of-fold detections (2-fold half-data detectors, tools/scripts/run_cqe.sh),
GROUPS base+cascade+inten+edge+pn, SCORE_WEIGHT 0.5, CLASSES Ped + Cyc, 3-seed ensemble (CKPT list) = +2.1 mAP(M).
Loss: sigmoid focal loss on TP + IOU_LOSS_WEIGHT * L1 on the IoU with the best same-class GT.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...ops.iou3d_nms import iou3d_nms_utils

RANGE = (75.2, 75.2, 4.0)  # custom dataset POINT_CLOUD_RANGE half extents, for normalisation


def group_dims(groups, num_class, num_stages):
    d = {'base': 12 + num_class, 'points': 13, 'cascade': 9 + 2 * num_stages - 1, 'inten': 19, 'edge': 19, 'vert': 15,
         'geo': 6}
    return sum(d[g] for g in groups if g in d)  # 'context' / 'pn' / 'pnx' are network branches


def pair_iou(a, b):
    """3D IoU of a[i] with b[i]."""
    if a.shape[0] == 0:
        return a.new_zeros(0)
    return torch.diagonal(iou3d_nms_utils.boxes_iou3d_gpu(a[:, :7].contiguous(), b[:, :7].contiguous()))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def point_stats(pts, boxes, chunk=32):
    """pts (P, 3), boxes (M, 7) -> (M, 13): log(1 + n) and box-frame xyz / size mean, std, min, max of the points
    inside each box (zeros for an empty box). Boxes may overlap."""
    out = boxes.new_zeros(boxes.shape[0], 13)
    for i in range(0, boxes.shape[0], chunk):
        b = boxes[i:i + chunk]
        d = pts[None, :, :3] - b[:, None, :3]
        c, s = torch.cos(b[:, 6:7]), torch.sin(b[:, 6:7])
        local = torch.stack([d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c, d[..., 2]], -1)
        local = local / b[:, None, 3:6].clamp(min=1e-3)  # inside <=> every coordinate in [-0.5, 0.5]
        inside = (local.abs() <= 0.5).all(-1).float()  # (m, P)
        n = inside.sum(1, keepdim=True)
        w = inside[..., None] / n[..., None].clamp(min=1)
        mean = (w * local).sum(1)
        std = ((w * (local - mean[:, None]) ** 2).sum(1)).sqrt()
        big = 10.0
        mn = torch.where(inside[..., None] > 0, local, local.new_tensor(big)).min(1)[0]
        mx = torch.where(inside[..., None] > 0, local, local.new_tensor(-big)).max(1)[0]
        has = (n > 0).float()
        out[i:i + chunk] = torch.cat([torch.log1p(n), mean, std, mn * has, mx * has], 1)
    return out


def box_points(pts, boxes, cap=256, margin=0.3, scale=1.5, dz=0.5, chunk=64, sample='random', grid=(8, 8, 4)):
    """Raw dump: points (P, 3 + C) around each box in the box frame (unnormalised local xyz + the extra channels),
    region |x| <= scale * l / 2 + margin, |y| <= scale * w / 2 + margin, |z| <= h / 2 + dz.
    -> (K, cap, 3 + C) float16, zero-padded, and (K, 2) int [points in region, points stored] (random subset if more).
    Vectorised over boxes: each point gets one random priority per frame and a box keeps its top-`cap` points
    (the subsets differ from the old per-box randperm loop, same distribution).
    sample='grid': stratified instead of uniform: one random point of every occupied cell of a `grid` over the region
    goes first (8 x 8 x 4 = 256 cells), the rest fill up randomly, so dense near objects keep their full outline."""
    K, P, C = boxes.shape[0], pts.shape[0], pts.shape[1]
    out = pts.new_zeros(K, cap, C)
    cnt = torch.zeros(K, 2, dtype=torch.long)
    if K == 0 or P == 0:
        return out.half().cpu(), cnt
    g = torch.Generator(device=pts.device).manual_seed(0)
    key = torch.rand(P, generator=g, device=pts.device)
    k = min(cap, P)
    for i in range(0, K, chunk):
        b = boxes[i:i + chunk]
        d = pts[None, :, :3] - b[:, None, :3]  # (m, P, 3)
        c, s = torch.cos(b[:, 6:7]), torch.sin(b[:, 6:7])
        lx, ly = d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c
        m = (lx.abs() <= scale * b[:, 3:4] / 2 + margin) & (ly.abs() <= scale * b[:, 4:5] / 2 + margin) & \
            (d[..., 2].abs() <= b[:, 5:6] / 2 + dz)
        pri = key[None].expand_as(lx)
        if sample == 'grid':  # +1 for the lowest-key point of each occupied cell of the region
            hx, hy = scale * b[:, 3:4] / 2 + margin, scale * b[:, 4:5] / 2 + margin
            hz = b[:, 5:6] / 2 + dz
            g = [((v / h + 1) / 2 * n).long().clamp(0, n - 1) for v, h, n in zip((lx, ly, d[..., 2]), (hx, hy, hz), grid)]
            ncell = grid[0] * grid[1] * grid[2]
            cell = (g[0] * grid[1] + g[1]) * grid[2] + g[2] + torch.arange(b.shape[0], device=pts.device)[:, None] * ncell
            first = torch.full((b.shape[0] * ncell,), 2., device=pts.device)
            first.scatter_reduce_(0, cell[m], pri[m], 'amin')
            pri = pri + ((pri == first[cell]) & m).float()
        top, idx = torch.where(m, pri, key.new_tensor(-1.)).topk(k, dim=1)  # in-region points first
        ok = (top >= 0)[..., None]
        loc = torch.stack([lx.gather(1, idx), ly.gather(1, idx), d[..., 2].gather(1, idx)], -1)
        out[i:i + chunk, :k] = torch.cat([loc, pts[idx, 3:]], -1) * ok
        cnt[i:i + chunk, 0] = m.sum(1).cpu()
        cnt[i:i + chunk, 1] = ok[..., 0].sum(1).cpu()
    return out.half().cpu(), cnt


def inten_features(b, p, n):
    """'inten' group, 19 dims, from box_points() output (p (K, cap, 4) box-frame xyz + intensity, n (K, 2) counts):
    in-box / shell point counts (log, density at 20 m), points above / below the box, intensity mean / std / max of
    the in-box points, z extent / h, empty flag, 2x2x2 occupancy of the in-box points."""
    p, n = p.float().to(b.device), n.float().to(b.device)
    K, cap = p.shape[:2]
    valid = torch.arange(cap, device=p.device)[None] < n[:, 1:2]
    half = b[:, None, 3:6] / 2
    inside = (p[..., :3].abs() <= half).all(-1) & valid
    scale = (n[:, 0] / n[:, 1].clamp(min=1))  # stored subset -> region count
    n_in = inside.sum(1).float() * scale
    n_shell = (valid & ~inside).sum(1).float() * scale
    dist = b[:, :2].norm(dim=1)
    above = (valid & (p[..., 2] > half[..., 2])).sum(1).float() * scale
    below = (valid & (p[..., 2] < -half[..., 2])).sum(1).float() * scale
    w = inside.float()
    cnt = w.sum(1).clamp(min=1)
    inten = p[..., 3]
    i_mean = (w * inten).sum(1) / cnt
    i_std = ((w * (inten - i_mean[:, None]) ** 2).sum(1) / cnt).sqrt()
    i_max = torch.where(inside, inten, inten.new_tensor(-1.0)).max(1)[0].clamp(min=0)
    q = (p[..., :3] / (2 * half).clamp(min=1e-2) + 0.5).clamp(0, 0.999)  # [0, 1) in the box
    cell = (q[..., 0] * 2).long() * 4 + (q[..., 1] * 2).long() * 2 + (q[..., 2] * 2).long()
    occ = torch.zeros(K, 8, device=p.device).scatter_add_(1, cell.clamp(0, 7), w) / cnt[:, None]
    zr = torch.where(inside, p[..., 2], p.new_tensor(-9.)).max(1)[0] - torch.where(inside, p[..., 2], p.new_tensor(9.)).min(1)[0]
    zr = (zr / b[:, 5].clamp(min=1e-2)).clamp(0, 1) * (n_in > 1).float()
    return torch.cat([torch.stack([torch.log1p(n_in), torch.log1p(n_shell), n_in / (n_in + n_shell + 1),
                                   torch.log1p(n_in * (dist / 20) ** 2), torch.log1p(above), torch.log1p(below),
                                   i_mean, i_std, i_max, zr, (n_in == 0).float()], 1), occ], 1)


def edge_features(b, p, n, slab=0.3):
    """'edge' group, from box_points() output. Localisation evidence from the raw points around the box (box frame). 19 dims:
    in-box point extent (5 / 95 % quantiles of x, y, normalised to [-1, 1]); log point counts in the 0.3 m slabs just
    outside the 4 side faces and above the top (points there = box too small / shifted); share of in-box points in the
    outer 15 % next to each side face; sensor direction in the box frame; gap between the sensor-facing x / y faces and
    the outermost in-box point on that side; top / bottom gap of the in-box points."""
    p, n = p.float().to(b.device), n.float().to(b.device)
    K, cap = p.shape[:2]
    valid = torch.arange(cap, device=p.device)[None] < n[:, 1:2]
    scale = (n[:, 0] / n[:, 1].clamp(min=1))[:, None]
    half = (b[:, 3:6] / 2).clamp(min=1e-2)[:, None]
    xyz = p[..., :3]
    u = xyz / half
    inside = (u.abs() <= 1).all(-1) & valid
    cnt = inside.sum(1).float()
    has = (cnt > 0).float()[:, None]
    nanu = torch.where(inside[..., None], u[..., :2], u.new_tensor(float('nan')))
    q = torch.nanquantile(nanu, torch.tensor([0.05, 0.95], device=p.device), dim=1)  # (2, K, 2)
    q = torch.nan_to_num(q.permute(1, 0, 2).reshape(K, 4)) * has
    ax, ay, az = xyz[..., 0].abs() - half[..., 0], xyz[..., 1].abs() - half[..., 1], xyz[..., 2].abs() - half[..., 2]
    in_x, in_y, in_z = ax <= 0, ay <= 0, az <= 0
    out = []
    for sgn, a, other in [(1, 0, in_y), (-1, 0, in_y), (1, 1, in_x), (-1, 1, in_x)]:
        d = sgn * xyz[..., a] - half[..., a]
        out.append(torch.log1p((valid & other & in_z & (d > 0) & (d <= slab)).sum(1).float() * scale[:, 0]))
    dz = xyz[..., 2] - half[..., 2]
    out.append(torch.log1p((valid & in_x & in_y & (dz > 0) & (dz <= slab)).sum(1).float() * scale[:, 0]))
    inner = [((inside & (sgn * u[..., a] > 0.7)).sum(1).float() / cnt.clamp(min=1))
             for sgn, a in [(1, 0), (-1, 0), (1, 1), (-1, 1)]]
    c, s = torch.cos(b[:, 6]), torch.sin(b[:, 6])
    sx, sy = -(b[:, 0] * c + b[:, 1] * s), -(-b[:, 0] * s + b[:, 1] * c)  # sensor (origin) in the box frame
    ang = torch.atan2(sy, sx)
    gaps = []
    for a, sv in [(0, sx), (1, sy)]:
        far = torch.where(inside, torch.sign(sv)[:, None] * u[..., a], u.new_tensor(-1.)).max(1)[0]
        gaps.append((1 - far) * has[:, 0] + (1 - has[:, 0]))
    top = 1 - torch.where(inside, u[..., 2], u.new_tensor(-1.)).max(1)[0]
    bot = 1 + torch.where(inside, u[..., 2], u.new_tensor(1.)).min(1)[0]
    return torch.cat([q, torch.stack(out + inner + [torch.cos(ang), torch.sin(ang)] + gaps + [top * has[:, 0], bot * has[:, 0]], 1)], 1)


def _inside(b, p, n):
    """box_points() output -> float xyz (K, cap, 3), half size (K, 1, 3), in-box mask (K, cap)."""
    p, n = p.float().to(b.device), n.float().to(b.device)
    valid = torch.arange(p.shape[1], device=p.device)[None] < n[:, 1:2]
    half = (b[:, 3:6] / 2).clamp(min=1e-2)[:, None]
    xyz = p[..., :3]
    return xyz, half, (xyz.abs() <= half).all(-1) & valid


def vert_features(b, p, n, bins=8):
    """'vert' group, 15 dims, vertical structure of the in-box points (solid-state: elevation is sampled continuously,
    no beam rows): height histogram over the box height (8 shares), 5 / 25 / 50 / 75 / 95 % height quantiles
    (box-normalised, -1 = bottom, 1 = top), covered share of the height (q95 - q05) / 2, share of occupied bins."""
    xyz, half, inside = _inside(b, p, n)
    K = xyz.shape[0]
    uz = xyz[..., 2] / half[..., 2]
    cnt = inside.sum(1).float()
    has = (cnt > 0).float()[:, None]
    hb = ((uz + 1) / 2 * bins).long().clamp(0, bins - 1)
    hist = torch.zeros(K, bins, device=xyz.device).scatter_add_(1, hb, inside.float()) / cnt.clamp(min=1)[:, None]
    q = torch.nanquantile(torch.where(inside, uz, uz.new_tensor(float('nan'))),
                          torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], device=xyz.device), dim=1).t()
    q = torch.nan_to_num(q) * has
    return torch.cat([hist, q, (q[:, 4:5] - q[:, 0:1]) / 2, (hist > 0).float().mean(1, keepdim=True)], 1)


def geo_features(b, p, n):
    """'geo' group, 6 dims, local shape of the in-box points in metres (replaces the intensity cue the solid-state
    sensor lacks): linearity, planarity, scattering from the covariance eigenvalues, |normal_z| and |normal . ray| of
    the smallest-eigenvalue direction, |cos| between the main axis and the box heading."""
    xyz, half, inside = _inside(b, p, n)
    w = inside.float()[..., None]
    cnt = w.sum(1).clamp(min=1)
    mu = (w * xyz).sum(1) / cnt
    d = (xyz - mu[:, None]) * w
    cov = d.transpose(1, 2) @ d / cnt[..., None] + torch.eye(3, device=xyz.device) * 1e-6
    ev, evec = torch.linalg.eigh(cov)  # ascending
    l3, l2, l1 = ev[:, 0].clamp(min=0), ev[:, 1].clamp(min=0), ev[:, 2].clamp(min=1e-9)
    nrm, ax = evec[..., 0], evec[..., 2]
    c, s = torch.cos(b[:, 6]), torch.sin(b[:, 6])
    ray = torch.stack([-(b[:, 0] * c + b[:, 1] * s), -(-b[:, 0] * s + b[:, 1] * c), -b[:, 2]], 1)
    ray = ray / ray.norm(dim=1, keepdim=True).clamp(min=1e-3)  # sensor direction in the box frame
    ok = (inside.sum(1) >= 3).float()
    return torch.stack([(l1 - l2) / l1, (l2 - l3) / l1, l3 / l1, nrm[:, 2].abs(), (nrm * ray).sum(1).abs(),
                        ax[:, 0].abs()], 1) * ok[:, None]


def instance_features(groups, num_class, boxes, scores, labels, pts=None, cascade=None, bp=None):
    """boxes (M, 7), scores (M,), labels (M,) 1..num_class; pts (P, 3 + C) for 'points' / 'inten' / 'edge'
    (xyz, intensity); bp = box_points(pts, boxes) if already computed;
    cascade dict for 'cascade': rpn (M,), stage_scores (S, M), stage_boxes (S, M, 7), proposals (M, 7), selected (M, 7)
    (the NMS-selected box before voting)."""
    feats = []
    if 'base' in groups:
        rng = boxes.new_tensor(RANGE)
        dist = boxes[:, :2].norm(dim=1, keepdim=True)
        view = boxes[:, 6:7] - torch.atan2(boxes[:, 1:2], boxes[:, 0:1])
        feats += [boxes[:, :3] / rng, torch.log(boxes[:, 3:6].clamp(min=1e-2)), torch.cos(boxes[:, 6:7]),
                  torch.sin(boxes[:, 6:7]), dist / rng[0], torch.cos(view), torch.sin(view),
                  F.one_hot(labels.long() - 1, num_class).float(), scores[:, None]]
    if 'points' in groups:
        feats.append(point_stats(pts, boxes))
    if 'cascade' in groups:
        c = cascade
        prop, sb, ss = c['proposals'], c['stage_boxes'], c['stage_scores']
        diag = prop[:, 3:5].norm(dim=1, keepdim=True).clamp(min=1e-2)
        feats += [c['rpn'][:, None], ss.t(), ss.std(0)[:, None] if ss.shape[0] > 1 else ss.new_zeros(ss.shape[1], 1),
                  pair_iou(prop, boxes)[:, None]]
        feats += [pair_iou(sb[k], sb[k + 1])[:, None] for k in range(sb.shape[0] - 1)]
        feats += [(boxes[:, :3] - prop[:, :3]).norm(dim=1, keepdim=True) / diag,
                  torch.log(boxes[:, 3:6].clamp(min=1e-2) / prop[:, 3:6].clamp(min=1e-2)),
                  wrap(boxes[:, 6:7] - prop[:, 6:7]).abs(),
                  (boxes[:, :3] - c['selected'][:, :3]).norm(dim=1, keepdim=True) / diag]
    if {'inten', 'edge', 'vert', 'geo'} & set(groups) and bp is None:  # need pts with intensity (P, 4)
        bp = box_points(pts, boxes)
    if 'inten' in groups:
        feats.append(inten_features(boxes, *bp))
    if 'edge' in groups:
        feats.append(edge_features(boxes, *bp))
    if 'vert' in groups:
        feats.append(vert_features(boxes, *bp))
    if 'geo' in groups:
        feats.append(geo_features(boxes, *bp))
    return torch.cat(feats, 1)


def mlp(cin, cout, hidden=256):
    return nn.Sequential(nn.Linear(cin, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, cout))


class CascadeQualityNet(nn.Module):
    def __init__(self, in_dim, num_class, use_context=True, radius=40.0):
        super().__init__()
        self.num_class, self.use_context, self.radius = num_class, use_context, radius
        self.h_i = mlp(in_dim, 128)
        self.h_c = mlp(128 + 5 + num_class, 64) if use_context else None
        self.h_f = mlp(128 + (64 if use_context else 0), 2)
        self.register_buffer('feat_mean', torch.zeros(in_dim))  # set from the training features before fitting
        self.register_buffer('feat_std', torch.ones(in_dim))

    def forward(self, feats, boxes, labels, chunk=128):
        """One frame: feats (M, in_dim), boxes (M, 7), labels (M,) -> TP logit (M,), predicted IoU (M,)."""
        f_i = F.relu(self.h_i((feats - self.feat_mean) / self.feat_std))
        x = f_i
        if self.use_context:
            f_c = feats.new_zeros(feats.shape[0], 64)
            onehot = F.one_hot(labels.long() - 1, self.num_class).float()
            for i in range(0, feats.shape[0], chunk):
                d = boxes[None, :, :2] - boxes[i:i + chunk, None, :2]  # (m, M, 2) neighbour offset
                dist = d.norm(dim=-1, keepdim=True)
                dh = boxes[None, :, 6:7] - boxes[i:i + chunk, None, 6:7]
                pair = torch.cat([dist / self.radius, d / dist.clamp(min=1e-3), torch.cos(dh), torch.sin(dh),
                                  onehot[None].expand(d.shape[0], -1, -1),
                                  f_i[None].expand(d.shape[0], -1, -1)], -1)
                valid = dist[..., 0] < self.radius
                valid[torch.arange(d.shape[0]), torch.arange(i, i + d.shape[0])] = False  # not itself
                h = self.h_c(pair).masked_fill(~valid[..., None], float('-inf')).max(1)[0]
                f_c[i:i + chunk] = torch.where(torch.isinf(h), torch.zeros_like(h), h)  # no neighbour -> 0
            x = torch.cat([f_i, F.relu(f_c)], 1)
        out = self.h_f(x)
        return out[:, 0], torch.sigmoid(out[:, 1])


class PNQualityNet(nn.Module):
    """CascadeQualityNet whose instance input is [features, PointNet(raw points around the box)].
    Point input (box frame): xyz / (size / 2), xyz in metres / 3, inside flag, intensity ('pn'; 'pnx' drops it)."""

    def __init__(self, in_dim, nc, inten=True, d=32):
        super().__init__()
        self.inten = inten
        self.pn = nn.Sequential(nn.Linear(7 + inten, 64), nn.ReLU(inplace=True), nn.Linear(64, 128), nn.ReLU(inplace=True))
        self.proj = nn.Linear(256, d)
        self.q = CascadeQualityNet(in_dim + d, nc, use_context=False)

    def forward(self, feats, b, labels, p, n):
        """feats (M, in_dim), b (M, 7), labels (M,), p (M, cap, 4) / n (M, 2) from box_points()."""
        p, n = p.float().to(b.device), n.to(b.device)
        valid = (torch.arange(p.shape[1], device=p.device)[None] < n[:, 1:2])[..., None].float()
        u = p[..., :3] / (b[:, None, 3:6] / 2).clamp(min=1e-2)
        x = [u.clamp(-3, 3), p[..., :3] / 3, (u.abs() <= 1).all(-1, keepdim=True).float()]
        if self.inten:
            x.append(p[..., 3:4])
        h = self.pn(torch.cat(x, -1))
        mx = (h * valid - 1e4 * (1 - valid)).max(1)[0] * (n[:, 1:2] > 0).float()
        mean = (h * valid).sum(1) / valid.sum(1).clamp(min=1)
        return self.q(torch.cat([feats, F.relu(self.proj(torch.cat([mx, mean], 1)))], 1), b, labels)


def build_net(cfg, num_class, num_stages):
    groups = cfg.get('GROUPS', ['base', 'points', 'cascade', 'context'])
    pn = [g for g in groups if g in ('pn', 'pnx')]
    if pn:  # PointNet branch on the raw box points ('pnx': without intensity); no context branch
        return PNQualityNet(group_dims(groups, num_class, num_stages), num_class, inten=pn[0] == 'pn'), groups
    return CascadeQualityNet(group_dims(groups, num_class, num_stages), num_class, 'context' in groups,
                             cfg.get('RADIUS', 40.0)), groups


def targets(boxes, labels, gt_boxes, iou_thresh):
    """Max 3D IoU of each box with a same-class GT, and TP = IoU >= iou_thresh[class - 1]."""
    gt = gt_boxes[gt_boxes[:, 3] > 0]
    iou = boxes.new_zeros(boxes.shape[0])
    if gt.shape[0] > 0 and boxes.shape[0] > 0:
        m = iou3d_nms_utils.boxes_iou3d_gpu(boxes[:, :7].contiguous(), gt[:, :7].contiguous())
        m = m * (labels[:, None].long() == gt[None, :, -1].long()).float()
        iou = m.max(1)[0]
    thr = boxes.new_tensor(iou_thresh)[labels.long() - 1]
    return iou, (iou >= thr).float()


def fuse_score(score, logit, weight):
    """score^(1 - w) * sigmoid(logit)^w; w = 1 replaces the detector score (GACE)."""
    return score.clamp(min=1e-6) ** (1 - weight) * torch.sigmoid(logit) ** weight
