"""Train the cascade-aware quality net (pcdet/models/model_utils/cascade_quality.py) on a frozen detector.

  dump : run shard K of N of a split (default train) with the frozen detector; save, per frame, the features and
         targets of the final detections (after NMS + voting) that CASCADE_QUALITY sees at test time
         python3 cqe_dump.py dump --cfg_file CFG --ckpt CKPT --out DIR --shard 0 --nshard 4
  fit  : fit the net on one or more dump dirs (e.g. several checkpoints), hold out --val_frac of the frames to report
         loss / AUC / Spearman(score, IoU) per class, save the net for MODEL.POST_PROCESSING.CASCADE_QUALITY.CKPT
         python3 cqe_dump.py fit --cfg_file CFG --data DIR [DIR ...] --out cq.pth
CFG is the detector config that holds the CASCADE_QUALITY block (GROUPS, IOU_THRESH, ...); dump forces DUMP True.
Evaluation on val then goes through test.py with the same CFG (CKPT set, DUMP False).
"""
import argparse
import random
import time
from pathlib import Path

import torch

from pcdet.config import cfg
from pcdet.models import load_data_to_gpu
from pcdet.models.model_utils import cascade_quality as cq
from pcdet.utils import common_utils
from post_replay import build


def dump(args, logger):
    split = ['DATA_CONFIG.DATA_SPLIT.test', args.split,
             'DATA_CONFIG.INFO_PATH.test', "['%s_infos_%s.pkl']" % (args.info_prefix, args.split),
             'MODEL.POST_PROCESSING.CASCADE_QUALITY.DUMP', 'True']
    if args.raw:
        split += ['MODEL.POST_PROCESSING.CASCADE_QUALITY.DUMP_RAW', 'True',  # cqe_research.py expects these feature columns
                  'MODEL.POST_PROCESSING.CASCADE_QUALITY.GROUPS', "['base', 'points', 'cascade']"]
    args.set_cfgs = split + (args.set_cfgs or [])
    test_set, test_loader, model = build(args, logger)
    attr = '%s_infos' % args.info_prefix  # custom_infos / kitti_infos: __getitem__ reads infos[index]
    infos = getattr(test_set, attr)
    assert [i['point_cloud']['lidar_idx'] for i in infos] == list(test_set.sample_id_list)
    sl = slice(args.shard, args.max_frames * args.nshard if args.max_frames else None, args.nshard)
    setattr(test_set, attr, infos[sl])
    test_set.sample_id_list = test_set.sample_id_list[sl]
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=False)
    model.cuda().eval()
    t0 = time.time()
    with torch.no_grad():
        for batch_dict in test_loader:
            load_data_to_gpu(batch_dict)
            model(batch_dict)
    out = Path(args.out) / ('shard%d_of%d.pth' % (args.shard, args.nshard))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'ckpt': args.ckpt, 'cfg_file': args.cfg_file, 'split': args.split,
                'num_stages': model.roi_head.stages, 'frames': model.cq_records}, out)
    logger.info('shard %d/%d: %d frames in %.1f s -> %s' % (args.shard, args.nshard, len(model.cq_records),
                                                           time.time() - t0, out))


def sigmoid_focal(logit, target, alpha=0.25, gamma=2.0):
    p = torch.sigmoid(logit)
    ce = torch.nn.functional.binary_cross_entropy_with_logits(logit, target, reduction='none')
    pt = p * target + (1 - p) * (1 - target)
    return ((alpha * target + (1 - alpha) * (1 - target)) * (1 - pt) ** gamma * ce).sum()


def rank(x):
    r = torch.empty_like(x)
    r[x.argsort()] = torch.arange(len(x), dtype=x.dtype, device=x.device)
    return r


def spearman(a, b):
    if len(a) < 3:
        return float('nan')
    return torch.corrcoef(torch.stack([rank(a), rank(b)]))[0, 1].item()


def auc(score, tp):
    pos, n_pos = tp > 0, int(tp.sum())
    if n_pos == 0 or n_pos == len(tp):
        return float('nan')
    r = rank(score) + 1
    return ((r[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(tp) - n_pos))).item()


def report(net, frames, class_names, logger, tag):
    s0, s1, ious, tps, labels = [], [], [], [], []
    with torch.no_grad():
        for f in frames:
            logit, _ = net(f['feats'].cuda(), f['boxes'].cuda(), f['labels'].cuda())
            s0.append(f['scores']); s1.append(torch.sigmoid(logit).cpu())
            ious.append(f['iou']); tps.append(f['tp']); labels.append(f['labels'])
    s0, s1, ious, tps, labels = map(torch.cat, (s0, s1, ious, tps, labels))
    for k, name in enumerate(class_names):
        m = labels == k + 1
        logger.info('%s %-10s n=%6d tp=%5d  AUC %.3f -> %.3f  Spearman(score, IoU) %.3f -> %.3f'
                    % (tag, name, int(m.sum()), int(tps[m].sum()), auc(s0[m], tps[m]), auc(s1[m], tps[m]),
                       spearman(s0[m], ious[m]), spearman(s1[m], ious[m])))


def fit(args, logger):
    from pcdet.config import cfg_from_yaml_file
    cfg_from_yaml_file(args.cfg_file, cfg)
    cq_cfg = cfg.MODEL.POST_PROCESSING.CASCADE_QUALITY
    frames, num_stages = [], None
    for d in args.data:
        for f in sorted(Path(d).glob('shard*_of*.pth')):
            r = torch.load(f)
            num_stages = r['num_stages']
            frames += [x for x in r['frames'] if x['feats'].shape[0] > 0]
    random.Random(0).shuffle(frames)  # frames of different dumps are mixed; held-out frames are disjoint ids
    ids = sorted({f['frame_id'] for f in frames})
    held = set(random.Random(1).sample(ids, int(len(ids) * args.val_frac)))
    train = [f for f in frames if f['frame_id'] not in held]
    val = [f for f in frames if f['frame_id'] in held]
    logger.info('%d frames (%d train / %d held out) from %s' % (len(frames), len(train), len(val), args.data))

    if args.groups:  # ablation on a full dump: keep only the columns of these groups (dump order base, points, cascade)
        dims = {'base': 12 + len(cfg.CLASS_NAMES), 'points': 13, 'cascade': 8 + 2 * num_stages}
        cols, c0 = [], 0
        for g in ['base', 'points', 'cascade']:
            if g in cq_cfg.GROUPS:
                if g in args.groups:
                    cols += list(range(c0, c0 + dims[g]))
                c0 += dims[g]
        assert c0 == frames[0]['feats'].shape[1], 'dump columns do not match the config GROUPS'
        for f in frames:
            f['feats'] = f['feats'][:, cols]
        cq_cfg.GROUPS = args.groups
        logger.info('groups %s: %d of %d feature columns' % (args.groups, len(cols), c0))
    net, groups = cq.build_net(cq_cfg, len(cfg.CLASS_NAMES), num_stages)
    feats = torch.cat([f['feats'] for f in train])
    net.feat_mean.copy_(feats.mean(0)); net.feat_std.copy_(feats.std(0).clamp(min=1e-3))
    net.cuda()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    steps = args.epochs * ((len(train) + args.frames_per_step - 1) // args.frames_per_step)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    w_iou = cq_cfg.get('IOU_LOSS_WEIGHT', 0.5)
    for ep in range(args.epochs):
        random.Random(ep).shuffle(train)
        net.train()
        tot, nbox, t0 = 0.0, 0, time.time()
        for i in range(0, len(train), args.frames_per_step):
            loss, n = 0.0, 0
            for f in train[i:i + args.frames_per_step]:
                logit, iou = net(f['feats'].cuda(), f['boxes'].cuda(), f['labels'].cuda())
                loss = loss + sigmoid_focal(logit, f['tp'].cuda()) + w_iou * (iou - f['iou'].cuda()).abs().sum()
                n += logit.shape[0]
            opt.zero_grad()
            (loss / max(n, 1)).backward()
            opt.step(); sched.step()
            tot += loss.item(); nbox += n
        net.eval()
        logger.info('epoch %d: loss %.4f (%.0f s)' % (ep + 1, tot / max(nbox, 1), time.time() - t0))
        report(net, val, cfg.CLASS_NAMES, logger, 'held-out')
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': net.cpu().state_dict(), 'groups': groups, 'data': args.data}, out)
    logger.info('saved %s' % out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['dump', 'fit'])
    p.add_argument('--cfg_file', required=True)
    p.add_argument('--ckpt')
    p.add_argument('--out', required=True, help='dump: dir for shard*_of*.pth; fit: net .pth')
    p.add_argument('--split', default='train')
    p.add_argument('--info_prefix', default='custom', help='custom | kitti: <prefix>_infos_<split>.pkl')
    p.add_argument('--raw', action='store_true', help='dump: also every raw signal (DUMP_RAW), for tools/cqe_research.py')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--nshard', type=int, default=1)
    p.add_argument('--max_frames', type=int, default=0, help='dump: only the first N frames of this shard (smoke test)')
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--data', nargs='*', help='fit: dump dirs')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--frames_per_step', type=int, default=16)
    p.add_argument('--val_frac', type=float, default=0.1)
    p.add_argument('--groups', nargs='*', help="fit: subset of the config GROUPS (ablation), e.g. base points context;"
                   " evaluate with --set MODEL.POST_PROCESSING.CASCADE_QUALITY.GROUPS \"['base','points','context']\"")
    p.add_argument('--set', dest='set_cfgs', nargs='*', default=None)
    args = p.parse_args()
    logger = common_utils.create_logger()
    dump(args, logger) if args.mode == 'dump' else fit(args, logger)


if __name__ == '__main__':
    main()
