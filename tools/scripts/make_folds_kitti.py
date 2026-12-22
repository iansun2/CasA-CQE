"""2-fold split of the KITTI train split (3712) by raw drive (devkit mapping), for out-of-fold CQE dumps.
Writes ImageSets/train_f{0,1}.txt, kitti_infos_train_f{k}.pkl, kitti_dbinfos_train_f{k}.pkl (gt_sampling only from the
fold's own frames). Needs train_rand.txt and train_mapping.txt from the KITTI object devkit (mapping/) in ImageSets/. python3 scripts/make_folds_kitti.py [../data/kitti]"""
import pickle
import sys
from collections import defaultdict
from pathlib import Path

R = Path(sys.argv[1] if len(sys.argv) > 1 else '../data/kitti')
rand = [int(x) for x in (R / 'ImageSets/train_rand.txt').read_text().split(',')]
mapping = (R / 'ImageSets/train_mapping.txt').read_text().splitlines()
drive = lambda fid: mapping[rand[int(fid)] - 1].split()[1]  # 'date drive frame' -> drive
ids = {s: (R / ('ImageSets/%s.txt' % s)).read_text().split() for s in ['train', 'val']}
dtr, dva = {drive(i) for i in ids['train']}, {drive(i) for i in ids['val']}
print('drives: train %d, val %d, shared %d' % (len(dtr), len(dva), len(dtr & dva)))
by = defaultdict(list)
for i in ids['train']:
    by[drive(i)].append(i)
folds, n = [[], []], [0, 0]
for d in sorted(by, key=lambda d: -len(by[d])):  # greedy balance by frame count
    k = 0 if n[0] <= n[1] else 1
    folds[k].append(d); n[k] += len(by[d])
print('fold frames', n, 'drives', [len(f) for f in folds])
infos = pickle.load(open(R / 'kitti_infos_train.pkl', 'rb'))
db = pickle.load(open(R / 'kitti_dbinfos_train.pkl', 'rb'))
for k, f in enumerate(folds):
    keep = {i for d in f for i in by[d]}
    (R / ('ImageSets/train_f%d.txt' % k)).write_text('\n'.join(i for i in ids['train'] if i in keep) + '\n')
    sub = [x for x in infos if x['point_cloud']['lidar_idx'] in keep]
    pickle.dump(sub, open(R / ('kitti_infos_train_f%d.pkl' % k), 'wb'))
    dbk = {c: [x for x in v if x['image_idx'] in keep] for c, v in db.items()}
    pickle.dump(dbk, open(R / ('kitti_dbinfos_train_f%d.pkl' % k), 'wb'))
    print('fold %d: %d infos, db %s' % (k, len(sub), {c: len(v) for c, v in dbk.items() if c in ['Car', 'Pedestrian', 'Cyclist']}))
