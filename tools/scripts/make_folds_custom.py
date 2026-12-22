"""2-fold split of the custom train split (33363 consecutive frames) for out-of-fold CQE dumps.
Frames are a continuous recording (box overlap between frames i and i+20 is still high, gone by ~100), so folds are
alternating contiguous blocks of BLOCK frames: fold = (frame_id // BLOCK) % 2 (balanced scene mix, leakage only at
block edges). Writes ImageSets/train_f{0,1}.txt and custom_infos_train_f{k}.pkl (same order as the txt).
python3 scripts/make_folds_custom.py [../data/custom] [BLOCK=500]"""
import pickle
import sys
from pathlib import Path

R = Path(sys.argv[1] if len(sys.argv) > 1 else '../data/custom')
BLOCK = int(sys.argv[2]) if len(sys.argv) > 2 else 500
ids = (R / 'ImageSets/train.txt').read_text().split()
infos = pickle.load(open(R / 'custom_infos_train.pkl', 'rb'))
assert [x['point_cloud']['lidar_idx'] for x in infos] == ids, 'infos must follow ImageSets/train.txt order'
for k in (0, 1):
    keep = [j for j, i in enumerate(ids) if (int(i) // BLOCK) % 2 == k]
    (R / ('ImageSets/train_f%d.txt' % k)).write_text('\n'.join(ids[j] for j in keep) + '\n')
    pickle.dump([infos[j] for j in keep], open(R / ('custom_infos_train_f%d.pkl' % k), 'wb'))
    print('fold %d: %d frames, %d blocks' % (k, len(keep), len({int(ids[j]) // BLOCK for j in keep})))
