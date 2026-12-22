"""Per-range summary of cqe_research.py --ranges output: for every variant and BEV range bin, mean over checkpoints of
Car (CQE), Ped, Cyc and mAP = mean(Car without CQE, Ped, Cyc), with the gain over base_ in the same bin and the number
of checkpoints where it is higher. All rows use the checkpoints present for both the variant and base_.
  python3 cqe_range_table.py <tsv> [--prefix raw|oof/*/*/shard0_of1.pth] [--base_prefix ...]
"""
import argparse
import collections

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('tsv')
    p.add_argument('--base_prefix', default=None, help='raw tag of the base_ rows (default: the first base_ row)')
    a = p.parse_args()
    rows = collections.defaultdict(dict)  # (prefix, variant, bin) -> run -> [car, ped, cyc]
    for line in open(a.tsv):
        c = line.rstrip('\n').split('\t')
        v, _, b = c[2].partition('|')
        rows[(c[0], v, b or 'all')][c[1]] = [float(x) for x in c[3:6]]
    bprefix = a.base_prefix or next(k[0] for k in rows if k[1] == 'base_')
    bins = sorted({k[2] for k in rows}, key=lambda s: (s != 'all', float(s[1:].split('-')[0]) if s != 'all' else 0))
    variants = sorted({(k[0], k[1]) for k in rows if k[1] != 'base_'})
    for b in bins:
        base = rows[(bprefix, 'base_', b)]
        print('\n== range %s (base = %s)' % (b, bprefix.split('|')[0]))
        print('%-58s %3s  %6s %6s %6s %6s %6s  %6s %5s' % ('variant', 'n', 'CarCQE', 'Car', 'Ped', 'Cyc', 'mAP', 'gain', 'wins'))
        bm = None
        for pre, v in [(bprefix, 'base_')] + variants:
            d = rows.get((pre, v, b), {})
            keys = sorted(k for k in d if k in base)
            if not keys:
                continue
            t = np.array([[d[k][0], base[k][0], d[k][1], d[k][2]] for k in keys])
            m = t[:, 1:].mean(1)
            mb = np.array([np.mean(base[k]) for k in keys])
            print('%-58s %3d  %6.2f %6.2f %6.2f %6.2f %6.2f  %+6.2f %2d/%-2d' % (
                (pre.split('|')[0] + ' ' if pre != bprefix else '') + v, len(keys), *t.mean(0), m.mean(),
                m.mean() - mb.mean(), (m > mb + 1e-9).sum(), len(keys)))


if __name__ == '__main__':
    main()
