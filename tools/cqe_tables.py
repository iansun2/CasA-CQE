"""Summary tables from cqe_research TSVs (KITTI: 3 runs x ep46-50; custom: 5 runs x ep46-50).
Car is reported with CQE and without (detector score); mAP = mean(Car without CQE, Ped, Cyc), --car_cqe: Car with CQE.
last5 = mean over all ckpts; best = per run the epoch with the highest mAP, then mean over runs.
  python3 cqe_tables.py --rows 'label=file::prefix::variant[::run regex]' ...  (first row is the base)
"""
import argparse
import collections
import re

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', nargs='+', required=True, help='label=file::prefix::variant[::run regex]  (first row = base)')
    p.add_argument('--car_cqe', action='store_true', help='mAP with the CQE Car AP instead of the detector Car AP')
    args = p.parse_args()
    base = None
    rows = []
    for spec in args.rows:
        label, rest = spec.split('=', 1)
        f, prefix, variant, *rx = rest.split('::')
        d = {}
        for line in open(f):
            c = line.rstrip('\n').split('\t')
            if c[0] == prefix and c[2] == variant and (not rx or re.fullmatch(rx[0], c[1])):
                d[c[1]] = [float(x) for x in c[3:6]]  # run_e -> Car Ped Cyc (Moderate)
        rows.append((label, d))
        if base is None:
            base = d
    print('%-40s %3s | %-38s | %-38s' % ('', 'n', 'last5: Car(CQE) Car Ped Cyc mAP', 'best: Car(CQE) Car Ped Cyc mAP'))
    for label, d in rows:
        keys = sorted(k for k in d if k in base)
        tab = {k: [d[k][0], base[k][0], d[k][1], d[k][2]] for k in keys}
        for k in keys:
            tab[k].append(np.mean([tab[k][0 if args.car_cqe else 1]] + tab[k][2:4]))
        last5 = np.mean([tab[k] for k in keys], 0)
        runs = collections.defaultdict(list)
        for k in keys:
            runs[k.rsplit('_e', 1)[0]].append(tab[k])
        best = np.mean([max(v, key=lambda x: x[4]) for v in runs.values()], 0)
        print('%-40s %3d | %s | %s' % (label, len(keys), ' '.join('%6.2f' % x for x in last5),
                                         ' '.join('%6.2f' % x for x in best)))


if __name__ == '__main__':
    main()
