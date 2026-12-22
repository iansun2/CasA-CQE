"""Scan pattern of the sensor: returns per steradian per frame on an (azimuth, elevation) grid, from raw point clouds.
The 90th percentile over frames per cell approximates the emitted ray density (a cell only returns everything when
something is there to hit). Used by cqe_research.py group 'rdens' (expected in-box points = density x solid angle).
  python3 scan_pattern.py --dataset custom|kitti [--frames 300]
-> <dump root>/scan_pattern.npz (rho (n_az, n_el), az_edges, el_edges in degrees)
"""
import argparse
from pathlib import Path

import numpy as np

ROOT = {'custom': (Path('../data/custom'), Path('../output/cqe/custom')),
        'kitti': (Path('../data/kitti'), Path('../output/cqe/kitti'))}


def load(ds, root, fid):
    if ds == 'custom':
        return np.load(root / 'points' / ('%s.npy' % fid))[:, :3]
    return np.fromfile(root / 'training' / 'velodyne' / ('%s.bin' % fid), dtype=np.float32).reshape(-1, 4)[:, :3]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=list(ROOT))
    p.add_argument('--frames', type=int, default=300)
    p.add_argument('--q', type=float, default=90)
    a = p.parse_args()
    root, out = ROOT[a.dataset]
    ids = [l.strip() for l in open(root / 'ImageSets' / 'train.txt') if l.strip()]
    ids = ids[::max(1, len(ids) // a.frames)][:a.frames]
    az_e, el_e = np.arange(-180, 180.01, 1.0), np.arange(-30, 30.01, 0.25)
    sa = np.radians(1.0) * (np.sin(np.radians(el_e[1:])) - np.sin(np.radians(el_e[:-1])))  # sr per cell (per el row)
    hs = []
    for fid in ids:
        x = load(a.dataset, root, fid)
        r = np.linalg.norm(x, axis=1)
        x = x[r > 1.0]
        az = np.degrees(np.arctan2(x[:, 1], x[:, 0]))
        el = np.degrees(np.arctan2(x[:, 2], np.linalg.norm(x[:, :2], axis=1)))
        hs.append(np.histogram2d(az, el, [az_e, el_e])[0].astype(np.float32))
    h = np.stack(hs)
    rho = np.percentile(h, a.q, axis=0) / sa[None]
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'scan_pattern.npz', rho=rho.astype(np.float32), az_edges=az_e, el_edges=el_e)
    on = rho > 0
    print('%s: %d frames, mean %.0f pts/frame; non-empty cells az [%.0f, %.0f] el [%.2f, %.2f]; rho (k pts/sr) '
          'p10 / p50 / p90 of non-empty cells %.1f / %.1f / %.1f' % (
              a.dataset, len(ids), h.sum((1, 2)).mean(), az_e[:-1][on.any(1)].min(), az_e[1:][on.any(1)].max(),
              el_e[:-1][on.any(0)].min(), el_e[1:][on.any(0)].max(), *np.percentile(rho[on], [10, 50, 90]) / 1e3))
    # azimuth / elevation profile of the pattern (non-uniformity of a non-repetitive scan)
    prof_az = [rho[(az_e[:-1] >= lo) & (az_e[:-1] < lo + 15)][:, on.any(0)].mean() / 1e3 for lo in range(-60, 60, 15)]
    print('  rho by azimuth (-60..60, 15 deg bins, k/sr): %s' % ' '.join('%.0f' % v for v in prof_az))
    rows = on.any(1)
    prof_el = [rho[rows][:, (el_e[:-1] >= lo) & (el_e[:-1] < lo + 4)].mean() / 1e3 for lo in range(-24, 16, 4)]
    print('  rho by elevation (-24..16, 4 deg bins, k/sr): %s' % ' '.join('%.0f' % v for v in prof_el))


if __name__ == '__main__':
    main()
