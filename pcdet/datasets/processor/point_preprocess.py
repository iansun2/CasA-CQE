"""Point-level preprocessing for the custom solid-state (non-repetitive scanning) LiDAR, before voxelization.

Replaces the original module 1 (SOR filtering) with three sensor-aware operations, each off unless configured:

1. object_sparsify (training augmentation, DATA_AUGMENTOR `random_object_sparsify`)
   Simulates a GT object seen from k times farther away: the angular footprint shrinks by k, so it keeps about
   1 / k^2 of its points. Pattern-aware augmentation (Hu & Waslander, "Pattern-Aware Data Augmentation for LiDAR 3D
   Object Detection", ITSC 2021, arXiv 2112.00050) and PDDA (Li et al., "Domain Generalization of 3D Object Detection
   by Density-Resampling", ECCV 2024) resample along the beams of a spinning LiDAR. A non-repetitive scan has no
   beams (the elevation histogram here is continuous), so the resampling is done on an (azimuth, elevation) grid
   whose cell grows with k: one point per cell, which keeps the remaining points spread over the object like a
   real far scan instead of random holes. Unlike gt_sampling (which hurts on this dataset, -2.3), nothing is pasted:
   the object stays in its real context.

2. angular_resample (preprocessing at train and test, DATA_PROCESSOR `range_density_resample`)
   Range-based density reduction of Corral-Soto et al., "Improving LiDAR 3D Object Detection via Range-based Point
   Cloud Density Optimization" (arXiv 2306.05663): per range ring, keep one point per (azimuth, elevation) cell of a
   given angular resolution (their deterministic grid resampling), to counter the bias of the detector towards the
   dense near range. Here 0-10 m already has 10.9 points per 0.1 m voxel and MAX_POINTS_PER_VOXEL 5 keeps 38% of
   them, so the expected effect is smaller than on Waymo / ONCE.

3. point_attribute (preprocessing at train and test, DATA_PROCESSOR `geometric_point_attribute`)
   The dataset's intensity is always 0 and MeanVFE averages at most 5 points per voxel, so the network never sees how
   many points a voxel had. This writes a geometric attribute into the dead intensity channel (same number of point
   features, so the model shapes do not change):
     density : log(1 + points in the point's voxel, before the MAX_POINTS_PER_VOXEL cut) / log(1 + CAP), clipped to 1
               (point density as a feature: PDV, Hu et al., CVPR 2022; density-aware features, Kim et al.,
               "Rethinking LiDAR Domain Generalization: Single Source as Multiple Density Domains", ECCV 2024)
     height  : height above a local ground estimate (low percentile of z per BEV cell), divided by SCALE
"""
import numpy as np

from ...ops.roiaware_pool3d import roiaware_pool3d_utils


def spherical(points):
    """(N, >=3) -> range (N,), azimuth (N,), elevation (N,) in degrees, sensor at the origin."""
    r_xy = np.linalg.norm(points[:, :2], axis=1)
    az = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
    el = np.degrees(np.arctan2(points[:, 2], r_xy))
    return r_xy, az, el


def one_per_cell(az, el, res, rng=None):
    """Indices that keep one point per (az, el) cell of size res degrees (a random one if rng, else the first)."""
    if az.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    ia = np.floor(az / res).astype(np.int64)
    ie = np.floor(el / res).astype(np.int64)
    key = (ia - ia.min()) * (ie.max() - ie.min() + 1) + (ie - ie.min())
    order = rng.permutation(key.shape[0]) if rng is not None else np.arange(key.shape[0])
    _, first = np.unique(key[order], return_index=True)
    return np.sort(order[first])


def object_sparsify(points, gt_boxes, prob, k_range, base_res, min_points, max_range, rng):
    """Each GT box (closer than max_range, with more than min_points points) is, with probability prob, resampled as if
    k ~ U(k_range) times farther away: one point per angular cell of size base_res * k. At least min_points stay."""
    if gt_boxes.shape[0] == 0 or prob <= 0:
        return points, 0
    inside = roiaware_pool3d_utils.points_in_boxes_cpu(points[:, :3], gt_boxes[:, :7]) > 0  # (M, N)
    _, az, el = spherical(points)
    keep = np.ones(points.shape[0], dtype=bool)
    n_done = 0
    for i in range(gt_boxes.shape[0]):
        idx = np.nonzero(inside[i])[0]
        if idx.shape[0] <= min_points or np.linalg.norm(gt_boxes[i, :2]) > max_range or rng.rand() >= prob:
            continue
        k = rng.uniform(*k_range)
        sel = one_per_cell(az[idx], el[idx], base_res * k, rng)
        if sel.shape[0] < min_points:  # too coarse: keep min_points at random instead
            sel = rng.choice(idx.shape[0], min_points, replace=False)
        drop = np.ones(idx.shape[0], dtype=bool)
        drop[sel] = False
        keep[idx[drop]] = False
        n_done += 1
    return points[keep], n_done


def angular_resample(points, rings):
    """rings: list of (r_min, r_max, res_deg); points in each ring (BEV range) keep one point per angular cell of
    res_deg, deterministically. Points outside every ring are untouched."""
    r_xy, az, el = spherical(points)
    keep = np.ones(points.shape[0], dtype=bool)
    for r_min, r_max, res in rings:
        idx = np.nonzero((r_xy >= r_min) & (r_xy < r_max))[0]
        sel = np.zeros(idx.shape[0], dtype=bool)
        sel[one_per_cell(az[idx], el[idx], res)] = True
        keep[idx[~sel]] = False
    return points[keep]


def voxel_density(points, voxel_size, pc_range, cap):
    """log(1 + number of points in the point's voxel) / log(1 + cap), clipped to [0, 1]."""
    v = np.floor((points[:, :3] - pc_range[:3]) / voxel_size).astype(np.int64)
    key = (v[:, 0] * (v[:, 1].max() + 1) + v[:, 1]) * (v[:, 2].max() + 1) + v[:, 2]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    return np.minimum(np.log1p(cnt[inv]) / np.log1p(cap), 1.0)


def height_above_ground(points, cell, percentile, scale):
    """(z - ground) / scale, ground = the given percentile of z in the point's BEV cell (cell metres)."""
    c = np.floor(points[:, :2] / cell).astype(np.int64)
    c -= c.min(0)
    _, inv = np.unique(c[:, 0] * (c[:, 1].max() + 1) + c[:, 1], return_inverse=True)
    order = np.lexsort((points[:, 2], inv))  # by cell, then z
    inv_s, z_s = inv[order], points[order, 2]
    start = np.r_[0, np.nonzero(np.diff(inv_s))[0] + 1]
    count = np.diff(np.r_[start, inv_s.shape[0]])
    ground = z_s[start + np.floor((count - 1) * percentile / 100.0).astype(np.int64)]
    return (points[:, 2] - ground[inv]) / scale
