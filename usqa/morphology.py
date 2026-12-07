"""Fast binary morphology with the original physical structuring elements."""
import numpy as np
from scipy import ndimage as ndi


def rectangle(mask, ry, rx, opening):
    """Exact rectangular opening/closing, including false exterior pixels."""
    first = ndi.minimum_filter1d if opening else ndi.maximum_filter1d
    second = ndi.maximum_filter1d if opening else ndi.minimum_filter1d
    p = np.pad(mask, ((ry, ry), (rx, rx)), mode="edge")
    for axis, size in ((0, 2 * ry + 1), (1, 2 * rx + 1)):
        p = first(p, size, axis=axis, mode="constant", cval=0)
    for axis, size in ((0, 2 * ry + 1), (1, 2 * rx + 1)):
        p = second(p, size, axis=axis, mode="constant", cval=0)
    return p[ry:-ry, rx:-rx]


def _within_radius(a, dx, dy, radius, boundary_offsets):
    """Whether a zero pixel lies within the original physical disk."""
    idx = ndi.distance_transform_edt(a, sampling=(dy, dx),
                                    return_distances=False, return_indices=True)
    y, x = np.ogrid[:a.shape[0], :a.shape[1]]
    squared = ((idx[1] - x) * dx)**2 + ((idx[0] - y) * dy)**2
    result = squared <= radius**2
    # Resolve floating-point ties against the original discrete footprint.
    tol = 32 * np.finfo(float).eps * max(1., radius**2)
    by, bx = np.nonzero(np.abs(squared - radius**2) <= tol)
    if len(by):
        exact = squared[by, bx] < radius**2 - tol
        for oy, ox in boundary_offsets:
            yy, xx = by + oy, bx + ox
            valid = (yy >= 0) & (yy < a.shape[0]) & (xx >= 0) & (xx < a.shape[1])
            exact[valid] |= ~a[yy[valid], xx[valid]]
        result[by, bx] = exact
    return result


def disk_opening(mask, dx, dy, radius=1.5):
    """Opening with the same elliptical pixel footprint as the original."""
    ry, rx = int(np.ceil(radius / dy)), int(np.ceil(radius / dx))
    y, x = np.ogrid[-ry:ry+1, -rx:rx+1]
    squared = (x * dx)**2 + (y * dy)**2
    disk = squared <= radius**2
    p = np.pad(mask, ((ry, ry), (rx, rx)), mode="edge")
    # Small footprints are usually faster with the original implementation.
    if disk.size <= 400:
        return ndi.binary_opening(p, structure=disk)[ry:-ry, rx:-rx]
    tol = 32 * np.finfo(float).eps * max(1., radius**2)
    near = np.argwhere(disk & (np.abs(squared - radius**2) <= tol))
    offsets = near - np.array([ry, rx])
    # Explicit zero exterior reproduces scipy's binary erosion border.
    eroded = ~_within_radius(np.pad(p, 1, constant_values=False), dx, dy,
                              radius, offsets)[1:-1, 1:-1]
    if not eroded.any():
        return eroded[ry:-ry, rx:-rx]
    opened = _within_radius(~eroded, dx, dy, radius, offsets)
    return opened[ry:-ry, rx:-rx]
