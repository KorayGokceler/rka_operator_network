"""Pictures of a triangle mesh for the reports: parallel projection, one light, hidden surfaces removed. numpy only, no
screen and no graphics card; the same mesh gives the same pixels."""
from __future__ import annotations

import numpy as np

SAMPLE = 2                 # picture points per pixel in each direction
STEP = 0.8                 # largest distance of two samples on a triangle, in picture points (no holes below 0.86)
CHUNK = 600_000            # samples handled at once
MAX_DIVISION = 4096        # of a triangle edge; a side is at most about 2000 picture points long

# name -> (right, up, towards the viewer)
VIEWS = {"top": ((1, 0, 0), (0, 1, 0), (0, 0, 1)), "side": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
         "front": ((0, 1, 0), (0, 0, 1), (1, 0, 0))}


def _oblique(azimuth: float, elevation: float) -> tuple:
    a, e = np.radians(azimuth), np.radians(elevation)
    d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    return tuple(right), tuple(np.cross(d, right)), tuple(d)


VIEWS["oblique"] = _oblique(-55.0, 28.0)


def extent(v: np.ndarray, view: str) -> tuple[float, float]:
    """Width and height (m) of the mesh in a view."""
    p = np.asarray(v, np.float64) @ np.array(VIEWS[view][:2], np.float64).T
    w, h = np.ptp(p, axis=0)
    return float(w), float(h)


def render(v: np.ndarray, t: np.ndarray, view: str, width: int, height: int, metres_per_pixel: float) -> bytes:
    """Grey picture (``width * height`` bytes, white background) with the middle of the mesh in its centre.

    Every triangle is covered with a grid of samples finer than the pixels; of the samples of a pixel the nearest to the
    viewer stays. Edges are drawn when the triangles are large enough to be told apart."""
    W, H = width * SAMPLE, height * SAMPLE
    basis = np.array(VIEWS[view], np.float64)
    t = np.asarray(t, np.int64)
    p = np.asarray(v, np.float64) @ basis.T
    middle = 0.5 * (p[:, :2].min(0) + p[:, :2].max(0))
    scale = SAMPLE / metres_per_pixel
    xy = (p[:, :2] - middle) * scale * (1, -1) + (0.5 * W, 0.5 * H)
    tri = np.concatenate([xy, p[:, 2:] * scale], axis=1)[t]                       # (Nt, 3, 3)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
    light = np.array([-0.35, -0.55, 0.76])                                         # from the upper left (y goes down)
    shade = 88 + 150 * np.abs(normal @ light)
    sides = np.linalg.norm((tri - np.roll(tri, -1, axis=1))[:, :, :2], axis=2)
    lines = float(np.median(sides.max(1))) > 7 * SAMPLE
    division = np.clip(np.ceil(sides.max(1) / STEP), 1, MAX_DIVISION).astype(np.int64)

    depth = np.full(W * H, -np.inf)
    gray = np.full(W * H, 255.0)
    # the same division for a group of similar triangles: steps of about 10 %
    level = np.unique(np.ceil(1.1 ** np.arange(0, 90)).astype(np.int64))
    group = level[np.minimum(np.searchsorted(level, division), level.size - 1)]
    for n in np.unique(group):
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        i, j = i[keep], j[keep]
        bary = np.stack([n - i - j, i, j], axis=1) / n
        edge = lines & ((i == 0) | (j == 0) | (i + j == n))
        members = np.flatnonzero(group == n)
        size = max(1, CHUNK // len(bary))
        for a in range(0, len(members), size):
            m = members[a:a + size]
            s = np.einsum("sk,mkc->msc", bary, tri[m])
            x, y = np.floor(s[..., 0]).astype(np.int64), np.floor(s[..., 1]).astype(np.int64)
            inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            pixel = (y * W + x)[inside]
            z = s[..., 2][inside]
            c = (shade[m][:, None] * np.where(edge, 0.5, 1.0)[None])[inside]
            order = np.argsort(z, kind="stable")                                   # the nearest is written last
            pixel, z, c = pixel[order], z[order], c[order]
            near = np.full(W * H, -np.inf) if len(pixel) > W * H // 8 else None
            if near is None:                                                       # few samples: only their pixels
                pixel, last = np.unique(pixel[::-1], return_index=True)
                z, c = z[::-1][last], c[::-1][last]
            else:
                near[pixel] = z
                tone = np.empty(W * H)
                tone[pixel] = c
                pixel = np.flatnonzero(near > -np.inf)
                z, c = near[pixel], tone[pixel]
            win = z > depth[pixel]
            depth[pixel[win]], gray[pixel[win]] = z[win], c[win]
    g = gray.reshape(height, SAMPLE, width, SAMPLE).mean(axis=(1, 3))
    return np.clip(np.rint(g), 0, 255).astype(np.uint8).tobytes()
