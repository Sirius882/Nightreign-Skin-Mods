"""Convert Lily's alpha-tested PMX decals and lace to skinned triangles."""

from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/python"))
import shapely


def _silhouette(alpha):
    # Trace half-alpha between texel centres. Sampling at twice the resolution
    # preserves the fine points of the star decal. Expand by half a sample
    # because OpenCV's contours connect the *centres* of foreground samples.
    mask = cv2.resize(alpha, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    contours, tree = cv2.findContours(
        (mask >= 128).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return shapely.Polygon()
    parents = tree[0, :, 3]
    rings = [(c[:, 0].astype(np.float64) + 0.5) * 0.5 for c in contours]
    shapes = []
    for i, ring in enumerate(rings):
        if parents[i] >= 0 or len(ring) < 3:
            continue
        holes = [rings[j] for j in np.flatnonzero(parents == i) if len(rings[j]) >= 3]
        shape = shapely.Polygon(ring, holes).buffer(0.25, quad_segs=2)
        shapes.append(shape.simplify(0.4, preserve_topology=True))
    return shapely.union_all(shapes)


def cutout(uv, tri, texture_path):
    """Clip triangles to a single UV tile and keep source PMX winding.

    Return (sources, bary, faces). Interpolate any per-vertex attribute with
    np.einsum('nki,nk->ni', attr[sources], bary). Merge repeated bone indices
    before choosing the four largest influences at a new vertex.
    """
    with Image.open(texture_path) as image:
        alpha = np.asarray(image.convert("RGBA").getchannel("A"))
    height, width = alpha.shape
    tri = np.asarray(tri, dtype=np.int32).reshape(-1, 3)
    coords = np.asarray(uv, dtype=np.float64)[tri] * (width, height)
    if not np.isfinite(coords).all() or np.any((coords < 0) | (coords > (width, height))):
        raise ValueError("Cutout UVs must be in [0, 1]")
    mask = _silhouette(alpha)
    shapely.prepare(mask)
    transform = coords[:, 1:] - coords[:, :1]
    flat = np.abs(np.linalg.det(transform)) < 1e-10
    polygons = shapely.polygons(coords)
    whole = shapely.covers(mask, polygons)
    # Lily's lace has two PMX triangles whose UVs are a line. Preserve their
    # geometry when opaque without trying to invert a singular UV transform.
    if flat.any():
        centres = coords[flat].mean(axis=1)
        whole[flat] = shapely.intersects_xy(mask, centres[:, 0], centres[:, 1])
    boundary = ~flat & ~whole & shapely.intersects(mask, polygons)

    kept = tri[whole]
    ids, indices = np.unique(kept.ravel(), return_inverse=True)
    sources = np.repeat(ids[:, None], 3, axis=1).tolist()
    bary = [[1.0, 0.0, 0.0] for _ in ids]
    faces = indices.reshape(-1, 3).tolist()
    # Share boundary vertices between neighbouring triangles, but never weld
    # two PMX seams that happen to use the same area of the texture.
    cache = {((v, 1.0),): i for i, v in enumerate(ids)}

    def vertex(corners, weights):
        key = tuple(sorted((v, round(float(w), 8)) for v, w in zip(corners, weights)
                           if w > 5e-9))
        if key not in cache:
            cache[key] = len(sources)
            sources.append(corners)
            bary.append(weights)
        return cache[key]

    for i in np.flatnonzero(boundary):
        part = shapely.intersection(polygons[i], mask)
        pieces = shapely.constrained_delaunay_triangles(part)
        if pieces.is_empty:
            continue
        points = shapely.get_coordinates(pieces).reshape(-1, 4, 2)[:, :3]
        xy = (points - coords[i, 0]) @ np.linalg.inv(transform[i])
        weights = np.concatenate((1 - xy.sum(axis=2, keepdims=True), xy), axis=2)
        weights = np.clip(weights, 0.0, 1.0)
        weights /= weights.sum(axis=2, keepdims=True)
        # A negative determinant in the source triangle's barycentric basis
        # means the triangulator reversed winding, including mirrored islands.
        signs = np.linalg.det(weights)
        weights[signs < 0] = weights[signs < 0, ::-1]
        for corners in weights[np.abs(signs) > 1e-10]:
            face = [vertex(tri[i], w) for w in corners]
            if len(set(face)) == 3:
                faces.append(face)

    return (np.asarray(sources, dtype=np.int32).reshape(-1, 3),
            np.asarray(bary, dtype=np.float32).reshape(-1, 3),
            np.asarray(faces, dtype=np.int32).reshape(-1, 3))
