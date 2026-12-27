"""Append skinned, single-sided outlines to Lily's existing mesh list.

Only positional seams are welded for calculating geometric normals. Original
UVs, quantized influences, vertex streams and the morph asset stay untouched.
Widths are in millimetres at bind scale, not fixed-width screen pixels.
"""

from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

if __package__:
    from .rig import tangent_space
else:
    from rig import tangent_space


WIDTH_MM = dict(Bangs=1.12, Hair=1.27, Face=1.48, Up=.90, Braid=.78,
                Cloth=1.52, Down=1.57, StockingFoot=1.35, Shoes=1.25, Veil=1.26)


def read_mesh(path):
    with path.open('rb') as f:
        nv, nf = np.fromfile(f, '<i4', 2)
        streams = np.fromfile(f, '<f4', nv*12).reshape(nv, 12)
        skin = [np.fromfile(f, 'u1', nv*4).reshape(nv, 4) for _ in range(2)]
        faces = np.fromfile(f, '<i4', nf*3).reshape(nf, 3)
        if f.read(1) or faces.min() < 0 or faces.max() >= nv:
            raise ValueError(f'Invalid mesh {path}')
    return streams, *skin, faces


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-15)


def _ramp(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3.-2.*t)


def _components(weld, tri):
    groups = weld[tri]
    directed = groups[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    graph = coo_matrix((np.ones(len(directed)), directed.T), shape=(weld.max()+1,)*2)
    _, cc = connected_components(graph, directed=False)
    edges, first, count = np.unique(np.sort(directed, axis=1), axis=0,
                                    return_index=True, return_counts=True)
    return cc, edges, first[count == 1]


def _geometric(positions, tri, weld):
    """Welded angle-weighted normals keep UV seams from splitting the shell.

    Bangs and hair have painted normals facing the same way on opposite
    sides of many strands. Their winding still forms consistent closed tubes.
    """
    xyz = positions[tri]
    sides = np.roll(xyz, -1, axis=1)-xyz
    face = _unit(np.cross(sides[:, 0], sides[:, 1]))
    accum = np.zeros((weld.max()+1, 3))
    for i in range(3):
        a, b = _unit(sides[:, i]), _unit(-sides[:, i-1])
        angle = np.arccos(np.clip((a*b).sum(axis=1), -1., 1.))
        np.add.at(accum, weld[tri[:, i]], angle[:, None]*face)
    return face, _unit(accum)


def _rim(p, tri, weld, boundary, surface, width):
    # A single sheet is visible from either side. Use an outward strip along
    # its cut edge, without placing a second dark sheet behind the veil.
    edge = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)[boundary]
    a, b = edge.T
    direction = _unit(np.cross(p[b]-p[a], surface[boundary//3]))
    outward = np.zeros((weld.max()+1, 3))
    for col in edge.T:
        np.add.at(outward, weld[col], direction)
    ids, local = np.unique(edge, return_inverse=True)
    start, end = local.reshape(-1, 2).T
    shifted = p[ids] + width * _unit(outward)[weld[ids]]
    n = len(ids)
    bands = np.vstack([np.c_[start, end, end+n], np.c_[start, end+n, start+n]])
    # Two windings since the underlying fabric is double-sided. Both windings
    # use the same positions and the same material with back-face culling on.
    return np.tile(ids, 2), np.vstack((p[ids], shifted)), np.vstack((bands, bands[:, ::-1]))


def outline(name, streams, bones, weights, tri):
    """Return new streams, original bone indices and weights, and triangles."""
    p = streams[:, :3].astype(np.float64)
    _, weld = np.unique(np.rint(p*1e5).astype('i4'), axis=0, return_inverse=True)
    weld = weld.ravel()
    cc, edges, boundary = _components(weld, tri)
    surface, normal = _geometric(p, tri, weld)
    width = WIDTH_MM[name] * .001
    if name == 'Veil':
        ids, xyz, triangles = _rim(p, tri, weld, boundary, surface, width)
        shading = streams[ids, 3:6]
    else:
        scale = np.ones(len(normal))
        # Fade to zero at open edges, where the inside of a shell would show.
        endpoints = weld[tri][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)[boundary]
        if name == 'StockingFoot' and len(endpoints):
            # Keep the ankle join continuous with Lily's calf outline instead of fading to 0.
            wy = np.zeros(len(normal))
            wy[weld] = p[:, 1]
            y_cut = float(p[:, 1].max()) - 0.015
            endpoints = endpoints[wy[endpoints] < y_cut]
        scale[endpoints] = 0.
        for _ in range(2):
            current = scale.copy()
            np.minimum.at(scale, edges[:, 0], current[edges[:, 1]]+.43)
            np.minimum.at(scale, edges[:, 1], current[edges[:, 0]]+.43)
        scale = scale[weld]
        if name == 'Face':
            # Restrict the shell to cheeks and jaw. Avoid teeth, eyelashes,
            # lips, brows and animated eyelids. When the jaw opens the central
            # edge becomes occluded instead of duplicating the facial contour.
            group = cc[weld]
            cheek = group == np.bincount(group).argmax()
            x, y = p[:, 0], p[:, 1] - p[cheek, 1].min()
            side = _ramp((abs(x)-.032)/.020)
            jaw = _ramp((.022-y)/.012)
            scale *= cheek * np.maximum(side, jaw) * _ramp((.103-y)/.025)
            scale *= 1.-.22*np.exp(-(x/.017)**2)
        elif name == 'Down':
            # Fine contours on fingers. The arm skin shares the leg atlas.
            # Identify the hands from the common 56-joint palette, even in
            # the lowered-arm rest pose and after body-proportion adjustments.
            hand = np.isin(bones, [15, 19, *range(23, 38), *range(41, 56)])
            scale *= 1.-.46*(hand*weights).sum(axis=1)/255.
        # Lily's PMX uses geometric outward winding. In the Nightreign FLVER
        # samples with culling enabled, cross(b-a,c-a) opposes the front normal.
        # Retaining that PMX order makes this layer visible from the inside.
        direction = normal[weld]
        scale[np.linalg.norm(direction, axis=1) < .9] = 0.
        inflated = p + width*scale[:, None]*direction
        q = inflated[tri]
        expanded = np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0])
        # Tiny curved tips can fold when expanded. Exclude reversed faces.
        mask = ((surface*expanded).sum(axis=1) > 1e-12) & (scale[tri].max(axis=1) > .02)
        ids, local = np.unique(tri[mask], return_inverse=True)
        xyz, triangles = inflated[ids], local.reshape(-1, 3)
        shading = -direction[ids]
        weak = np.linalg.norm(shading, axis=1) < .9
        shading[weak] = -streams[ids[weak], 3:6]
    uv = streams[ids, 6:8]
    tangent = tangent_space(xyz, shading, uv, triangles)
    data = np.c_[xyz, shading, uv, tangent].astype('<f4')
    if (not 0 < len(ids) < 65535 or len(triangles) == 0 or
            not np.isfinite(data).all() or not np.all(weights[ids].sum(axis=1) == 255)
            or np.max(np.linalg.norm(xyz-p[ids], axis=1)) > width+1e-7):
        raise ValueError('Invalid outline geometry for '+name)
    return data, bones[ids], weights[ids], triangles.astype('<i4')


def append(geo, sections):
    """Append Ink* sections after every existing mesh, preserving stream IDs."""
    geo = Path(geo)
    result = list(sections)
    if any(row['Atlas'].startswith('Ink') for row in sections):
        raise ValueError('Source already includes outlines')
    for section in sections:
        part, name = section['Part'], section['Atlas']
        if name not in WIDTH_MM:
            continue
        source = read_mesh(geo/(name+'.mesh'))
        data = outline(name, *source)
        count, faces = len(data[0]), len(data[-1])
        atlas = 'Ink'+name
        with (geo/(atlas+'.mesh')).open('wb') as f:
            np.array([count, faces], '<i4').tofile(f)
            for array in data:
                array.tofile(f)
        result.append(dict(Part=part, Atlas=atlas, Material=sum(s['Part']==part for s in result),
                           Vertices=count, Faces=faces))
    return result
