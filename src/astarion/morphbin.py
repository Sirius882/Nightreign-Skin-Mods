"""Build an NRMORPH2 expression asset from Astarion's hybrid bone + blendshape head rig."""
from pathlib import Path
import struct
import numpy as np

from . import config, face, rig
from .glb import load_mesh

_HEADER = struct.Struct('<8s15i6f5i32s')
_MESH = struct.Struct('<iiiii')
_KEY = struct.Struct('<128sII')
_CLIP = struct.Struct('<32s4I')
_CONTROL = struct.Struct('<III7f')
_BASE = np.dtype([('p', '<f4', 3), ('n', '<f4', 3), ('rest', '<f4', 3), ('packed', 'u1', 4)])
_DELTA = np.dtype([('id', '<u4'), ('p', '<f4', 3), ('n', '<f4', 3)])
_FLVER = np.dtype([('vec', '<f4', 8), ('skin', 'u1', 8)])

MORPH_ATLASES = ('Face', 'Eyes', 'Mouth', 'Eyelashes')


def _geometry(decoded_dir: Path, model_id=config.SOURCE_ID):
    tables, vertices, triangles = [], [], []
    atlas_sources = {atlas: items for part, atlas, items in config.GROUPS if part == 'bd'}
    bd_groups = [g for g in config.GROUPS if g[0] == 'bd']
    mappings = []
    start = 0

    with (decoded_dir / f'bd_m_{model_id}.decoded').open('rb') as f:
        count = struct.unpack('<I', f.read(4))[0]
        if count != len(bd_groups):
            raise ValueError(f'Expected {len(bd_groups)} bd meshes, got {count}')
        for i, (_, atlas, items) in enumerate(bd_groups):
            name = f.read(f.read(1)[0]).decode('ascii')
            nv, nf = struct.unpack('<II', f.read(8))
            if name != f'Astarion_{atlas}_D':
                raise ValueError(f'FLVER mesh {i} has unexpected atlas {name}')
            if atlas not in MORPH_ATLASES:
                f.seek(_FLVER.itemsize * nv + 12 * nf, 1)
                continue
            geo = np.fromfile(f, _FLVER, nv)['vec']
            tri = np.fromfile(f, '<i4', 3 * nf).reshape(-1, 3)
            meshes = [load_mesh(config.GLB_DIR / fn, mname) for fn, mname in atlas_sources[atlas]]
            assert sum(len(m.pos) for m in meshes) == nv, f'{atlas} vertex count mismatch'
            base = np.zeros(nv, _BASE)
            base['p'] = base['rest'] = geo[:, :3]
            base['n'] = geo[:, 3:6]
            base['packed'][:, :3] = np.rint(127.0 + 127.0 * base['n']).astype('u1')
            tables.append((i * 6, nv, start, 6, -1))
            vertices.append(base)
            triangles.append(tri + start)
            mappings.append((atlas, meshes))
            start += nv
        if f.read(1):
            raise ValueError('Trailing data in decoded FLVER')
    return tables, np.concatenate(vertices), mappings, np.concatenate(triangles)


def _sample_clip(spec: dict, mappings) -> np.ndarray:
    chunks = []
    for _, meshes in mappings:
        for gm in meshes:
            chunks.append(face.mesh_delta(gm, spec, config.SCALE))
    return np.concatenate(chunks, axis=0)


def _geometric_normals(pos, tri):
    p = pos[tri]
    area = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    normal = np.zeros_like(pos)
    for col in tri.T:
        np.add.at(normal, col, area)
    return rig.unit(normal)


def _sparse(base, tri, original, displacement):
    ids = np.flatnonzero(np.linalg.norm(displacement, axis=1) > 1e-6)
    target = _geometric_normals(base['p'].astype(float) + displacement, tri)[ids]
    rest = original[ids]
    axis = np.cross(rest, target)
    dot = (rest * target).sum(1, keepdims=True)
    good = ((dot > -0.99999) & ((rest * rest).sum(1, keepdims=True) > 0.999)
            & ((target * target).sum(1, keepdims=True) > 0.999))
    normal = base['n'][ids].astype(float)
    spin = np.cross(axis, normal)
    change = spin + np.cross(axis, spin) / np.maximum(1.0 + dot, 0.00001)
    records = np.empty(len(ids), _DELTA)
    records['id'] = ids
    records['p'] = displacement[ids]
    records['n'] = np.where(good, change, 0.0)
    return records


def _verify(blob, skin_ids, tables, base, expected):
    h = _HEADER.unpack_from(blob)
    magic, version, nk, nc, nm, nv, nd, nctrl, blink = h[:9]
    assert (magic, version, nk, nc, nm, nv, nctrl, blink) == (
        b'NRMORPH2', 2, 14, 15, len(tables), len(base), 14, 0
    )
    assert h[23:25] == (3, len(skin_ids)) and h[-1].rstrip(b'\0') == config.FACE_TAG.encode()
    offset = _HEADER.size

    def read(dtype, count):
        nonlocal offset
        val = np.frombuffer(blob, dtype, count, offset)
        offset += count * val.dtype.itemsize
        return val

    def table(fmt, count):
        nonlocal offset
        end = offset + fmt.size * count
        rows = list(fmt.iter_unpack(blob[offset:end]))
        offset = end
        return rows

    assert np.array_equal(read('<i4', len(skin_ids)), skin_ids)
    assert table(_MESH, nm) == tables
    assert not read('<f4', nk).any()
    keys, clips, controls = table(_KEY, nk), table(_CLIP, nc), table(_CONTROL, nctrl)
    vertices, deltas = read(_BASE, nv), read(_DELTA, nd)
    assert offset == len(blob) and np.array_equal(vertices, base)
    cursor = 0
    for name, first, count in keys:
        rows = deltas[first:first + count]
        idx = rows['id']
        assert name[0] and first == cursor and count and idx.max() < nv and np.all(idx[1:] > idx[:-1])
        norms = np.linalg.norm(vertices['n'][idx] + rows['n'], axis=1)
        assert ((norms > 0.95) & (norms < 1.05)).all(), f'Bad normal norm in {name}: [{norms.min()}, {norms.max()}]'
        cursor += count
    assert cursor == nd and keys[blink][0].rstrip(b'\0') == b'E_Close'
    for (raw, first, count, _, _), (label, target) in zip(clips, expected.items()):
        result = np.zeros_like(target)
        for key, kind, _, amount, *_ in controls[first:first + count]:
            assert kind == 1 and key < nk
            _, start, n = keys[key]
            rows = deltas[start:start + n]
            result[rows['id']] += amount * rows['p']
        assert raw.rstrip(b'\0').decode() == label and np.allclose(target, result, atol=1e-6)


def write_morph(out_path, decoded_dir: Path, skin_ids):
    skin_ids = tuple(map(int, skin_ids))
    assert len(skin_ids) == 10 and 1720001 <= skin_ids[0] <= 1720010
    tables, base, mappings, tri = _geometry(decoded_dir)
    poses = {name: _sample_clip(spec, mappings) for name, spec in face.EXPRESSIONS.items()}
    assert not poses['基础'].any()

    order = ['闭眼'] + [label for label in poses if label not in ('基础', '闭眼')]
    keys, clips, controls, sparse = [], [], [], []
    original = _geometric_normals(base['p'].astype(float), tri)
    nd = 0
    for i, label in enumerate(order):
        data = _sparse(base, tri, original, poses[label])
        name = b'E_Close' if i == 0 else f'Astarion_{label}'.encode()
        keys.append(_KEY.pack(name, nd, len(data)))
        sparse.append(data.tobytes())
        nd += len(data)
    for label in poses:
        clips.append(_CLIP.pack(label.encode(), len(controls), int(label != '基础'), 0, 0))
        if label != '基础':
            controls.append(_CONTROL.pack(order.index(label), 1, 0, 1.0, 0, 0, 0, 0, 0, 0))

    header = _HEADER.pack(
        b'NRMORPH2', 2, len(keys), len(clips), len(tables), len(base),
        nd, len(controls), 0, 0, 0, 4, 7, 9, 13, 6,
        0.1, 3.0, 5.0, 0.06, 0.035, 0.1, 115, 3, len(skin_ids), 0, 0,
        config.FACE_TAG.encode(),
    )
    blob = b''.join([
        header,
        np.asarray(skin_ids, '<i4').tobytes(),
        *(_MESH.pack(*row) for row in tables),
        bytes(len(keys) * 4),
        *keys, *clips, *controls, base.tobytes(), *sparse,
    ])
    _verify(blob, skin_ids, tables, base, poses)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(blob)
    assert dest.read_bytes() == blob
    return {
        'name': config.FACE_TAG, 'keys': len(keys), 'clips': len(clips),
        'meshes': len(tables), 'vertices': len(base), 'deltas': nd,
        'streams': [row[0] for row in tables], 'skinIds': list(skin_ids),
    }
