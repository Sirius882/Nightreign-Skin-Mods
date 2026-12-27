"""Build an NRMORPH2 expression asset from Lily's PMX and verified body FLVER."""
from pathlib import Path
import struct

import numpy as np

if __package__:
    from . import lily_face, rig
else:
    import lily_face
    import rig


_HEADER = struct.Struct("<8s15i6f5i32s")
_MESH = struct.Struct("<iiiii")
_KEY = struct.Struct("<128sII")
_CLIP = struct.Struct("<32s4I")
_CONTROL = struct.Struct("<III7f")
_BASE = np.dtype([("p", "<f4", 3), ("n", "<f4", 3), ("rest", "<f4", 3),
                  ("packed", "u1", 4)])
_DELTA = np.dtype([("id", "<u4"), ("p", "<f4", 3), ("n", "<f4", 3)])
_FLVER = np.dtype([("vec", "<f4", 8), ("skin", "u1", 8)])


def _geometry(model, folder):
    # The standard six-stream template has POSITION0/NORMAL0 first and no
    # separate POSITION2. Stream indices are cumulative across body meshes.
    tables, vertices, pmx_ids, triangles = [], [], [], []
    start = 0
    with (Path(folder) / "bd_m_5050.decoded").open("rb") as f:
        sections = [g for g in rig.GROUPS if g[0] == "bd"]
        count = struct.unpack("<I", f.read(4))[0]
        if count < len(sections):
            raise ValueError("Unexpected FLVER mesh count")
        for i, (_, atlas, mats) in enumerate(sections):
            name = f.read(f.read(1)[0]).decode("ascii")
            nv, nf = struct.unpack("<II", f.read(8))
            if name != f"Lily_{atlas}_D":
                raise ValueError(f"FLVER mesh {i} has unexpected atlas {name}")
            if atlas not in ("Face", "Eye"):
                f.seek(_FLVER.itemsize * nv + 12 * nf, 1)
                continue
            parts = [model.materials[j] for j in mats]
            faces = np.concatenate([model.tri[m.start:m.start + m.count] for m in parts])
            ids, inv = np.unique(faces.ravel(), return_inverse=True)
            if (len(ids), len(faces)) != (nv, nf):
                raise ValueError(f"Mesh size mismatch for {name}")
            geo = np.fromfile(f, _FLVER, nv)["vec"]
            tri = np.fromfile(f, "<i4", 3 * nf).reshape(-1, 3)
            if (not np.array_equal(tri, inv.reshape(-1, 3)[:, [0,2,1]])
                    or not np.allclose(geo[:, 6:], model.uv[ids], atol=.00025, rtol=0)
                    or not np.isfinite(geo).all()):
                raise ValueError(f"Unexpected FLVER vertex order for {name}")
            base = np.zeros(nv, _BASE)
            base["p"] = base["rest"] = geo[:, :3]
            base["n"] = geo[:, 3:6]
            base["packed"][:, :3] = np.rint(127 + 127 * base["n"]).astype("u1")
            tables.append((i * 6, nv, start, 6, -1))
            vertices.append(base)
            pmx_ids.append(ids)
            triangles.append(tri + start)
            start += nv
        for _ in range(count-len(sections)):
            name = f.read(f.read(1)[0]).decode("ascii")
            nv, nf = struct.unpack("<II", f.read(8))
            if (not (name.startswith("Lily_Ink") or name in ("Lily_Down_D", "Lily_StockingFoot_D"))
                    or len(f.read(_FLVER.itemsize*nv+12*nf)) != _FLVER.itemsize*nv+12*nf):
                raise ValueError(f"Invalid appended stream: {name}")
        if f.read(1) or [row[0] for row in tables] != [12, 30]:
            raise ValueError("Lily face and eye streams must begin at 12 and 30")
    return tables, np.concatenate(vertices), np.concatenate(pmx_ids), np.concatenate(triangles)


def _geometric_normals(pos, tri):
    p = pos[tri]
    area = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    normal = np.zeros_like(pos)
    for column in tri.T:
        np.add.at(normal, column, area)
    return rig.unit(normal)


def _sparse(base, tri, original, displacement):
    # Rotate the painted normals by the change in the area-weighted surface
    # normal. Leave collapsed eyelid edges and isolated vertices unchanged.
    ids = np.flatnonzero(np.any(displacement != 0, axis=1))
    target = _geometric_normals(base["p"].astype(float) + displacement, tri)[ids]
    rest = original[ids]
    axis = np.cross(rest, target)
    dot = (rest * target).sum(1, keepdims=True)
    good = ((dot > -.99999) & ((rest * rest).sum(1, keepdims=True) > .999)
            & ((target * target).sum(1, keepdims=True) > .999))
    normal = base["n"][ids].astype(float)
    spin = np.cross(axis, normal)
    change = spin + np.cross(axis, spin) / np.maximum(1 + dot, .00001)
    records = np.empty(len(ids), _DELTA)
    records["id"] = ids
    records["p"] = displacement[ids]
    records["n"] = np.where(good, change, 0)
    return records


def _verify(blob, skin_ids, tables, base, expected):
    """Decode every static control and compare each clip with its PMX target."""
    h = _HEADER.unpack_from(blob)
    magic, version, nk, nc, nm, nv, nd, nctrl, blink = h[:9]
    if ((magic, version, nk, nc, nm, nv, nctrl, blink) !=
            (b"NRMORPH2", 2, 14, 15, 2, len(base), 14, 0)
            or h[23:25] != (3, len(skin_ids)) or h[-1].rstrip(b"\0") != b"lily"):
        raise ValueError("Unexpected Lily morph header")
    offset = _HEADER.size

    def read(dtype, count):
        nonlocal offset
        values = np.frombuffer(blob, dtype, count, offset)
        offset += count * values.dtype.itemsize
        return values

    def table(fmt, count):
        nonlocal offset
        end = offset + fmt.size * count
        rows = list(fmt.iter_unpack(blob[offset:end]))
        offset = end
        return rows

    if (not np.array_equal(read("<i4", len(skin_ids)), skin_ids)
            or table(_MESH, nm) != tables or read("<f4", nk).any()):
        raise ValueError("Incorrect skin, mesh or neutral weight table")
    keys, clips, controls = table(_KEY, nk), table(_CLIP, nc), table(_CONTROL, nctrl)
    vertices, deltas = read(_BASE, nv), read(_DELTA, nd)
    if (offset != len(blob) or not np.array_equal(vertices, base)
            or not np.allclose((vertices["packed"][:, :3].astype(float) - 127) / 127,
                               vertices["n"], atol=1e-6)):
        raise ValueError("Invalid FLVER basis or file length")
    cursor = 0
    for name, first, count in keys:
        rows = deltas[first:first + count]
        idx = rows["id"]
        if (not name[0] or first != cursor or not count or len(rows) != count
                or idx.max() >= nv or np.any(idx[1:] <= idx[:-1])):
            raise ValueError("Invalid sparse range")
        norms = np.linalg.norm(vertices["n"][idx] + rows["n"], axis=1)
        if not ((norms > .97) & (norms < 1.03)).all():
            raise ValueError("Degenerate expression normals")
        cursor += count
    if cursor != nd or keys[blink][0].rstrip(b"\0") != b"E_Close":
        raise ValueError("Missing blink key or orphan sparse deltas")
    for (raw, first, count, _, _), (label, target) in zip(clips, expected.items()):
        result = np.zeros_like(target)
        for key, kind, _, amount, *_ in controls[first:first + count]:
            if kind != 1 or key >= nk:
                raise ValueError("Invalid expression control")
            _, start, n = keys[key]
            rows = deltas[start:start + n]
            result[rows["id"]] += amount * rows["p"]
        if raw.rstrip(b"\0").decode() != label or not np.array_equal(target, result):
            raise ValueError(f"Incorrect facial pose for {label}")


def write_morph(out_path, model, extra, decoded_dir, skin_ids):
    """Write and read back Lily's 15 facial poses for a single custom skin slot."""
    skin_ids = tuple(map(int, skin_ids))
    if (len(skin_ids) != 10 or not 1720001 <= skin_ids[0] <= 1720010
            or any(v != skin_ids[0] + 100 * i for i, v in enumerate(skin_ids))):
        raise ValueError("Expected ten CharaInitParam IDs for one custom skin")
    tables, base, ids, tri = _geometry(model, decoded_dir)
    poses = {name: data[ids] * rig.SCALE for name, data in lily_face.clips(extra).items()}
    blink = extra.vertex_delta({27: 1})[ids] * rig.SCALE
    if (extra.morphs[27].name != "まばたき" or not np.array_equal(poses["闭眼"], blink)
            or poses["基础"].any() or any(not np.isfinite(v).all() for v in poses.values())):
        raise ValueError("Unexpected Lily PMX facial morphs")
    # Key 0 is PMX morph 27. The runtime animates it independently of the
    # one-eyed gesture. Other clip combinations are baked before triangulation.
    order = ["闭眼"] + [label for label in poses if label not in ("基础", "闭眼")]
    keys, clips, controls, sparse = [], [], [], []
    original = _geometric_normals(base["p"].astype(float), tri)
    nd = 0
    for i, label in enumerate(order):
        data = _sparse(base, tri, original, poses[label])
        name = b"E_Close" if i == 0 else f"Lily_{label}".encode()
        keys.append(_KEY.pack(name, nd, len(data)))
        sparse.append(data.tobytes())
        nd += len(data)
    for label in poses:
        clips.append(_CLIP.pack(label.encode(), len(controls), int(label != "基础"), 0, 0))
        if label != "基础":
            controls.append(_CONTROL.pack(order.index(label), 1, 0, 1, 0, 0, 0, 0, 0, 0))
    # Neutral/attack/hit/skill/down/revive clip indices, transition seconds,
    # blink interval and phases, F4, body slot 3, then profile IDs and name.
    header = _HEADER.pack(b"NRMORPH2", 2, len(keys), len(clips), len(tables), len(base),
                          nd, len(controls), 0, 0, 0, 4, 7, 9, 13, 6,
                          .1, 3., 5., .06, .035, .1, 115, 3, len(skin_ids), 0, 0, b"lily")
    blob = b"".join([header, np.asarray(skin_ids, "<i4").tobytes(),
                     *(_MESH.pack(*row) for row in tables), bytes(len(keys) * 4),
                     *keys, *clips, *controls, base.tobytes(), *sparse])
    _verify(blob, skin_ids, tables, base, poses)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(blob)
    if dest.read_bytes() != blob:
        raise IOError(f"Expression asset readback failed for {dest}")
    return {"name": "lily", "keys": len(keys), "clips": len(clips), "meshes": len(tables),
            "vertices": len(base), "deltas": nd, "skinIds": list(skin_ids)}
