"""Minimal binary glTF (.glb) reader supporting byteStride, per-node skins, and morph targets."""
from dataclasses import dataclass
from pathlib import Path
import json
import struct
import numpy as np
from scipy.spatial.transform import Rotation


_DT = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


@dataclass
class GlbMesh:
    name: str
    pos: np.ndarray          # (V, 3) float32
    norm: np.ndarray         # (V, 3) float32
    uv: np.ndarray           # (V, 2) float32
    joints: np.ndarray       # (V, 4) int32
    weights: np.ndarray      # (V, 4) float32
    tri: np.ndarray          # (F, 3) int32
    skin_names: list[str]
    target_names: list[str]
    targets_pos: list[np.ndarray]
    node_world: dict[str, np.ndarray]


def _read_glb(path: Path):
    with Path(path).open('rb') as f:
        magic, ver, _ = struct.unpack('<III', f.read(12))
        if magic != 0x46546C67 or ver != 2:
            raise ValueError(f'Not a glTF 2.0 binary: {path}')
        clen, ctype = struct.unpack('<II', f.read(8))
        if ctype != 0x4E4F534A:
            raise ValueError(f'Missing JSON chunk in {path}')
        j = json.loads(f.read(clen).decode('utf-8'))
        blen, btype = struct.unpack('<II', f.read(8))
        if btype != 0x004E4942:
            raise ValueError(f'Missing BIN chunk in {path}')
        b = f.read(blen)
    return j, b


def _accessor(j: dict, b: bytes, idx: int) -> np.ndarray:
    acc = j['accessors'][idx]
    bv = j['bufferViews'][acc['bufferView']]
    offset = bv.get('byteOffset', 0) + acc.get('byteOffset', 0)
    dt = _DT[acc['componentType']]
    nc = _NC[acc['type']]
    count = acc['count']
    stride = bv.get('byteStride', 0)
    item = np.dtype(dt).itemsize * nc
    if stride and stride != item:
        raw = np.frombuffer(b, dtype=np.uint8, count=stride * count, offset=offset).reshape(count, stride)
        arr = np.frombuffer(raw[:, :item].tobytes(), dtype=dt)
    else:
        arr = np.frombuffer(b, dtype=dt, count=count * nc, offset=offset)
    return arr.reshape(count, nc).copy() if nc > 1 else arr.copy()


def _world_matrices(j: dict) -> dict[str, np.ndarray]:
    nodes = j['nodes']
    parents = {}
    for i, nd in enumerate(nodes):
        for c in nd.get('children', []):
            parents[c] = i
    cache: dict[int, np.ndarray] = {}

    def get(i: int) -> np.ndarray:
        if i in cache:
            return cache[i]
        nd = nodes[i]
        if 'matrix' in nd:
            m = np.array(nd['matrix'], dtype=np.float64).reshape(4, 4).T
        else:
            m = np.eye(4, dtype=np.float64)
            q = nd.get('rotation', [0.0, 0.0, 0.0, 1.0])
            s = nd.get('scale', [1.0, 1.0, 1.0])
            m[:3, :3] = Rotation.from_quat(q).as_matrix() * np.asarray(s, dtype=np.float64)[None, :]
            m[:3, 3] = nd.get('translation', [0.0, 0.0, 0.0])
        if i in parents:
            m = get(parents[i]) @ m
        cache[i] = m
        return m

    out = {}
    for i, nd in enumerate(nodes):
        nm = nd.get('name')
        if nm:
            out[nm] = get(i)
    return out


def load_skeleton(path: Path) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Return ordered node records (name, parent, world matrix) from a skeleton GLB."""
    j, _ = _read_glb(path)
    nodes = j['nodes']
    parents = {}
    for i, nd in enumerate(nodes):
        for c in nd.get('children', []):
            parents[c] = i
    worlds = _world_matrices(j)
    skin_nodes = j['skins'][0]['joints']
    id_map = {ni: idx for idx, ni in enumerate(skin_nodes)}
    recs = []
    for ni in skin_nodes:
        nm = nodes[ni]['name']
        pni = parents.get(ni, -1)
        recs.append(dict(name=nm, parent=id_map.get(pni, -1), world=worlds[nm]))
    return recs, worlds


_CACHE: dict[Path, tuple[dict, bytes, dict[str, np.ndarray]]] = {}


def load_node_parents(path: Path) -> dict[str, str | None]:
    """Return mapping of node name -> parent node name from a GLB scene graph."""
    path = Path(path).resolve()
    if path not in _CACHE:
        j, b = _read_glb(path)
        _CACHE[path] = (j, b, _world_matrices(j))
    j, _, _ = _CACHE[path]
    nodes = j['nodes']
    parent_idx = {}
    for i, nd in enumerate(nodes):
        for c in nd.get('children', []):
            parent_idx[c] = i
    out: dict[str, str | None] = {}
    for i, nd in enumerate(nodes):
        nm = nd.get('name')
        if nm:
            pi = parent_idx.get(i)
            out[nm] = nodes[pi].get('name') if pi is not None else None
    return out


def load_mesh(path: Path, mesh_name: str) -> GlbMesh:
    """Load one named LOD0 mesh using its owning node's exact skin."""
    path = Path(path).resolve()
    if path not in _CACHE:
        j, b = _read_glb(path)
        _CACHE[path] = (j, b, _world_matrices(j))
    j, b, worlds = _CACHE[path]

    found = None
    for nd in j['nodes']:
        mi = nd.get('mesh')
        if mi is None:
            continue
        if j['meshes'][mi]['name'] == mesh_name:
            found = (nd, j['meshes'][mi])
            break
    if found is None:
        raise ValueError(f'Mesh {mesh_name!r} not found in {path}')
    nd, m = found
    if len(m['primitives']) != 1:
        raise ValueError(f'Expected 1 primitive in {mesh_name}, got {len(m["primitives"])}')
    pr = m['primitives'][0]
    attrs = pr['attributes']
    pos = _accessor(j, b, attrs['POSITION']).astype(np.float32)
    norm = _accessor(j, b, attrs['NORMAL']).astype(np.float32)
    uv = _accessor(j, b, attrs['TEXCOORD_0']).astype(np.float32)
    joints = _accessor(j, b, attrs['JOINTS_0']).astype(np.int32)
    weights = _accessor(j, b, attrs['WEIGHTS_0']).astype(np.float32)
    tri = _accessor(j, b, pr['indices']).astype(np.int32).reshape(-1, 3)

    sk = j['skins'][nd['skin']]
    skin_names = [j['nodes'][ni]['name'] for ni in sk['joints']]

    targets = pr.get('targets', [])
    tnames = m.get('extras', {}).get('targetNames', [])
    tpos = [_accessor(j, b, t['POSITION']).astype(np.float32) for t in targets]

    # Normalize weights cleanly.
    wsum = weights.sum(axis=1, keepdims=True)
    bad = wsum[:, 0] < 1e-6
    if bad.any():
        weights[bad, 0] = 1.0
        wsum = weights.sum(axis=1, keepdims=True)
    weights /= wsum

    return GlbMesh(
        name=mesh_name, pos=pos, norm=norm, uv=uv,
        joints=joints, weights=weights, tri=tri,
        skin_names=skin_names, target_names=tnames, targets_pos=tpos,
        node_world=worlds,
    )
