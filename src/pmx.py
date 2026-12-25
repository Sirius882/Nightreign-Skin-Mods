"""Read PMX 2.x bind-pose geometry. Keep original axes, winding and UV origin.

Only skinning influences are needed for retargeting, so SDEF/QDEF expose
their ordinary two/four weights. Morphs, display groups and physics are not
part of this import. Material ranges count triangles, not individual indices.
"""

from dataclasses import dataclass
from pathlib import Path
from struct import Struct

import numpy as np


@dataclass
class Material:
    name: str
    name_en: str
    texture: Path | None
    diffuse: tuple[float, ...]
    flags: int
    start: int
    count: int
    sphere: Path | None
    sphere_mode: int
    comment: str


@dataclass
class Bone:
    name: str
    name_en: str
    parent: int
    pos: np.ndarray
    flags: int
    inherit: int = -1
    influence: float = 0.0


@dataclass
class Model:
    name: str
    name_en: str
    comment: str
    comment_en: str
    pos: np.ndarray
    norm: np.ndarray
    uv: np.ndarray
    extra_uv: np.ndarray
    tri: np.ndarray
    bone_ids: np.ndarray
    weights: np.ndarray
    materials: list[Material]
    bones: list[Bone]


class _Reader:
    def __init__(self, path):
        self.data = memoryview(path.read_bytes())
        self.offset = 0
        magic, version, length = self.read("4sfB")
        if magic != b"PMX " or round(version, 2) not in (2.0, 2.1) or length < 8:
            raise ValueError("Expected PMX 2.0 or 2.1")
        charset, self.extra, self.vsize, tex, _, bone, _, _ = self.take(length)[:8]
        self.encoding = ("utf-16-le", "utf-8")[charset]
        signed_index = {1: "b", 2: "h", 4: "i"}
        self.b = signed_index[bone]
        self.t = signed_index[tex]
        if self.vsize not in signed_index or self.extra > 4:
            raise ValueError("Invalid PMX vertex format")

    def read(self, fmt):
        item = Struct("<" + fmt)
        result = item.unpack_from(self.data, self.offset)
        self.offset += item.size
        return result

    def take(self, length):
        end = self.offset + length
        if length < 0 or end > len(self.data):
            raise ValueError(f"Invalid PMX block length at byte {self.offset}")
        block = self.data[self.offset:end]
        self.offset = end
        return block

    def count(self):
        size, = self.read("i")
        if size < 0 or size > len(self.data) - self.offset:
            raise ValueError(f"Invalid PMX count {size} at byte {self.offset - 4}")
        return size

    def string(self):
        return bytes(self.take(self.count())).decode(self.encoding, errors="replace")

    def vertices(self):
        n = self.count()
        size = 8 + self.extra * 4
        if n * (4 * size + 6) > len(self.data) - self.offset:
            raise ValueError("Truncated PMX vertex data")
        packed = np.empty((n, size), dtype=np.float32)
        ids = np.full((n, 4), -1, dtype=np.int32)
        weights = np.zeros((n, 4), dtype=np.float32)
        vertex = Struct(f"<{size}fB")
        # BDEF1, BDEF2, BDEF4, SDEF (skip C, R0, R1), QDEF. Skip edge scale.
        formats = [self.b, "2"+self.b+"f", "4"+self.b+"4f",
                   "2"+self.b+"f36x", "4"+self.b+"4f"]
        skin = [Struct("<"+fmt+"4x") for fmt in formats]
        for i in range(n):
            values = vertex.unpack_from(self.data, self.offset)
            self.offset += vertex.size
            packed[i] = values[:-1]
            kind = values[-1]
            if kind >= len(skin):
                raise ValueError(f"Invalid PMX skinning type {kind} on vertex {i}")
            record = skin[kind].unpack_from(self.data, self.offset)
            self.offset += skin[kind].size
            if kind == 0:
                ids[i, 0], weights[i, 0] = record[0], 1.0
            elif kind in (1, 3):
                ids[i, :2] = record[:2]
                weights[i, :2] = (record[2], 1.0 - record[2])
            else:
                ids[i], weights[i] = record[:4], record[4:]
        return packed, ids, weights

    def material(self, textures, start):
        def texture(index):
            if index == -1:
                return None
            if not 0 <= index < len(textures):
                raise ValueError(f"Invalid texture index {index}")
            return textures[index]

        name, en = self.string(), self.string()
        diffuse = self.read("4f")
        # Specular RGB, exponent, ambient RGB, flags, edge RGBA and thickness.
        flags, tex, sphere, mode, shared = self.read("28xB20x2"+self.t+"BB")
        self.read("B" if shared else self.t)
        comment = self.string()
        n = self.count()
        if n % 3:
            raise ValueError(f"Non-triangular PMX material {name}")
        return Material(name, en, texture(tex), diffuse, flags, start,
                        n // 3, texture(sphere), mode, comment)

    def bone(self):
        name, en = self.string(), self.string()
        pos = np.array(self.read("3f"), dtype=np.float32)
        parent, flags = self.read(self.b+"4xH")
        bone = Bone(name, en, parent, pos, flags)
        self.read(self.b if flags & 1 else "3f")
        if flags & 0x0300:
            bone.inherit, bone.influence = self.read(self.b+"f")
        if flags & 0x0400:
            self.take(12)
        if flags & 0x0800:
            self.take(24)
        if flags & 0x2000:
            self.take(4)
        if flags & 0x0020:
            self.read(self.b+"if")
            for _ in range(self.count()):
                _, limits = self.read(self.b+"B")
                if limits:
                    self.take(24)
        return bone


def read_pmx(path: str | Path) -> Model:
    path = Path(path).resolve()
    r = _Reader(path)
    metadata = [r.string() for _ in range(4)]
    vertices, ids, weights = r.vertices()
    indices = r.take(r.count() * r.vsize)
    tri = np.frombuffer(indices, dtype=f"<u{r.vsize}").astype(np.int32).reshape(-1, 3)
    if tri.size and (tri.min() < 0 or tri.max() >= len(vertices)):
        raise ValueError("PMX triangle outside vertex range")
    textures = [path.parent / r.string().replace("\\", "/") for _ in range(r.count())]
    materials = []
    start = 0
    for _ in range(r.count()):
        mat = r.material(textures, start)
        materials.append(mat)
        start += mat.count
    if start != len(tri):
        raise ValueError("PMX material ranges do not cover the triangle buffer")
    bones = [r.bone() for _ in range(r.count())]
    if np.any(((ids < 0) | (ids >= len(bones))) & (weights != 0)):
        raise ValueError("Active PMX bone index outside skeleton")
    n = len(vertices)
    return Model(*metadata, vertices[:, :3].copy(), vertices[:, 3:6].copy(),
                 vertices[:, 6:8].copy(), vertices[:, 8:].reshape(n, r.extra, 4).copy(),
                 tri, ids, weights, materials, bones)
