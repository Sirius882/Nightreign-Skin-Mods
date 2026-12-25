"""Read the expression and physics sections of Lily's PMX 2.0 file.

All indices are zero-based, positions use the original PMX axes/units and
angles are in radians. Body and joint transforms are in model space.
Run this module with the path to a PMX file to list its morphs and physics.
"""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __package__:
    from .pmx import _Reader, Bone
else:
    from pmx import _Reader, Bone


@dataclass
class Morph:
    """Each row targets indices[i]. Values for group, vertex, bone and UV
    morphs are respectively weight, XYZ, XYZ + quaternion XYZW and XYZW.
    For material morphs .operations stores 0 multiply / 1 add, and .values
    contains diffuse RGBA, specular RGB, shininess, ambient RGB, edge RGBA,
    edge size, then texture/sphere/toon RGBA factors, in this order.
    """
    name: str
    name_en: str
    panel: int
    kind: int
    indices: np.ndarray
    values: np.ndarray
    operations: np.ndarray | None = None


@dataclass
class Body:
    """Shapes 0/1/2 are sphere, box and capsule. Modes 0/1/2 are kinematic,
    dynamic and dynamic with bone alignment. Mask bits mark excluded groups.
    """
    name: str
    name_en: str
    bone: int
    group: int
    mask: int
    shape: int
    size: np.ndarray
    pos: np.ndarray
    rot: np.ndarray
    mass: float
    linear_damping: float
    angular_damping: float
    restitution: float
    friction: float
    mode: int


@dataclass
class Joint:
    name: str
    name_en: str
    kind: int
    a: int
    b: int
    pos: np.ndarray
    rot: np.ndarray
    pos_min: np.ndarray
    pos_max: np.ndarray
    rot_min: np.ndarray
    rot_max: np.ndarray
    pos_spring: np.ndarray
    rot_spring: np.ndarray


@dataclass
class Extra:
    bones: list[Bone]
    morphs: list[Morph]
    bodies: list[Body]
    joints: list[Joint]
    vertex_count: int
    displayed: set[int]

    def vertex_delta(self, weights: dict[int | str, float]) -> np.ndarray:
        """Resolve weighted vertex/group morphs, rejecting other effect types."""
        delta = np.zeros((self.vertex_count, 3), dtype=np.float32)

        def apply(i, amount, path):
            if i in path:
                raise ValueError(f"Cyclic PMX morph reference at {i}")
            morph = self.morphs[i]
            if morph.kind == 0:
                for child, factor in zip(morph.indices, morph.values[:, 0]):
                    apply(int(child), amount * factor, path | {i})
            elif morph.kind == 1:
                np.add.at(delta, morph.indices, amount * morph.values)
            else:
                raise ValueError(f"Morph {morph.name!r} requires type {morph.kind}")

        for key, amount in weights.items():
            if isinstance(key, str):
                matches = [i for i, m in enumerate(self.morphs) if m.name == key]
                if len(matches) != 1:
                    raise KeyError(f"Expected one morph named {key!r}, found {len(matches)}")
                key = matches[0]
            if not 0 <= key < len(self.morphs) or not np.isfinite(amount):
                raise ValueError("Invalid PMX morph index or weight")
            apply(key, amount, set())
        return delta


def _morph(reader, n_vertices, n_bones, n_materials, n_morphs):
    name, en = reader.string(), reader.string()
    panel, kind = reader.read("BB")
    count = reader.count()
    # PMX global data bytes 4–7 are the four signed index widths.
    mat, bone, morph, _ = reader.data[13:17]
    if kind == 0:
        dtype, width, limit = f"<i{morph}", 1, n_morphs
    elif kind == 1 or 3 <= kind <= 7:
        dtype, width, limit = f"<u{reader.vsize}", 3 if kind == 1 else 4, n_vertices
    elif kind == 2:
        dtype, width, limit = f"<i{bone}", 7, n_bones
    elif kind == 8:
        dtype, width, limit = f"<i{mat}", 28, n_materials
    else:
        raise ValueError(f"Unsupported PMX morph type {kind}")
    fields = [("index", dtype)]
    if kind == 8:
        fields.append(("operation", "u1"))
    layout = np.dtype(fields + [("values", "<f4", (width,))])
    raw = np.frombuffer(reader.take(count * layout.itemsize), dtype=layout)
    indices = raw["index"].astype(np.int32)
    if np.any(indices < (-1 if kind == 8 else 0)) or np.any(indices >= limit):
        raise ValueError(f"Invalid PMX morph target in {name}")
    if not np.isfinite(raw["values"]).all():
        raise ValueError(f"Invalid PMX morph coefficients in {name}")
    ops = raw["operation"].copy() if kind == 8 else None
    return Morph(name, en, panel, kind, indices, raw["values"].copy(), ops)


def _body(reader, n_bones):
    name, en = reader.string(), reader.string()
    bone, group, mask, shape = reader.read(reader.b + "BHB")
    vectors = np.asarray(reader.read("9f"), dtype=np.float32).reshape(3, 3)
    params = reader.read("5fB")
    if not -1 <= bone < n_bones or group > 15 or shape > 2 or params[-1] > 2:
        raise ValueError(f"Invalid PMX body {name}")
    return Body(name, en, bone, group, mask, shape, *vectors, *params)


def _joint(reader, n_bodies, rigid_index):
    name, en = reader.string(), reader.string()
    kind, a, b = reader.read("B2" + rigid_index)
    if kind or min(a, b) < -1 or max(a, b) >= n_bodies:
        raise ValueError(f"Invalid PMX spring joint {name}")
    vectors = np.asarray(reader.read("24f"), dtype=np.float32).reshape(8, 3)
    return Joint(name, en, kind, a, b, *vectors)


def read_extra(path: str | Path) -> Extra:
    reader = _Reader(Path(path))
    if bytes(reader.data[4:8]) != b"\0\0\0@":
        raise ValueError("This reader requires PMX 2.0")
    signed = {1: "b", 2: "h", 4: "i"}
    morph_index, rigid_index = (signed[k] for k in reader.data[15:17])
    for _ in range(4):
        reader.string()
    n_vertices = len(reader.vertices()[0])
    reader.take(reader.count() * reader.vsize)
    textures = [reader.string() for _ in range(reader.count())]
    n_materials = reader.count()
    for _ in range(n_materials):
        reader.material(textures, 0)
    bones = [reader.bone() for _ in range(reader.count())]
    n_morphs = reader.count()
    morphs = [_morph(reader, n_vertices, len(bones), n_materials, n_morphs)
              for _ in range(n_morphs)]
    displayed = set()
    for _ in range(reader.count()):
        reader.string()
        reader.string()
        reader.take(1)  # special frame flag
        for _ in range(reader.count()):
            kind, = reader.read("B")
            if kind == 0:
                reader.read(reader.b)
            elif kind == 1:
                displayed.add(reader.read(morph_index)[0])
            else:
                raise ValueError(f"Invalid PMX display item type {kind}")
    bodies = [_body(reader, len(bones)) for _ in range(reader.count())]
    joints = [_joint(reader, len(bodies), rigid_index) for _ in range(reader.count())]
    if reader.offset != len(reader.data):
        raise ValueError(f"Unexpected PMX trailing data at byte {reader.offset}")
    return Extra(bones, morphs, bodies, joints, n_vertices, displayed)


if __name__ == "__main__":
    import sys
    result = read_extra(sys.argv[1])
    print(f"Morphs {len(result.morphs)}   Displayed {len(result.displayed)}")
    for i, morph in enumerate(result.morphs):
        print(i, "*" if i in result.displayed else "-", morph.name, morph.name_en,
              f"panel={morph.panel} type={morph.kind} count={len(morph.indices)}")
    print(f"Bodies {len(result.bodies)}   Joints {len(result.joints)}")
    print("Body mode counts", Counter(body.mode for body in result.bodies))
    for i, body in enumerate(result.bodies):
        print(i, body.name, f"bone={body.bone} mode={body.mode} group={body.group}")
    for i, joint in enumerate(result.joints):
        print(i, joint.name, f"bodies=({joint.a},{joint.b})")
