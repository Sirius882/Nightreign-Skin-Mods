"""Continuous NROC v2 cloth solver for Peach Ice's pleated asymmetric skirt."""
import base64
import struct
from io import BytesIO
import numpy as np
from scipy.spatial.transform import Rotation

from secondary import world_matrices

# Rows match secondary.py PeachPhysics.make_dress_bones()
ROWS = (1, 3, 5, 7, 9)
COLS = 28


def surface(dress_grid: np.ndarray):
    """Build 11-row x 28-col closed cylindrical cloth surface directly from Chisa's dress grid."""
    pos = dress_grid.reshape(-1, 3).astype('<f4')
    n_rows = dress_grid.shape[0]
    tris = []
    for r in range(n_rows - 1):
        for c in range(COLS):
            a = r * COLS + c
            b = r * COLS + (c + 1) % COLS
            d = a + COLS
            e = b + COLS
            tris.extend([(a, b, d), (d, b, e)] if (r + c) % 2 else [(a, b, e), (a, e, d)])
    faces = np.array(tris, dtype='<u2')
    tri = pos[faces].astype(float)
    centers = tri.mean(axis=1)
    x, y, _ = (tri - centers[:, None, :]).transpose(1, 0, 2)
    normal = np.cross(x, y)
    # Ensure outward radial orientation on average.
    radial_dot = np.sum(normal[:, [0, 2]] * centers[:, [0, 2]], axis=1)
    if (radial_dot < 0).any():
        flip = radial_dot < 0
        faces[flip] = faces[flip][:, [0, 2, 1]]
        tri = pos[faces].astype(float)
        centers = tri.mean(axis=1)
        x, y, _ = (tri - centers[:, None, :]).transpose(1, 0, 2)
        normal = np.cross(x, y)
    frames = np.stack([x, y, normal], axis=1)
    return pos, faces, centers, frames


def attach(profile, dress_grid: np.ndarray):
    phy = profile['secondaryMotion']
    target = profile['target']
    world = world_matrices(target)
    ids = {b['name']: i for i, b in enumerate(target)}
    pos, tri, centers, basis = surface(dress_grid)

    skirt_bones = [(f'Peach_Skirt_{r:02d}_{c:02d}', COLS * r + c) for r in ROWS for c in range(COLS)]
    cols = {c['name']: c for c in phy['colliders']}
    names = [
        'LUpperArm', 'LForearm', 'LPalm', 'RUpperArm', 'RForearm', 'RPalm',
        *[f'Section{i}' for i in range(6)],
        *[side + key for side in ('L', 'R') for key in ('Leg0', 'Leg1', 'Leg2', 'Calf')],
    ]
    colliders = [cols[k] for k in names]
    rest = sorted({c['bone'] for c in colliders}, key=ids.get)

    out = BytesIO()
    def record(fmt, *args):
        out.write(struct.pack('<' + fmt, *args))

    record('4s8I', b'NROC', 2, len(target), ids['Pelvis'], len(pos), len(tri), COLS, len(skirt_bones), len(rest))
    out.write(pos.tobytes())
    t = np.repeat(np.linspace(0.0, 1.0, dress_grid.shape[0]), COLS)
    radius = 0.017
    out.write((0.004 + 0.005 * t).astype('<f4').tobytes())
    mask = np.full(len(pos), (1 << len(names)) - 1, dtype='<u4')
    for k, key in enumerate(names):
        if key[1:].startswith(('Leg', 'Calf')):
            mask[(1 if key[0] == 'L' else -1) * pos[:, 0] < -0.038] &= np.uint32(0xffffffff ^ (1 << k))
    mask[:COLS] = 0
    out.write(mask.tobytes())
    out.write(tri.tobytes())
    out.write(np.arange(COLS, dtype='<u2').tobytes())

    assert all(target[ids[name]]['parent'] == ids['Spine'] for name, _ in skirt_bones)
    for walking in (False, True):
        influence = []
        for point, height in zip(pos, t):
            weight = 0.36 * (height ** 1.35) if walking else 0.0
            side = float(np.clip(0.5 + point[0] / 0.14, 0.0, 1.0))
            influence.append([
                (bone, w) for bone, w in [
                    ('Spine', 1.0 - weight),
                    ('L_Thigh', weight * side),
                    ('R_Thigh', weight * (1.0 - side)),
                ] if w > 1e-8
            ])
        out.write(bytes(map(len, influence)))
        for point, links in zip(pos, influence):
            for bone, w in links:
                b = world[bone]
                local = (point - b[:3, 3]) @ b[:3, :3]
                record('H4f', ids[bone], w, *local)

    for bone, vert in skirt_bones:
        incident = np.flatnonzero((tri == vert).any(axis=1))
        assert 1 <= len(incident) <= 8 and np.allclose(world[bone][:3, :3], np.eye(3))
        record('HH', ids[bone], len(incident))
        areas = np.linalg.norm(basis[incident, 2], axis=1)
        for index, weight in zip(incident, areas / areas.sum()):
            inv = np.linalg.inv(basis[index])
            loc = (world[bone][:3, 3] - centers[index]) @ inv
            assert np.linalg.norm(loc @ basis[index] + centers[index] - pos[vert]) < 1e-5
            record('H13f', index, weight, *inv.flatten(), *loc)

    for bone in rest:
        record('H16f', ids[bone], *world[bone].T.flatten())

    limits = []
    for k, c in enumerate(colliders):
        b = world[c['bone']]
        delta = pos - b[:3, 3] - b[:3, :3] @ c['position']
        axis = b[:3, :3] @ Rotation.from_quat(c['rotation']).apply([0, 1, 0])
        height = max(0.0, 0.5 * c['height'] - c['radius'])
        dist = np.linalg.norm(delta - np.clip(delta @ axis, -height, height)[:, None] * axis, axis=1)
        for i in np.flatnonzero((mask & (1 << k) != 0) & (dist < c['radius'] + radius)):
            limits.append((int(i), int(k), float(dist[i])))
    record('I', len(limits))
    for row in limits:
        record('HHf', *row)

    # Tuned from Chisa-7807's chs-skirt baseline for Peach's asymmetric pleated wrap skirt:
    # thicker cloth margin (radius=0.017, shellMargin=0.012) + full legFollow + relaxed
    # tetherSlack/shape keep thighs cleanly inside on forward walk & sprint while breezy
    # ambientWind/airDrag let the hem billow naturally when running.
    params = dict(
        allGroups=3,
        bendCompliance=0.0014,
        compressCompliance=0.00020,
        damping=0.26,
        followDamping=0.28,
        friction=0.28,
        gravity=9.8,
        groupMargin=[0.0] * 5,
        groupMask=31,
        inertiaCarry=0.24,
        keepSide=True,
        legFollow=1.0,
        legAttack=0.04,
        legRelease=0.9,
        legSides=0.0,
        maxDt=0.05,
        radius=radius,
        rangeRoot=0.042,
        rangeTip=0.45,
        restSide=10,
        shapeRoot=0.62,
        shapeTip=0.022,
        shell=1.0,
        shellMargin=0.012,
        stretchCompliance=0.00000012,
        substeps=3,
        teleport=1.5,
        tetherSlack=0.26,
        torsoAll=True,
        torsoDepth=0.30,
        torsoSpine=False,
        edgeCollision=True,
        shapePower=2.1,
        carryRelative=True,
        inwardRoot=0.012,
        inwardTip=0.045,
        inwardFacing=0.30,
        followVertical=0.92,
        airDrag=1.8,
        relSpeedMax=1.6,
        airFront=0.35,
        ambientWind=1.8,
        windFlutter=2.8,
    )
    phy['cloth'] = [dict(
        name='peach-skirt',
        colliders=names,
        asset=base64.b64encode(out.getvalue()).decode('ascii'),
        params=params,
    )]
    return dict(
        name='peach-skirt',
        vertices=len(pos),
        triangles=len(tri),
        pinned=COLS,
        bones=len(skirt_bones),
        colliders=names,
        restLimits=len(limits),
    )
