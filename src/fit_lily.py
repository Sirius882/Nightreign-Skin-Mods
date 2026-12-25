"""Lily 1.05 body retargeting in metres, in the game's bind axes.

Use the unmodified game skeleton as the animation input. The destination
keeps its names, hierarchy and axes, with the drawn character's proportions.
The same destination points drive the 56-joint mesh fit and full pose rig.
"""
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .rig import SCALE
    from .limb_weights import align
else:
    from rig import SCALE
    from limb_weights import align


def _markers(model):
    """Build symmetric rest targets from the supplied model's PMX markers."""
    if (len(model.bones) != 964 or
        [model.bones[i].name for i in (27, 31, 35, 40, 45, 50, 75, 80, 85)] !=
            ['左足D', '上半身', '頭', '左腕', '左ひじ', '左手首', '右腕', '右ひじ', '右手首']):
        raise ValueError('Expected the Lily 1.05 body marker layout')
    p = np.array([b.pos for b in model.bones], dtype=float) * SCALE
    pts = dict(Pelvis=(p[27] + p[23]) / 2, Spine=p[31], Spine1=p[32],
               Spine2=p[33], Neck=p[34], Head=p[35])
    for side, sign, arm, leg in [('L_', 1, 0, 27), ('R_', -1, 35, 23)]:
        # Narrow the parallel PMX leg axes slightly for the standing pose.
        # Keep heel height and forefoot pivot taken from Lily's own shoes.
        for j, (name, inset) in enumerate(zip(
                ('Thigh', 'Calf', 'Foot', 'Toe0'), (0., .007, .017, .017))):
            pts[side+name] = p[leg+j] - np.array([inset*sign, 0., 0.])
        pts[side+'Clavicle'] = p[36+arm]
        shoulder, elbow, wrist = p[np.array([40, 45, 50])+arm]
        # Lower the arms into the relaxed A-pose, preserving both segment
        # lengths. Tilt the forearm toward the front by about nine degrees.
        top = Rotation.from_euler('z', -19.15*sign, degrees=True).apply(elbow-shoulder)
        low = Rotation.from_euler('z', -20.5*sign, degrees=True).apply(wrist-elbow)
        low[2] -= .038
        low *= np.linalg.norm(wrist-elbow) / np.linalg.norm(low)
        hand = shoulder + top + low
        pts[side+'UpperArm'] = shoulder
        pts[side+'Forearm'] = shoulder + top
        pts[side+'Hand'] = hand
        # Each hand is a rigid unit in the bind pose. The individual joints
        # can still articulate, with no stretching or collapsing the fingers.
        turn = Rotation.from_euler('xyz', [-8, 17*sign, -19*sign], degrees=True)
        for finger, base in enumerate((51, 56, 60, 64, 68)):
            for j, suffix in enumerate(('', '1', '2')):
                name = f'{side}Finger{finger}{suffix}'
                pts[name] = hand + turn.apply(p[base+arm+j]-wrist)
    return pts


def fit_body(model, base, src):
    """Return a fresh world-space mesh palette and local-space target rig."""
    if len(base) != 56 or len(src) != 150:
        raise ValueError('Expected the 56-joint rig and 150-joint game source')
    pts = _markers(model)
    roots = {'Master', 'RootPos', 'RootRotY', 'RootRotXZ'}
    if set(pts) | roots != {row['Name'] for row in base}:
        raise ValueError('Incorrect body palette')
    target = deepcopy(src)
    world = {}
    for i, node in enumerate(target):
        name, parent = node['name'], node['parent']
        if not -1 <= parent < i or name in world:
            raise ValueError('Invalid input hierarchy at ' + name)
        basis = np.eye(4) if parent == -1 else world[target[parent]['name']]
        if name in pts:
            node['translation'] = (basis[:3, :3].T @ (pts[name]-basis[:3, 3])).tolist()
        node['scale'] = [1., 1., 1.]
        local = np.eye(4)
        local[:3, :3] = Rotation.from_quat(node['rotation']).as_matrix()
        local[:3, 3] = node['translation']
        world[name] = basis @ local
    fitted = deepcopy(base)
    for row in fitted:
        name = row['Name']
        pos = world[name][:3, 3]
        expected = pts[name] if name in pts else row['p']
        if not np.allclose(pos, expected, rtol=0., atol=1e-5):
            raise ValueError('Mesh and target skeleton disagree at ' + name)
        row['p'] = pos.tolist()
    return fitted, align(target)
