"""Bind Astarion's BG3 ELF_M_Base meshes to the 150-bone Nightreign rest skeleton."""
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation

import limb_weights
from .config import SCALE, GLB_DIR
from .glb import load_skeleton


def unit(v):
    return v / np.maximum(1e-9, np.linalg.norm(v, axis=-1, keepdims=True))


def fit_segment(p, q, a, b):
    """Map segment p->q to a->b while preserving cross-section scale."""
    source, dest = np.subtract(q, p), np.subtract(b, a)
    sl, dl = np.linalg.norm(source), np.linalg.norm(dest)
    if min(sl, dl) < 1e-8:
        raise ValueError('Zero length bind segment')
    source, dest = source / sl, dest / dl
    axis = np.cross(source, dest)
    sine, cosine = np.linalg.norm(axis), float(source @ dest)
    if sine > 1e-9:
        mat = Rotation.from_rotvec(axis * np.arctan2(sine, cosine) / sine).as_matrix()
    elif cosine < 0:
        axis = np.cross(source, np.eye(3)[np.argmin(np.abs(source))])
        mat = Rotation.from_rotvec(unit(axis) * np.pi).as_matrix()
    else:
        mat = np.eye(3)
    mat += (dl / sl - 1.0) * np.outer(dest, source)
    return mat, a - mat @ p


def compute_floor_shift(boots_pos_y: np.ndarray) -> float:
    return float(boots_pos_y.min()) * SCALE


def bg3_world_positions(floor_shift: float) -> tuple[list[dict], dict[str, np.ndarray]]:
    recs, worlds = load_skeleton(GLB_DIR / 'ELF_M_Base.glb')
    scaled = {}
    for nm, m in worlds.items():
        p = m[:3, 3].copy() * SCALE
        p[1] -= floor_shift
        scaled[nm] = p
    return recs, scaled


def build_markers(floor_shift: float, nr_src: list[dict]):
    """Compute Nightreign 56-bone target positions & exact rigid arm/hand transforms."""
    recs, p = bg3_world_positions(floor_shift)

    # Lower Astarion's 32.4° A-pose arms gently down to ~45° to match Nightreign's rest pose closely,
    # keeping exact segment lengths and preserving his natural torso/leg/head proportions.
    pts = {
        'Pelvis': (p['Hip_L'] + p['Hip_R']) * 0.5,
        'Spine':  p['Spine1_M'],
        'Spine1': p['Spine2_M'],
        'Spine2': p['Chest_M'],
        'Neck':   p['Neck_M'],
        'Head':   p['Head_M'],
    }
    arm_xform = {}

    for side, sign in (('L', 1.0), ('R', -1.0)):
        pts[f'{side}_Thigh'] = p[f'Hip_{side}']
        pts[f'{side}_Calf'] = p[f'Knee_{side}']
        pts[f'{side}_Foot'] = p[f'Ankle_{side}']
        toe = p[f'Toes_{side}'].copy()
        toe[1] = max(0.0, toe[1])
        pts[f'{side}_Toe0'] = toe

        pts[f'{side}_Clavicle'] = p[f'Scapula_{side}']
        sh = p[f'Shoulder_{side}']
        el = p[f'Elbow_{side}']
        wr = p[f'Wrist_{side}']

        # Relax upper arm downward ~12.5° around Z and slight alignment toward Nightreign's arm plane.
        upper_vec = el - sh
        fore_vec = wr - el
        rot_u = Rotation.from_euler('z', -12.5 * sign, degrees=True)
        rot_f = Rotation.from_euler('z', -14.0 * sign, degrees=True)
        new_upper = rot_u.apply(upper_vec)
        new_fore = rot_f.apply(fore_vec)
        # Straighten elbow's slight forward bend toward NR's rest plane without changing length.
        new_fore[2] *= 0.45
        new_fore *= np.linalg.norm(fore_vec) / np.linalg.norm(new_fore)

        nr_sh = sh
        nr_el = sh + new_upper
        nr_wr = nr_el + new_fore
        pts[f'{side}_UpperArm'] = nr_sh
        pts[f'{side}_Forearm'] = nr_el
        pts[f'{side}_Hand'] = nr_wr

        arm_xform[f'{side}_Upper'] = fit_segment(sh, el, nr_sh, nr_el)
        arm_xform[f'{side}_Fore'] = fit_segment(el, wr, nr_el, nr_wr)

        # Match Nightreign's relaxed downward palm/finger plane rigidly.
        # BG3 L_Palm already angles forward (-Z), so rotate around Y by -16*sign
        # to swing it onto Nightreign c0000's lateral-downward plane (2.3 deg error).
        r_hand = (Rotation.from_euler('z', -14.0 * sign, degrees=True)
                  * Rotation.from_euler('y', -16.0 * sign, degrees=True)).as_matrix()
        t_hand = nr_wr - r_hand @ wr
        arm_xform[f'{side}_Hand'] = (r_hand, t_hand)

        fmap = (
            (0, ('ThumbFinger1', 'ThumbFinger2', 'ThumbFinger3')),
            (1, ('IndexFinger1', 'IndexFinger2', 'IndexFinger3')),
            (2, ('MiddleFinger1', 'MiddleFinger2', 'MiddleFinger3')),
            (3, ('RingFinger1', 'RingFinger2', 'RingFinger3')),
            (4, ('PinkyFinger1', 'PinkyFinger2', 'PinkyFinger3')),
        )
        for fi, bnames in fmap:
            for ji, suffix in enumerate(('', '1', '2')):
                pts[f'{side}_Finger{fi}{suffix}'] = r_hand @ p[f'{bnames[ji]}_{side}'] + t_hand

    return recs, p, pts, arm_xform


def fit_body(base_ref: list[dict], src: list[dict], floor_shift: float):
    """Return fitted 56-bone reference list, aligned 150-bone target rig, and transform helpers."""
    if len(base_ref) != 56 or len(src) != 150:
        raise ValueError('Expected 56-joint base rig and 150-joint game source')
    _, _, pts, arm_xform = build_markers(floor_shift, src)
    roots = {'Master', 'RootPos', 'RootRotY', 'RootRotXZ'}
    if set(pts) | roots != {row['Name'] for row in base_ref}:
        raise ValueError('Incorrect base bone palette')

    target = deepcopy(src)
    world = {}
    for i, node in enumerate(target):
        name, parent = node['name'], node['parent']
        if not -1 <= parent < i or name in world:
            raise ValueError('Invalid hierarchy at ' + name)
        basis = np.eye(4) if parent == -1 else world[target[parent]['name']]
        if name in pts:
            node['translation'] = (basis[:3, :3].T @ (pts[name] - basis[:3, 3])).tolist()
        node['scale'] = [1.0, 1.0, 1.0]
        local = np.eye(4)
        local[:3, :3] = Rotation.from_quat(node['rotation']).as_matrix()
        local[:3, 3] = node['translation']
        world[name] = basis @ local

    fitted = deepcopy(base_ref)
    for row in fitted:
        name = row['Name']
        pos = world[name][:3, 3]
        expected = pts[name] if name in pts else row['p']
        if not np.allclose(pos, expected, rtol=0.0, atol=1e-5):
            raise ValueError(f'Mesh and target skeleton disagree at {name}')
        row['p'] = pos.tolist()
    return fitted, limb_weights.align(target), arm_xform


def _bone_mapping_table(base_names: list[str], arm_xform: dict) -> tuple[dict[str, int], dict[str, tuple[np.ndarray, np.ndarray]]]:
    idx = {n: i for i, n in enumerate(base_names)}
    mapping: dict[str, int] = {
        'Dummy_Root': idx['Pelvis'],
        'Root_M': idx['Pelvis'],
        'Spine1_M': idx['Spine'],
        'Spine2_M': idx['Spine1'],
        'Chest_M': idx['Spine2'],
        'Neck_M': idx['Neck'],
        'Head_M': idx['Head'],
    }
    xforms: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for side in ('L', 'R'):
        for nm in (f'Hip_{side}', f'Hip_{side}_Twist_01', f'Hip_{side}_Twist_02'):
            mapping[nm] = idx[f'{side}_Thigh']
        mapping[f'Knee_{side}'] = idx[f'{side}_Calf']
        mapping[f'Ankle_{side}'] = idx[f'{side}_Foot']
        mapping[f'Toes_{side}'] = idx[f'{side}_Toe0']
        mapping[f'ToesEnd_{side}_endBone'] = idx[f'{side}_Toe0']

        mapping[f'Scapula_{side}'] = idx[f'{side}_Clavicle']
        for nm in (f'Shoulder_{side}', f'Shoulder_Twist_{side}', f'Shoulder_{side}_Twist_01', f'Shoulder_{side}_Twist_02'):
            mapping[nm] = idx[f'{side}_UpperArm']
            xforms[nm] = arm_xform[f'{side}_Upper']
        for nm in (f'Elbow_{side}', f'Elbow_Twist_{side}'):
            mapping[nm] = idx[f'{side}_Forearm']
            xforms[nm] = arm_xform[f'{side}_Fore']

        hand_map = {
            f'Wrist_{side}': f'{side}_Hand',
            f'RingFinger0_{side}': f'{side}_Hand',
            f'PinkyFinger0_{side}': f'{side}_Hand',
            f'ThumbFinger1_{side}': f'{side}_Finger0',
            f'ThumbFinger2_{side}': f'{side}_Finger01',
            f'ThumbFinger3_{side}': f'{side}_Finger02',
            f'ThumbFinger4_{side}_endBone': f'{side}_Finger02',
            f'IndexFinger1_{side}': f'{side}_Finger1',
            f'IndexFinger2_{side}': f'{side}_Finger11',
            f'IndexFinger3_{side}': f'{side}_Finger12',
            f'IndexFinger4_{side}_endBone': f'{side}_Finger12',
            f'MiddleFinger1_{side}': f'{side}_Finger2',
            f'MiddleFinger2_{side}': f'{side}_Finger21',
            f'MiddleFinger3_{side}': f'{side}_Finger22',
            f'MiddleFinger4_{side}_endBone': f'{side}_Finger22',
            f'RingFinger1_{side}': f'{side}_Finger3',
            f'RingFinger2_{side}': f'{side}_Finger31',
            f'RingFinger3_{side}': f'{side}_Finger32',
            f'RingFinger4_{side}_endBone': f'{side}_Finger32',
            f'PinkyFinger1_{side}': f'{side}_Finger4',
            f'PinkyFinger2_{side}': f'{side}_Finger41',
            f'PinkyFinger3_{side}': f'{side}_Finger42',
            f'PinkyFinger4_{side}_endBone': f'{side}_Finger42',
        }
        for bg_nm, nr_nm in hand_map.items():
            mapping[bg_nm] = idx[nr_nm]
            xforms[bg_nm] = arm_xform[f'{side}_Hand']

    return mapping, xforms


def bind_mesh(mesh, base_names: list[str], arm_xform: dict, floor_shift: float):
    """Scale a BG3 mesh by SCALE, lower arms rigidly to match Nightreign, and remap skin weights to 56 bones."""
    mapping, xforms = _bone_mapping_table(base_names, arm_xform)
    head_id = base_names.index('Head')
    pelvis_id = base_names.index('Pelvis')

    # Map every bone in this mesh's own skin to one of the 56 base humanoid bones.
    recs, _ = load_skeleton(GLB_DIR / 'ELF_M_Base.glb')
    parent_by_name = {r['name']: (recs[r['parent']]['name'] if r['parent'] >= 0 else None) for r in recs}

    skin_to_nr = np.empty(len(mesh.skin_names), dtype=np.int32)
    rot_arr = np.broadcast_to(np.eye(3, dtype=np.float64), (len(mesh.skin_names), 3, 3)).copy()
    off_arr = np.zeros((len(mesh.skin_names), 3), dtype=np.float64)

    for i, nm in enumerate(mesh.skin_names):
        cur = nm
        resolved = None
        while cur is not None:
            if cur in mapping:
                resolved = cur
                break
            cur = parent_by_name.get(cur)
        if resolved is None:
            # Facial bones & hair sockets attach rigidly to Head_M in Nightreign.
            skin_to_nr[i] = head_id if ('hair' in nm.lower() or 'eye' in nm.lower() or 'brow' in nm.lower()
                                          or 'lip' in nm.lower() or 'jaw' in nm.lower() or 'cheek' in nm.lower()
                                          or 'nose' in nm.lower() or 'smile' in nm.lower() or 'chin' in nm.lower()
                                          or 'teeth' in nm.lower() or 'tongue' in nm.lower() or 'gullet' in nm.lower()
                                          or 'piercing' in nm.lower() or 'beard' in nm.lower() or 'ear' in nm.lower()) else pelvis_id
        else:
            skin_to_nr[i] = mapping[resolved]
            if resolved in xforms:
                rot_arr[i], off_arr[i] = xforms[resolved]

    pos_raw = mesh.pos.astype(np.float64) * SCALE
    pos_raw[:, 1] -= floor_shift
    j = np.clip(mesh.joints, 0, len(mesh.skin_names) - 1)
    w = mesh.weights.astype(np.float64)

    # Linear blend skinning transform for lowered arms/hands (identity for torso/legs/head/hair!).
    linear = np.einsum('ni,nijk->njk', w, rot_arr[j])
    trans = np.einsum('ni,nij->nj', w, off_arr[j])
    pos = np.einsum('nij,nj->ni', linear, pos_raw) + trans
    norm = np.linalg.solve(linear.transpose(0, 2, 1), mesh.norm.astype(np.float64)[:, :, None])[:, :, 0]
    norm = unit(norm)

    nr_w = np.zeros((len(pos), 56), dtype=np.float32)
    np.add.at(nr_w, (np.arange(len(pos))[:, None], skin_to_nr[j]), w.astype(np.float32))
    nr_w /= np.maximum(1e-8, nr_w.sum(axis=1, keepdims=True))
    if not np.allclose(nr_w.sum(1), 1.0, atol=1e-4):
        raise ValueError(f'Invalid base weights on {mesh.name}')
    return pos, norm, nr_w


def trim_body_under_armor(mesh):
    """Keep only Body triangles visible at neck (inside collar/shoulders) and wrists/hands."""
    p = mesh.pos
    # Restrict neck strictly inside |x| < 0.11 so shoulder tops (y up to 1.631) are excluded
    # and never poke through the velvet epaulets; use all() so no triangle bridges onto shoulders.
    keep_v = ((p[:, 1] > 1.58) & (np.abs(p[:, 0]) < 0.11)) | (np.abs(p[:, 0]) > 0.635)
    keep_f = keep_v[mesh.tri].all(axis=1)
    tri = mesh.tri[keep_f]
    ids, inv = np.unique(tri.ravel(), return_inverse=True)
    return type(mesh)(
        name=mesh.name,
        pos=mesh.pos[ids],
        norm=mesh.norm[ids],
        uv=mesh.uv[ids],
        joints=mesh.joints[ids],
        weights=mesh.weights[ids],
        tri=inv.reshape(-1, 3).astype(np.int32),
        skin_names=mesh.skin_names,
        target_names=mesh.target_names,
        targets_pos=[t[ids] for t in mesh.targets_pos],
        node_world=mesh.node_world,
    )


def apply_limb_roll(part, atlas, pos, weights, order, world):
    """Split UpperArm/Forearm/Thigh/Calf weights smoothly into Nightreign's 16 corrective twist helpers."""
    if (part, atlas) not in (('bd', 'Body'), ('hd', 'Shirt'), ('am', 'Lace'), ('lg', 'Pants'), ('lg', 'Boots')):
        return weights
    out = weights.copy()
    budget = 4 - np.count_nonzero(weights, axis=1)
    for k, (base_nm, child_nm, full_nm) in enumerate(limb_weights.SEGMENTS):
        if part in ('bd', 'hd', 'am') and k >= 2:
            continue
        if part == 'lg' and k < 2:
            continue
        for side in ('L_', 'R_'):
            ix, half, all_ = (order.index(side + n) for n in (base_nm, full_nm + '1', full_nm))
            assert max(ix, half, all_) < min(256, out.shape[1])
            ids = np.flatnonzero(weights[:, ix] > 0)
            if not len(ids):
                continue
            start = world[side + base_nm][:3, 3]
            axis = world[side + child_nm][:3, 3] - start
            span = (pos[ids] - start) @ axis / np.dot(axis, axis)
            t = np.clip(1.0 - span if k % 2 == 0 else span, 0.0, 1.0)
            gain = (0.85, 0.85, 0.85, 0.55)[k]
            r = 2.0 * gain * t
            w = weights[ids, ix]
            tight = budget[ids] <= 0
            if k == 2:
                other = order.index(('R_' if side == 'L_' else 'L_') + base_nm)
                tight |= (budget[ids] == 1) & (weights[ids, other] > w)
            r[tight] = np.rint(r[tight])
            whole = np.rint(w * 255.0)
            lo = np.rint(whole * np.maximum(0.0, 1.0 - r))
            hi = np.rint(whole * np.maximum(0.0, r - 1.0))
            out[ids, ix] = lo / 255.0
            out[ids, half] = (whole - lo - hi) / 255.0
            out[ids, all_] = hi / 255.0
            budget[ids] -= (r > 0) & (r != 1) & (r < 2)
    assert (np.count_nonzero(out, axis=1) <= 4).all()
    assert np.allclose(out.sum(1), weights.sum(1), atol=1e-6)
    return out
