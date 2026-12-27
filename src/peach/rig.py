"""Bind Peach Ice (千咲) to the 150-bone Nightreign rest skeleton in metres."""
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation

import limb_weights
from .config import SCALE

def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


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


def _bone_idx(model):
    by_name = {b.name: i for i, b in enumerate(model.bones)}
    required = [
        '下半身', '上半身', '上半身1', '上半身2', '首', '頭',
        '左足D', '左ひざD', '左足首D', '左足先EX',
        '右足D', '右ひざD', '右足首D', '右足先EX',
        '左肩', '左腕', '左ひじ', '左手首',
        '右肩', '右腕', '右ひじ', '右手首',
    ]
    for nm in required:
        if nm not in by_name:
            raise ValueError(f'Missing expected Chisa bone: {nm}')
    return by_name


def _markers(model):
    """Build symmetric Nightreign target positions in metres from Chisa's PMX."""
    bm = _bone_idx(model)
    p = np.array([b.pos for b in model.bones], dtype=np.float64) * SCALE
    # Align lowest shoe sole cleanly to floor (y=0).
    floor_shift = float(model.pos[:, 1].min()) * SCALE
    p[:, 1] -= floor_shift

    pts = {
        'Pelvis': (p[bm['左足D']] + p[bm['右足D']]) * 0.5,
        'Spine':  p[bm['上半身']],
        'Spine1': p[bm['上半身1']],
        'Spine2': p[bm['上半身2']],
        'Neck':   p[bm['首']],
        'Head':   p[bm['頭']],
    }
    for side, sign, jp_s in (('L_', 1.0, '左'), ('R_', -1.0, '右')):
        leg_bones = (f'{jp_s}足D', f'{jp_s}ひざD', f'{jp_s}足首D', f'{jp_s}足先EX')
        for nm, jb, inset in zip(('Thigh', 'Calf', 'Foot', 'Toe0'), leg_bones, (0.0, 0.005, 0.012, 0.012)):
            # Use original toe position for natural sandal tip pivot; keep foot height exact.
            pos = p[bm[jb]].copy()
            if nm == 'Toe0':
                pos[1] = min(pos[1], p[bm[f'{jp_s}つま先']][1])
            pts[side + nm] = pos - np.array([inset * sign, 0.0, 0.0])

        pts[side + 'Clavicle'] = p[bm[f'{jp_s}肩']]
        shoulder = p[bm[f'{jp_s}腕']]
        elbow = p[bm[f'{jp_s}ひじ']]
        wrist = p[bm[f'{jp_s}手首']]
        # Relax A-pose arms downward to match Nightreign rest skeleton closely (~19 deg down),
        # preserving exact segment lengths.
        top = Rotation.from_euler('z', -18.5 * sign, degrees=True).apply(elbow - shoulder)
        low = Rotation.from_euler('z', -19.5 * sign, degrees=True).apply(wrist - elbow)
        low[2] -= 0.032
        low *= np.linalg.norm(wrist - elbow) / np.linalg.norm(low)
        hand = shoulder + top + low
        pts[side + 'UpperArm'] = shoulder
        pts[side + 'Forearm'] = shoulder + top
        pts[side + 'Hand'] = hand

        turn = Rotation.from_euler('xyz', [-7.0, 15.0 * sign, -18.0 * sign], degrees=True)
        finger_groups = (
            (0, (f'{jp_s}親指０', f'{jp_s}親指１', f'{jp_s}親指２')),
            (1, (f'{jp_s}人指１', f'{jp_s}人指２', f'{jp_s}人指３')),
            (2, (f'{jp_s}中指１', f'{jp_s}中指２', f'{jp_s}中指３')),
            (3, (f'{jp_s}薬指１', f'{jp_s}薬指２', f'{jp_s}薬指３')),
            (4, (f'{jp_s}小指１', f'{jp_s}小指２', f'{jp_s}小指３')),
        )
        for fi, jnames in finger_groups:
            for ji, suffix in enumerate(('', '1', '2')):
                pts[f'{side}Finger{fi}{suffix}'] = hand + turn.apply(p[bm[jnames[ji]]] - wrist)
    return pts, floor_shift


def fit_body(model, base, src):
    """Return fitted 56-bone reference list and aligned 150-bone target rig."""
    if len(base) != 56 or len(src) != 150:
        raise ValueError('Expected 56-joint base rig and 150-joint game source')
    pts, floor_shift = _markers(model)
    roots = {'Master', 'RootPos', 'RootRotY', 'RootRotXZ'}
    if set(pts) | roots != {row['Name'] for row in base}:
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

    fitted = deepcopy(base)
    for row in fitted:
        name = row['Name']
        pos = world[name][:3, 3]
        expected = pts[name] if name in pts else row['p']
        if not np.allclose(pos, expected, rtol=0.0, atol=1e-5):
            raise ValueError(f'Mesh and target skeleton disagree at {name}')
        row['p'] = pos.tolist()
    return fitted, limb_weights.align(target), floor_shift


def bind(model, base, floor_shift=0.0):
    """Deform Chisa's vertices/normals and compute 56-bone base skin weights."""
    bm = _bone_idx(model)
    bones = model.bones
    src = np.array([b.pos for b in bones], dtype=np.float64) * SCALE
    src[:, 1] -= floor_shift
    ref = np.array([b['p'] for b in base], dtype=np.float64)

    pos_raw = model.pos.astype(np.float64) * SCALE
    pos_raw[:, 1] -= floor_shift
    n = len(pos_raw)

    rot = np.zeros((len(src), 3, 3), dtype=np.float64)
    offset = np.zeros_like(src)
    targets = {}

    # Core spine & head mapping (base.json indices).
    for nm in ('操作中心', '全ての親', 'センター', 'センター2', 'グルーブ', 'グルーブ2', '腰', '下半身', '下半身先'):
        if nm in bm:
            targets[bm[nm]] = 2  # Pelvis
    for nm, tid in (('上半身', 5), ('上半身1', 6), ('上半身2', 7), ('首', 8), ('頭', 9)):
        targets[bm[nm]] = tid

    # Limbs (left=0, right=1).
    for side, jp_s in ((0, '左'), (1, '右')):
        arm_t = 12 + side * 4      # L_Clavicle=12, R_Clavicle=16
        hip_t = 10 + side          # L_Thigh=10, R_Thigh=11
        calf_t = 20 if side == 0 else 38
        foot_t = calf_t + 1
        toe_t = calf_t + 2

        for prefix in ('',):
            targets[bm[f'腰キャンセル{jp_s}']] = hip_t
            for k in (f'{jp_s}足', f'{jp_s}足D'):
                targets[bm[k]] = hip_t
            for k in (f'{jp_s}ひざ', f'{jp_s}ひざD'):
                targets[bm[k]] = calf_t
            for k in (f'{jp_s}足首', f'{jp_s}足首D'):
                targets[bm[k]] = foot_t
            for k in (f'{jp_s}つま先', f'{jp_s}足先EX'):
                targets[bm[k]] = toe_t
        for nm in (f'Leg_{jp_s}M', f'Leg_{jp_s}F', f'Leg_{jp_s}B'):
            if nm in bm:
                targets[bm[nm]] = hip_t
        for nm in (f'{jp_s}Knee_B', f'{jp_s}Knee_F'):
            if nm in bm:
                targets[bm[nm]] = hip_t

        # Exact arm segment fits.
        sh_i, el_i, wr_i = bm[f'{jp_s}腕'], bm[f'{jp_s}ひじ'], bm[f'{jp_s}手首']
        upper = fit_segment(src[sh_i], src[el_i], ref[arm_t + 1], ref[arm_t + 2])
        fore = fit_segment(src[el_i], src[wr_i], ref[arm_t + 2], ref[arm_t + 3])

        for nm in (f'{jp_s}肩P', f'{jp_s}肩', f'{jp_s}肩C'):
            targets[bm[nm]] = arm_t
        for nm in (f'{jp_s}腕', f'{jp_s}腕捩', f'{jp_s}腕捩1', f'{jp_s}腕捩2', f'{jp_s}腕捩3', f'{jp_s}Elbow_B', f'{jp_s}Elbow_F'):
            if nm in bm:
                targets[bm[nm]] = arm_t + 1
                rot[bm[nm]], offset[bm[nm]] = upper
        for nm in (f'{jp_s}ひじ', f'{jp_s}手捩', f'{jp_s}手捩1', f'{jp_s}手捩2', f'{jp_s}手捩3'):
            if nm in bm:
                targets[bm[nm]] = arm_t + 2
                rot[bm[nm]], offset[bm[nm]] = fore

        # Rigid hand rotation/scale fit (matching wrist + distal fingertips, excluding thumb base).
        fbase = 23 if side == 0 else 41
        # Map digits cleanly to Nightreign 56-bone palette:
        # L: Finger0..02=23,24,25; 1..12=26,27,34; 2..22=28,29,35; 3..32=30,31,36; 4..42=32,33,37
        # R: +18 offset
        dmap = [
            (f'{jp_s}親指０', fbase + 0), (f'{jp_s}親指１', fbase + 1), (f'{jp_s}親指２', fbase + 2), (f'{jp_s}親指先', fbase + 2),
            (f'{jp_s}人指１', fbase + 3), (f'{jp_s}人指２', fbase + 4), (f'{jp_s}人指３', fbase + 11), (f'{jp_s}人指先', fbase + 11),
            (f'{jp_s}中指１', fbase + 5), (f'{jp_s}中指２', fbase + 6), (f'{jp_s}中指３', fbase + 12), (f'{jp_s}中指先', fbase + 12),
            (f'{jp_s}薬指１', fbase + 7), (f'{jp_s}薬指２', fbase + 8), (f'{jp_s}薬指３', fbase + 13), (f'{jp_s}薬指先', fbase + 13),
            (f'{jp_s}小指１', fbase + 9), (f'{jp_s}小指２', fbase + 10), (f'{jp_s}小指３', fbase + 14), (f'{jp_s}小指先', fbase + 14),
        ]
        targets[wr_i] = arm_t + 3
        for nm in (f'{jp_s}ダミー', f'{jp_s}手先'):
            if nm in bm:
                targets[bm[nm]] = arm_t + 3
        for nm, tid in dmap:
            targets[bm[nm]] = tid

        hand_src_ids = [wr_i] + [bm[nm] for nm, _ in dmap if not nm.startswith(f'{jp_s}親指')]
        hand_dst_ids = [arm_t + 3] + [tid for nm, tid in dmap if not nm.startswith(f'{jp_s}親指')]
        left = src[hand_src_ids] - src[wr_i]
        right = ref[hand_dst_ids] - ref[arm_t + 3]
        r_hand = Rotation.align_vectors(right, left)[0].as_matrix()
        r_hand *= np.sum(right * (left @ r_hand.T)) / np.sum(left ** 2)
        t_hand = ref[arm_t + 3] - r_hand @ src[wr_i]

        hand_all = [wr_i] + [bm[nm] for nm, _ in dmap] + [bm[nm] for nm in (f'{jp_s}ダミー', f'{jp_s}手先') if nm in bm]
        for j in hand_all:
            rot[j], offset[j] = r_hand, t_hand

        # Slight per-digit alignment so knuckles match Nightreign targets smoothly.
        digit_triples = [
            [f'{jp_s}親指０', f'{jp_s}親指１', f'{jp_s}親指２'],
            [f'{jp_s}人指１', f'{jp_s}人指２', f'{jp_s}人指３'],
            [f'{jp_s}中指１', f'{jp_s}中指２', f'{jp_s}中指３'],
            [f'{jp_s}薬指１', f'{jp_s}薬指２', f'{jp_s}薬指３'],
            [f'{jp_s}小指１', f'{jp_s}小指２', f'{jp_s}小指３'],
        ]
        for fi, names in enumerate(digit_triples):
            ids = [bm[nm] for nm in names]
            tids = [targets[j] for j in ids]
            delta = ref[tids] - src[ids] @ r_hand.T - t_hand
            offset[ids] += 0.50 * delta.mean(axis=0) + 0.20 * delta
            if fi == 0:
                offset[ids[0]] = t_hand + 0.20 * delta[0]

    # Propagate rigid links down hair/ribbon/dress/chest/ring chains.
    def assign(i):
        if i in targets:
            return
        par = bones[i].parent
        if par < 0:
            targets[i] = 2
            return
        assign(par)
        targets[i] = targets[par]
        rot[i] = rot[par]
        offset[i] = offset[par]

    for i in range(len(bones)):
        assign(i)

    mapping = np.array([targets[i] for i in range(len(bones))], dtype=np.int32)
    b = np.maximum(0, model.bone_ids)
    w = model.weights.astype(np.float64)
    weights = np.zeros((n, 56), dtype=np.float32)
    np.add.at(weights, (np.arange(n)[:, None], mapping[b]), w)

    # Smooth height/depth mapping for torso/legs/head/hair (leaves exact limb segments untouched!).
    body = pos_raw.copy()
    anchors_src = src[[bm['左足首D'], bm['左ひざD'], bm['左足D'], bm['上半身'], bm['上半身2'], bm['左腕'], bm['首'], bm['頭']]]
    anchors_dst = ref[[21, 20, 10, 5, 7, 13, 8, 9]]
    heights = np.r_[0.0, anchors_src[:, 1]]
    delta_y = np.r_[0.0, anchors_dst[:, 1] - anchors_src[:, 1]]
    body[:, 1] += np.interp(pos_raw[:, 1], heights, delta_y)
    # Match slight depth offsets cleanly.
    body[:, 2] += np.interp(pos_raw[:, 1], anchors_src[[0, 1, 2, 5, 7], 1],
                            (anchors_dst - anchors_src)[[0, 1, 2, 5, 7], 2])
    sign = np.sign(pos_raw[:, 0])
    hips_dx = np.interp(pos_raw[:, 1], anchors_src[:3, 1], (anchors_dst - anchors_src)[:3, 0])
    body[:, 0] += sign * hips_dx * smooth(np.abs(pos_raw[:, 0]) / max(1e-6, src[bm['左足D'], 0])) * (1.0 - smooth((pos_raw[:, 1] - src[bm['左足D'], 1]) / 0.22))

    limb = np.any(rot != 0, axis=(1, 2))
    share = np.sum(w * limb[b], axis=1)
    pos = body.copy()
    norm = model.norm.astype(np.float64).copy()
    use = share > 0
    if np.any(use):
        linear = np.einsum('ni,nijk->njk', w[use], rot[b[use]])
        trans = np.einsum('ni,nij->nj', w[use], offset[b[use]])
        rest = pos_raw[use]
        pos[use] = np.einsum('nij,nj->ni', linear, rest) + trans + (1.0 - share[use, None]) * body[use]
        linear += (1.0 - share[use, None, None]) * np.eye(3)
        norm[use] = np.linalg.solve(linear.transpose(0, 2, 1), norm[use, :, None])[:, :, 0]
    norm = unit(norm)

    # Blend any stray pelvis/hip weight smoothly on waist.
    weights /= np.maximum(1e-8, weights.sum(axis=1, keepdims=True))
    if not np.allclose(weights.sum(1), 1.0, atol=1e-4) or weights.min() < -1e-4:
        raise ValueError('Invalid base skin weights')
    return pos, norm, weights


def apply_limb_roll(part, atlas, pos, weights, order, world):
    """Apply Nightreign corrective twist bone weights cleanly inside original budget."""
    if (part, atlas) not in (('bd', 'Up'), ('bd', 'Down'), ('hd', 'Cloth'), ('lg', 'Shoes')):
        return weights
    out = weights.copy()
    physical = [i for i, n in enumerate(order[:weights.shape[1]]) if n.startswith('Peach_')]
    free = np.any(weights[:, physical] > 0, axis=1) if physical else np.zeros(len(weights), bool)
    budget = 4 - np.count_nonzero(weights, axis=1)
    for k, (base_nm, child_nm, full_nm) in enumerate(limb_weights.SEGMENTS):
        if (part, atlas) in (('bd', 'Up'), ('hd', 'Cloth')) and k >= 2:
            continue
        if (part, atlas) in (('bd', 'Down'), ('lg', 'Shoes')) and k < 2:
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
            gain = (0.85, 0.85, 0.90, 0.65)[k]
            if k == 3:
                # Open sandals: keep calf above ankle rigid, smoothly roll ankle foot bend.
                t = np.clip((span - 0.72) / 0.28, 0.0, 1.0)
            # Keep hd/Cloth (only Cloth_Sleeve on R_UpperArm) at the same twist gain as bd/Up
            # so the fitted sleeve band stays locked with Up_Skin underneath and Up_Flower on top.
            if np.any(free[ids] | (budget[ids] <= 0)):
                from scipy.spatial import cKDTree
                anchors = free[ids] | (budget[ids] <= 0)
                d = cKDTree(pos[ids[anchors]]).query(pos[ids])[0]
                x = np.clip(d / 0.065, 0.0, 1.0)
                t *= x * x * (3.0 - 2.0 * x)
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
