"""Hybrid bone + blendshape facial expression synthesis for Astarion (15 Nightreign clips).

Combines:
- BG3's 181 facial bones (eyelids, eyeballs, jaw, lower_teeth, tongue, brows, lip corners, cheeks)
  via exact LBS so skin, eyelashes, and vampire fangs move together smoothly.
- Subtle corrective weights of BG3's head_blendshape.* targets on ELF_M_NKD_Head_Astarion_Mesh
  (avoiding jaw_open_bs stacking on top of bone jaw rotation, which previously elongated the chin).
"""
import numpy as np
from scipy.spatial.transform import Rotation

from . import config
from .glb import load_node_parents


_HEAD_PARENTS: dict[str, str | None] | None = None


def _head_parents() -> dict[str, str | None]:
    global _HEAD_PARENTS
    if _HEAD_PARENTS is None:
        _HEAD_PARENTS = load_node_parents(config.GLB_DIR / 'ELF_M_NKD_Head_Astarion.glb')
    return _HEAD_PARENTS


def _merge(*dicts):
    out = {}
    for d in dicts:
        for k, (rot, tr) in d.items():
            if k in out:
                r0, t0 = out[k]
                out[k] = (
                    (r0[0] + rot[0], r0[1] + rot[1], r0[2] + rot[2]),
                    (t0[0] + tr[0], t0[1] + tr[1], t0[2] + tr[2]),
                )
            else:
                out[k] = (tuple(rot), tuple(tr))
    return out


def _blink(left=True, right=True, upper=-30.0, lower=9.0):
    # In BG3 space (-Z front, +X left, +Y up), negative X rotation lowers upper lids (-Y),
    # positive X rotation raises lower lids (+Y). Keep lower >= 0 to avoid exposing socket gap.
    bones = {}
    if left:
        for nm in ('eye_l_upperlid_01', 'eye_l_upperlid_02', 'eye_l_upperlid_03'):
            bones[nm] = ((upper, 0.0, 0.0), (0.0, 0.0, 0.0))
        if lower != 0.0:
            for nm in ('eye_l_lowerlid_01', 'eye_l_lowerlid_02', 'eye_l_lowerlid_03'):
                bones[nm] = ((lower, 0.0, 0.0), (0.0, 0.0, 0.0))
    if right:
        for nm in ('eye_r_upperlid_01', 'eye_r_upperlid_02', 'eye_r_upperlid_03'):
            bones[nm] = ((upper, 0.0, 0.0), (0.0, 0.0, 0.0))
        if lower != 0.0:
            for nm in ('eye_r_lowerlid_01', 'eye_r_lowerlid_02', 'eye_r_lowerlid_03'):
                bones[nm] = ((lower, 0.0, 0.0), (0.0, 0.0, 0.0))
    return bones


def _jaw(deg, lip_part=0.0):
    # Hierarchical FK in mesh_delta automatically carries lower_teeth, lowerlip_00..12,
    # chin_l/r, tongue_*, and gullet around jaw's exact BG3 pivot. Do NOT double-rotate them.
    bones = {
        'jaw': ((-deg, 0.0, 0.0), (0.0, 0.0, 0.0)),
    }
    if lip_part > 0.0:
        weights = (0.15, 0.35, 0.65, 0.90, 1.0, 0.90, 0.65, 0.35, 0.15)
        for idx, w in zip(range(2, 11), weights):
            bones[f'lowerlip_{idx:02d}'] = ((0.0, 0.0, 0.0), (0.0, -lip_part * w, 0.0005 * w))
            bones[f'upperlip_{idx:02d}'] = ((0.0, 0.0, 0.0), (0.0, lip_part * 0.55 * w, -0.0004 * w))
    return bones


def _lip_corners(left=0.0, right=0.0, lift=0.0048, pull=0.0036, back=0.0022):
    """Move lip corners upward/outward for natural smiles, smirks (+), or frowns (-)."""
    bones = {}
    falloff = (1.0, 0.85, 0.58, 0.32, 0.14)
    if right != 0.0:
        for i, w in enumerate(falloff):
            dx, dy, dz = -pull * right * w, lift * right * w, back * right * w
            if right < 0:
                dx *= 0.25
                dz = -0.0008 * abs(right) * w
            bones[f'upperlip_{i:02d}'] = ((0.0, 0.0, 0.0), (dx, dy, dz))
            bones[f'lowerlip_{i:02d}'] = ((0.0, 0.0, 0.0), (dx, dy * 0.92, dz))
        if right > 0:
            bones['cheek_middle_r'] = ((0.0, 0.0, 0.0), (-0.0012 * right, 0.0022 * right, 0.0006 * right))
            bones['cheek_upper_r'] = ((0.0, 0.0, 0.0), (0.0, 0.0014 * right, 0.0))
    if left != 0.0:
        for i, w in enumerate(falloff):
            k = 12 - i
            dx, dy, dz = pull * left * w, lift * left * w, back * left * w
            if left < 0:
                dx *= 0.25
                dz = -0.0008 * abs(left) * w
            bones[f'upperlip_{k:02d}'] = ((0.0, 0.0, 0.0), (dx, dy, dz))
            bones[f'lowerlip_{k:02d}'] = ((0.0, 0.0, 0.0), (dx, dy * 0.92, dz))
        if left > 0:
            bones['cheek_middle_l'] = ((0.0, 0.0, 0.0), (0.0012 * left, 0.0022 * left, 0.0006 * left))
            bones['cheek_upper_l'] = ((0.0, 0.0, 0.0), (0.0, 0.0014 * left, 0.0))
    return bones


def _brows(l_in=0.0, r_in=0.0, l_out=0.0, r_out=0.0):
    bones = {}
    if l_in != 0.0 or r_in != 0.0:
        bones['brow_m'] = ((0.0, 0.0, 0.0), (0.0, 0.5 * (l_in + r_in), 0.0))
    if l_in != 0.0:
        bones['brow_l_01'] = ((0.0, 0.0, 0.0), (0.0, l_in, 0.0))
        bones['brow_l_02'] = ((0.0, 0.0, 0.0), (0.0, l_in * 0.65, 0.0))
    if r_in != 0.0:
        bones['brow_r_01'] = ((0.0, 0.0, 0.0), (0.0, r_in, 0.0))
        bones['brow_r_02'] = ((0.0, 0.0, 0.0), (0.0, r_in * 0.65, 0.0))
    if l_out != 0.0:
        bones['brow_l_03'] = ((0.0, 0.0, 0.0), (0.0, l_out, 0.0))
        bones['brow_l_04'] = ((0.0, 0.0, 0.0), (0.0, l_out * 0.6, 0.0))
    if r_out != 0.0:
        bones['brow_r_03'] = ((0.0, 0.0, 0.0), (0.0, r_out, 0.0))
        bones['brow_r_04'] = ((0.0, 0.0, 0.0), (0.0, r_out * 0.6, 0.0))
    return bones


def _gaze(yaw_deg=0.0, pitch_deg=0.0):
    return {
        'eye_l': ((pitch_deg, yaw_deg, 0.0), (0.0, 0.0, 0.0)),
        'eye_r': ((pitch_deg, yaw_deg, 0.0), (0.0, 0.0, 0.0)),
    }


EXPRESSIONS = {
    '基础': {'bones': {}, 'bs': {}},
    '笑': {
        'bones': _merge(
            _blink(True, True, -5.0, 6.0),
            _jaw(2.5, lip_part=0.0018),
            _lip_corners(0.95, 0.95),
            _brows(0.0010, 0.0010, 0.0015, 0.0015),
        ),
        'bs': {'lips_smile_l_bs': 0.014, 'lips_smile_r_bs': 0.014,
               'squint_l_bs': 0.014, 'squint_r_bs': 0.014},
    },
    '大笑': {
        'bones': _merge(
            _blink(True, True, -9.0, 8.5),
            _jaw(6.8, lip_part=0.0036),
            _lip_corners(1.30, 1.30),
            _brows(0.0020, 0.0020, 0.0024, 0.0024),
        ),
        'bs': {'lips_smile_l_bs': 0.018, 'lips_smile_r_bs': 0.018,
               'squint_l_bs': 0.020, 'squint_r_bs': 0.020},
    },
    '微笑': {
        'bones': _merge(
            _blink(True, True, -2.0, 2.5),
            _lip_corners(0.68, 0.68, lift=0.0040, pull=0.0028, back=0.0018),
        ),
        'bs': {'lips_smile_l_bs': 0.010, 'lips_smile_r_bs': 0.010,
               'squint_l_bs': 0.007, 'squint_r_bs': 0.007},
    },
    '怒': {
        # Vampire snarl: furrowed brows + slight fang reveal + tense parted mouth
        'bones': _merge(
            _blink(True, True, -7.0, 5.0),
            _jaw(3.8, lip_part=0.0026),
            _lip_corners(-0.50, -0.50),
            _brows(-0.0035, -0.0035, 0.0010, 0.0010),
        ),
        'bs': {'brow_mid_dn_l_bs': 0.020, 'brow_mid_dn_r_bs': 0.020,
               'brow_squeeze_bs': 0.028,
               'sneer_l_bs': 0.018, 'sneer_r_bs': 0.018,
               'upperlip_up_l_bs': 0.010, 'upperlip_up_r_bs': 0.010,
               'lips_funnel_bs': 0.006},
    },
    '悲': {
        'bones': _merge(
            _blink(True, True, -7.0, 2.5),
            _lip_corners(-0.92, -0.92),
            _brows(0.0032, 0.0032, -0.0018, -0.0018),
        ),
        'bs': {'brow_mid_up_l_bs': 0.020, 'brow_mid_up_r_bs': 0.020,
               'brow_squeeze_bs': 0.012,
               'lips_narrow_l_bs': 0.008, 'lips_narrow_r_bs': 0.008},
    },
    '惊': {
        'bones': _merge(
            _blink(True, True, 6.5, 0.0),
            _jaw(6.2, lip_part=0.0034),
            _brows(0.0040, 0.0040, 0.0034, 0.0034),
        ),
        'bs': {'brow_mid_up_l_bs': 0.024, 'brow_mid_up_r_bs': 0.024,
               'lips_funnel_bs': 0.012},
    },
    '慌张': {
        'bones': _merge(
            _blink(True, True, 4.5, 0.0),
            _jaw(3.8, lip_part=0.0022),
            _gaze(8.0, 0.0),
            _lip_corners(-0.35, -0.35),
            _brows(0.0032, 0.0032, 0.0012, 0.0012),
        ),
        'bs': {'brow_mid_up_l_bs': 0.020, 'brow_mid_up_r_bs': 0.020,
               'brow_squeeze_bs': 0.014, 'lips_funnel_bs': 0.006},
    },
    '害怕': {
        'bones': _merge(
            _blink(True, True, 5.5, 0.0),
            _jaw(4.4, lip_part=0.0026),
            _lip_corners(-0.62, -0.62),
            _brows(0.0038, 0.0038, 0.0008, 0.0008),
        ),
        'bs': {'brow_mid_up_l_bs': 0.024, 'brow_mid_up_r_bs': 0.024,
               'brow_squeeze_bs': 0.020, 'lips_funnel_bs': 0.008},
    },
    '得意': {
        # Signature Astarion smirk: asymmetrical lopsided grin + raised right brow + coy squint
        'bones': _merge(
            _blink(True, True, -4.5, 3.5),
            _lip_corners(1.25, 0.10, lift=0.0052, pull=0.0040, back=0.0024),
            _brows(-0.0012, 0.0026, -0.0008, 0.0022),
        ),
        'bs': {'lips_smile_l_bs': 0.020, 'squint_l_bs': 0.014, 'squint_r_bs': 0.006,
               'sneer_l_bs': 0.008, 'brow_mid_up_r_bs': 0.012},
    },
    '认真': {
        'bones': _merge(
            _blink(True, True, -5.5, 3.0),
            _brows(-0.0024, -0.0024, -0.0005, -0.0005),
            _lip_corners(-0.20, -0.20),
        ),
        'bs': {'brow_mid_dn_l_bs': 0.016, 'brow_mid_dn_r_bs': 0.016,
               'brow_squeeze_bs': 0.016, 'squint_l_bs': 0.008, 'squint_r_bs': 0.008},
    },
    '无聊': {
        'bones': _merge(
            _blink(True, True, -12.5, 2.0),
            _gaze(-9.0, -2.0),
            _lip_corners(-0.30, -0.30),
            _brows(-0.0010, -0.0010, 0.0, 0.0),
        ),
        'bs': {'brow_mid_dn_l_bs': 0.008, 'brow_mid_dn_r_bs': 0.008,
               'lips_narrow_l_bs': 0.008, 'lips_narrow_r_bs': 0.008},
    },
    '眨眼': {
        # Charming right-eye wink + asymmetric smirk
        'bones': _merge(
            _blink(left=False, right=True, upper=-30.0, lower=9.0),
            _lip_corners(0.35, 1.15, lift=0.0050, pull=0.0038, back=0.0022),
            _brows(0.0020, -0.0010, 0.0016, -0.0006),
        ),
        'bs': {'lips_smile_r_bs': 0.018, 'brow_mid_up_l_bs': 0.012, 'squint_r_bs': 0.018},
    },
    '闭眼': {
        'bones': _blink(True, True, upper=-30.0, lower=9.0),
        'bs': {},
    },
    '张嘴': {
        'bones': _merge(
            _blink(True, True, 3.0, 0.0),
            _jaw(8.2, lip_part=0.0044),
            _brows(0.0018, 0.0018, 0.0016, 0.0016),
        ),
        'bs': {'lips_funnel_bs': 0.010, 'upperlip_up_l_bs': 0.006, 'upperlip_up_r_bs': 0.006},
    },
}


def mesh_delta(glb_mesh, spec: dict, scale: float) -> np.ndarray:
    """Compute per-vertex displacement (in metres, Nightreign scale) for one head GLB mesh."""
    vcount = len(glb_mesh.pos)
    pos = glb_mesh.pos.astype(np.float64)
    out = np.zeros((vcount, 3), dtype=np.float64)

    # 1. Head blendshapes (applied only where target_names exist — Head_Mesh).
    bs_spec = spec.get('bs', {})
    if bs_spec and glb_mesh.target_names:
        name_to_idx = {nm.removeprefix('head_blendshape.'): i for i, nm in enumerate(glb_mesh.target_names)}
        for nm, w in bs_spec.items():
            idx = name_to_idx.get(nm)
            if idx is None:
                raise ValueError(f'Unknown blendshape {nm!r} on {glb_mesh.name}')
            out += float(w) * glb_mesh.targets_pos[idx].astype(np.float64)

    # 2. Hierarchical facial bone FK LBS deltas around each bone's BG3 rest pivot.
    # Propagating parent delta transforms ensures jaw's children (lower_teeth, lowerlip_00..12,
    # chin_l/r, tongue_*, gullet) swing rigidly around jaw's pivot instead of detaching.
    bone_spec = spec.get('bones', {})
    if bone_spec:
        base_pos = pos + out
        bone_delta = np.zeros((vcount, 3), dtype=np.float64)
        parents = _head_parents()
        delta_cache: dict[str, np.ndarray] = {}
        eye4 = np.eye(4, dtype=np.float64)

        def bone_transform(nm: str) -> np.ndarray:
            cached = delta_cache.get(nm)
            if cached is not None:
                return cached
            par = parents.get(nm)
            parent_d = bone_transform(par) if par is not None else eye4
            if nm in bone_spec and nm in glb_mesh.node_world:
                euler_deg, t_vec = bone_spec[nm]
                R = Rotation.from_euler('xyz', euler_deg, degrees=True).as_matrix()
                pv = glb_mesh.node_world[nm][:3, 3]
                local_d = np.eye(4, dtype=np.float64)
                local_d[:3, :3] = R
                local_d[:3, 3] = pv + np.asarray(t_vec, dtype=np.float64) - R @ pv
                mat = parent_d @ local_d
            else:
                mat = parent_d
            delta_cache[nm] = mat
            return mat

        active = {}
        for nm in glb_mesh.skin_names:
            M = bone_transform(nm)
            if not np.allclose(M, eye4, atol=1e-12):
                active[nm] = M
        for col in range(4):
            ji = glb_mesh.joints[:, col]
            wi = glb_mesh.weights[:, col]
            for local_id in np.unique(ji):
                if local_id < 0 or local_id >= len(glb_mesh.skin_names):
                    continue
                bn = glb_mesh.skin_names[int(local_id)]
                M = active.get(bn)
                if M is None:
                    continue
                sel = (ji == local_id) & (wi > 0.0)
                if not sel.any():
                    continue
                moved = base_pos[sel] @ M[:3, :3].T + M[:3, 3]
                bone_delta[sel] += wi[sel, None] * (moved - base_pos[sel])
        out += bone_delta

    return (out * scale).astype(np.float32)
