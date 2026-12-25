"""Secondary physics skeleton, chains, colliders, and profile for Peach Ice (千咲)."""
from dataclasses import replace
import math
import numpy as np
from scipy.spatial.transform import Rotation

from secondary import world_matrices, chain_axes, unit, quat
from .config import SLOT

# Each entry is (root, tip): (pull, spring, stiffness, gravity, immobile, max_angle_deg, radius_m, wind)
# Root-stiff / tip-soft curves inspired by Lily's proven drape profile so bangs, side-lock,
# ribbon tails, and iconic twin-tails flow silkily on idle, run, turn, jump, and stop.
CURVES = {
    'Fringe':   ((0.40, 0.45, 0.100, 0.032, 0.76, 10.0, 0.0060, 0.010),
                 (0.235, 0.57, 0.050, 0.072, 0.56, 18.0, 0.0060, 0.050)),
    'Side':     ((0.42, 0.39, 0.110, 0.050, 0.80, 14.0, 0.0140, 0.020),
                 (0.210, 0.49, 0.050, 0.120, 0.60, 28.0, 0.0140, 0.105)),
    'Ribbon':   ((0.29, 0.48, 0.065, 0.045, 0.64, 19.0, 0.0070, 0.018),
                 (0.135, 0.59, 0.035, 0.118, 0.39, 32.0, 0.0070, 0.102)),
    'TailStem': ((0.60, 0.36, 0.200, 0.080, 0.84, 16.0, 0.0280, 0.015),
                 (0.400, 0.42, 0.110, 0.180, 0.72, 32.0, 0.0280, 0.055)),
    'Tail':     ((0.18, 0.34, 0.022, 0.300, 0.76, 56.0, 0.0200, 0.040),
                 (0.090, 0.44, 0.011, 0.680, 0.58, 60.0, 0.0180, 0.180)),
    'Chest':    ((0.74, 0.40, 0.240, 0.018, 0.89,  6.5, 0.0100, 0.000),
                 (0.620, 0.40, 0.200, 0.018, 0.82,  6.5, 0.0100, 0.000)),
}

# Match Chisa-7807's 60-deg joint cones so twintails can stream freely backward away from
# the ~50-deg forward-leaning torso during fast sprints instead of locking flat along the back.
TAIL_MAX_ANGLES = (56.0, 56.0, 56.0, 58.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0)

# Verified SponsorPose verticalInertia schema: exact keys {'rise', 'fall', 'maxFallSpeed'}.
# Omitted automatically for any chain using overCloth (AGENTS.md #3).
VERTICAL_INERTIA = {
    'Fringe':   dict(rise=0.38, fall=0.36, maxFallSpeed=8.8),
    'Side':     dict(rise=0.45, fall=0.43, maxFallSpeed=8.8),
    'Ribbon':   dict(rise=0.52, fall=0.46, maxFallSpeed=8.8),
    'TailStem': dict(rise=0.32, fall=0.30, maxFallSpeed=8.8),
}

IMMOBILE_VERTICAL = {
    'Fringe':   0.72,
    'Side':     0.74,
    'Ribbon':   0.64,
    'TailStem': 0.80,
    'Tail':     0.78,
}


def fitted_markers(model, base, floor_shift=0.0):
    """Project all PMX bone positions through the exact same bind transform as the mesh."""
    from .rig import bind
    n = len(model.bones)
    bt = np.zeros((n, 4), dtype=model.bone_ids.dtype)
    bt[:, 0] = np.arange(n)
    wt = np.zeros((n, 4), dtype=model.weights.dtype)
    wt[:, 0] = 1.0
    bp = np.array([b.pos for b in model.bones], dtype=np.float32)
    proxy = replace(
        model,
        pos=np.vstack((model.pos, bp)),
        norm=np.vstack((model.norm, np.tile([0.0, 0.0, 1.0], (n, 1)).astype(np.float32))),
        bone_ids=np.vstack((model.bone_ids, bt)),
        weights=np.vstack((model.weights, wt)),
    )
    x, norm, w = bind(proxy, base, floor_shift=floor_shift)
    return x[:-n], norm[:-n], w[:-n], x[-n:]


def _idle(phase, amp=(0.65, 0.14, 0.92), lag=0.18, scale=(0.14, 1.0)):
    return dict(
        swayAmp=[float(x) for x in amp],
        swayHz=[0.31, 0.193, 0.247],
        swayPhase=[float(phase), float(phase + 0.62), float(phase + 1.32)],
        waveLag=float(lag),
        nodeScale=[float(scale[0]), float(scale[1])],
        moveFade=[0.10, 1.48],
        moveMin=0.04,
    )


class PeachPhysics:
    def __init__(self, src, model, extra, base, markers, target):
        self.source = src
        self.N = [dict(b, scale=[1.0, 1.0, 1.0]) for b in target]
        self.index = {n['name']: i for i, n in enumerate(self.N)}
        self.world = world_matrices(self.N)
        self.model = model
        self.bm = {b.name: i for i, b in enumerate(model.bones)}
        self.m = markers
        self.base = [n['Name'] for n in base]
        for n in base:
            err = np.linalg.norm(self.world[n['Name']][:3, 3] - n['p'])
            assert err < 1e-4, f'{n["Name"]} mismatch {err}'
        self.assign = {}
        self.chains = []
        self.colliders = []
        self.slack_links = []
        self.dress_bones = {}
        self.setup_colliders()
        self.make_chains()
        self.make_dress_bones()
        for name in ('PeachMeshCarrier', 'PeachHead', 'PeachRegistration'):
            parent = 'Master' if name == 'PeachMeshCarrier' else 'Spine2'
            self.add(name, parent, self.world[parent][:3, 3])

    def add(self, name, parent, pos):
        assert name not in self.index, f'Duplicate bone {name}'
        a = self.world[parent]
        local = a[:3, :3].T @ (np.asarray(pos, float) - a[:3, 3])
        self.index[name] = len(self.N)
        self.N.append(dict(
            name=name, parent=self.index[parent],
            translation=local.tolist(),
            rotation=quat(a[:3, :3].T),
            scale=[1.0, 1.0, 1.0],
        ))
        mat = np.eye(4)
        mat[:3, 3] = pos
        self.world[name] = mat

    def capsule(self, name, bone, p1, p2, r):
        a = self.world[bone]
        p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
        pos = a[:3, :3].T @ ((p1 + p2) * 0.5 - a[:3, 3])
        v = a[:3, :3].T @ (p2 - p1)
        h = float(np.linalg.norm(v))
        q = Rotation.align_vectors(unit(v), [0, 1, 0])[0].as_quat().tolist() if h > 1e-6 else [0.0, 0.0, 0.0, 1.0]
        self.colliders.append(dict(
            name=name, bone=bone, shapeType=int(h > 1e-6),
            position=pos.tolist(), rotation=q, radius=float(r),
            height=float(h + 2.0 * r) if h > 1e-6 else 0.0,
            insideBounds=False, bonesAsSpheres=False,
        ))
        return name

    def plane(self, name, bone, center, normal):
        frame = self.world[bone]
        inv = frame[:3, :3].T
        axis = inv @ np.asarray(normal, float)
        q = Rotation.align_vectors(unit(axis), [0, 1, 0])[0].as_quat().tolist()
        self.colliders.append(dict(
            name=name, bone=bone, shapeType=2,
            position=(inv @ (np.asarray(center, float) - frame[:3, 3])).tolist(),
            rotation=q, radius=0.0, height=0.0,
            insideBounds=False, bonesAsSpheres=False,
        ))
        return name

    def setup_colliders(self):
        hw = self.world['Head'][:3, 3]
        s2 = self.world['Spine2'][:3, 3]
        s1 = self.world['Spine1'][:3, 3]
        pe = self.world['Pelvis'][:3, 3]
        nk = self.world['Neck'][:3, 3]

        self.head = [
            self.capsule('Scalp', 'Head', hw + [0.0, 0.040, 0.024], hw + [0.0, 0.095, 0.024], 0.060),
            self.capsule('FaceCore', 'Head', hw + [0.0, 0.005, 0.008], hw + [0.0, 0.052, 0.008], 0.048),
        ]
        # Brow tangent plane keeps center bangs (B..E) out of eyes while leaving side temples untouched.
        self.brow_plane = [
            self.plane('BrowPlane', 'Head', hw + [0.0, 0.060, -0.025], [0.0, 0.0, -1.0]),
        ]
        self.torso = [
            self.capsule('NeckBase', 'Neck', nk + [0.0, -0.015, 0.028], nk + [0.0, 0.050, 0.025], 0.036),
            self.capsule('Shoulders', 'Spine2', s2 + [-0.090, 0.145, 0.055], s2 + [0.090, 0.145, 0.055], 0.046),
            self.capsule('UpperBack', 'Spine2', s2 + [-0.078, 0.065, 0.053], s2 + [0.078, 0.065, 0.053], 0.072),
            self.capsule('Ribs', 'Spine2', s2 + [-0.058, 0.005, 0.044], s2 + [0.058, 0.005, 0.044], 0.074),
            self.capsule('Waist', 'Spine1', s1 + [0.0, -0.035, 0.031], s1 + [0.0, 0.055, 0.031], 0.074),
            self.capsule('Hip', 'Pelvis', pe + [-0.058, -0.012, 0.030], pe + [0.058, -0.012, 0.030], 0.088),
        ]
        # Torso-height curved back shield (top cap at y~1.38 instead of behind the head!) +
        # gentle one-sided BackDrape plane keep hair cleanly out of the back on stops/turns
        # WITHOUT blasting TailStem/Tail upward or backward at idle (Round 4 anti-gravity fix).
        self.tail_back = [
            self.capsule('NeckHair', 'Neck', nk + [0.0, -0.015, 0.036], nk + [0.0, 0.055, 0.036], 0.058),
            self.capsule('BackShoulders', 'Spine2', s2 + [-0.100, 0.145, 0.058], s2 + [0.100, 0.145, 0.058], 0.064),
            self.capsule('BackBarrel', 'Spine2', s2 + [0.0, -0.34, -0.170], np.array([0.0, 1.38, s2[2] - 0.170]), 0.295),
            self.plane('BackDrape', 'Spine2', [0.0, 1.423, 0.114], [0.0, 0.02, 1.0]),
        ]
        # Front collar + left gingham-cup guard sized so Side_L_Lock rests naturally without upward lift.
        self.front_guard = [
            self.plane('FrontDrape', 'Spine2', s2 + [0.0, 0.145, 0.036], [0.0, 0.25, -1.0]),
            self.capsule('LChest', 'Spine2', [0.042, 1.304, -0.042], [0.068, 1.340, -0.042], 0.056),
        ]
        self.legs = []
        self.arms = []
        self.arms_hair = []
        for side in ('L', 'R'):
            th = self.world[f'{side}_Thigh'][:3, 3]
            ca = self.world[f'{side}_Calf'][:3, 3]
            ft = self.world[f'{side}_Foot'][:3, 3]
            # Sized to real Peach thigh mesh P95 + subtle rear glute shift (restLimits == 0 at radius=0.017).
            self.legs.append(self.capsule(f'{side}Leg0', f'{side}_Thigh',
                                          th + 0.05 * (ca - th) + [0.0, 0.0, 0.0060],
                                          th + 0.30 * (ca - th) + [0.0, 0.0, 0.0060], 0.082))
            self.legs.append(self.capsule(f'{side}Leg1', f'{side}_Thigh',
                                          th + 0.30 * (ca - th) + [0.0, 0.0, 0.0036],
                                          th + 0.58 * (ca - th) + [0.0, 0.0, 0.0036], 0.081))
            self.legs.append(self.capsule(f'{side}Leg2', f'{side}_Thigh',
                                          th + 0.58 * (ca - th),
                                          th + 0.88 * (ca - th), 0.063))
            self.legs.append(self.capsule(f'{side}Calf', f'{side}_Calf', ca + 0.04 * (ft - ca), ca + 0.85 * (ft - ca), 0.039))

            ua = self.world[f'{side}_UpperArm'][:3, 3]
            fa = self.world[f'{side}_Forearm'][:3, 3]
            ha = self.world[f'{side}_Hand'][:3, 3]
            f2 = self.world[f'{side}_Finger2'][:3, 3]
            self.arms.append(self.capsule(f'{side}UpperArm', f'{side}_UpperArm', ua + 0.06 * (fa - ua), ua + 0.88 * (fa - ua), 0.029))
            self.arms.append(self.capsule(f'{side}Forearm', f'{side}_Forearm', fa + 0.06 * (ha - fa), fa + 0.88 * (ha - fa), 0.025))
            self.arms.append(self.capsule(f'{side}Palm', f'{side}_Hand', ha, f2, 0.026))
            # Smooth upper-arm shield (t=0.12..0.94, shifted forward -10 mm) avoids shoulder-top
            # upward blasting at idle and keeps elbow whip-turns smooth.
            pad_ua = 0.006 if side == 'R' else 0.0
            self.arms_hair.append(self.capsule(f'{side}UpperArmHair', f'{side}_UpperArm',
                                               ua + 0.12 * (fa - ua) + [0.0, 0.0, -0.010],
                                               ua + 0.94 * (fa - ua) + [0.0, 0.0, -0.010], 0.068 + pad_ua))

        # Section colliders for continuous skirt cloth (derived directly from Dress ring).
        self.skirt_sections = []
        y_top = float(np.mean([self.m[i][1] for n, i in self.bm.items() if n.startswith('Dress_0_')]))
        y_bot = float(np.mean([self.m[i][1] for n, i in self.bm.items() if n.startswith('Dress_4_')]))
        for k in range(6):
            t = k / 5.0
            y = y_top - t * (y_top - y_bot) * 1.15
            bone = 'Spine1' if k < 2 else 'Pelvis'
            w_half = 0.034 + 0.030 * t
            z_off = 0.015 + 0.008 * t
            r = 0.060 + 0.014 * t
            self.skirt_sections.append(
                self.capsule(f'Section{k}', bone, [-w_half, y, z_off], [w_half, y, z_off], r)
            )

    def _add_chain(self, category, label, pmx_indices, parent_bone, colliders=(), alpha=1.0,
                   rest_drape_weights=None, gravity_align=0.55, over_cloth=False, phase=0.0):
        indices = list(pmx_indices)
        prefix = f'Peach_{category}_{label}'
        ps = np.array([self.m[i] for i in indices], dtype=np.float64)
        if len(ps) >= 2:
            tip = ps[-1] + (ps[-1] - ps[-2]) * 0.78
        else:
            tip = ps[-1] + np.array([0.0, -0.05, 0.02])
        vs = np.diff(np.vstack((ps, tip)), axis=0)
        names = [f'{prefix}_{j:02d}' for j in range(len(ps))]
        nodes = []
        root_cfg, tip_cfg = np.asarray(CURVES[category], dtype=np.float64)
        for j, (idx, pos, v, name) in enumerate(zip(indices, ps, vs, names)):
            self.add(name, parent_bone if j == 0 else names[j - 1], pos)
            self.assign[idx] = [(name, float(alpha))]
            t = j / max(1, len(ps) - 1)
            p_cur, sp_cur, st_cur, g_cur, imm_cur, ang_cur, r_cur, w_cur = root_cfg + (tip_cfg - root_cfg) * t
            a = TAIL_MAX_ANGLES[j] if category == 'Tail' else round(float(ang_cur), 3)
            ax, ay = chain_axes(v)
            nodes.append(dict(
                bone=name, child=names[j + 1] if j + 1 < len(ps) else None,
                vector=v.tolist(), pull=float(p_cur), spring=float(sp_cur),
                stiffness=float(st_cur), gravity=float(g_cur), gravityFalloff=0.0,
                immobile=float(imm_cur), radiusBegin=float(r_cur), radiusEnd=float(r_cur),
                maxAngle=[float(a), float(a)], limitAxisX=ax, limitAxisY=ay,
                maxStretch=0.0, maxSquish=0.0, stretchMotion=0.0,
                boneRatio=float(t), transformRatio=float(t), wind=float(w_cur),
            ))

        iters = 4 if category in ('Tail', 'TailStem') else 5 if category == 'Side' else 3
        chain = dict(
            name=prefix, version=1, integrationType=1, immobileType=1,
            collisionIterations=iters, isAnimated=False, limitType=1,
            colliders=list(colliders), nodes=nodes,
        )
        if over_cloth:
            # Learned from Lily AGENTS.md #3: when overCloth is enabled, keep
            # fixedStepContact=False and omit verticalInertia.
            chain['overCloth'] = dict(
                cloth='peach-skirt', margin=0.008, depth=0.22, reach=0.40,
                maxPush=0.028, borderPad=0.001, midSample=True, edgeMargin=0.006,
                pushVel=0.01, displayMaxPush=0.022,
            )
            chain['outwardSoft'] = 0.4
            chain['fixedStepContact'] = False
            chain['contactVelScale'] = 0.22
            chain['immobileVertical'] = IMMOBILE_VERTICAL[category]
        elif category in VERTICAL_INERTIA:
            chain['fixedStepContact'] = True
            chain['contactVelScale'] = 0.22
            chain['immobileVertical'] = IMMOBILE_VERTICAL[category]
            chain['verticalInertia'] = dict(VERTICAL_INERTIA[category])

        if category == 'Tail':
            chain['runResponse'] = dict(
                startSpeed=0.95, fullSpeed=4.00, horizontalFollow=0.20,
                spring=0.45, lateralAngleScale=1.0, windScale=2.00,
            )
            chain['windPhase'] = float(phase)
            chain['windNodePhase'] = -0.115
            chain['idleMotion'] = _idle(phase, amp=(0.86, 0.16, 1.18), lag=0.185, scale=(0.14, 1.0))
        elif category == 'TailStem':
            chain['runResponse'] = dict(
                startSpeed=1.00, fullSpeed=4.20, horizontalFollow=0.38,
                spring=0.46, lateralAngleScale=1.0, windScale=1.50,
            )
            chain['windPhase'] = float(phase)
            chain['windNodePhase'] = -0.105
            chain['idleMotion'] = _idle(phase, amp=(0.56, 0.12, 0.78), lag=0.15, scale=(0.16, 1.0))
        elif category == 'Side':
            chain['runResponse'] = dict(
                startSpeed=1.05, fullSpeed=4.30, horizontalFollow=0.38,
                spring=0.46, lateralAngleScale=1.0, windScale=1.35,
            )
            chain['windPhase'] = float(phase)
            chain['windNodePhase'] = -0.10
            chain['idleMotion'] = _idle(phase, amp=(0.72, 0.14, 0.98), lag=0.165, scale=(0.16, 1.0))
        elif category == 'Ribbon':
            chain['runResponse'] = dict(
                startSpeed=1.10, fullSpeed=4.60, horizontalFollow=0.52,
                spring=0.52, lateralAngleScale=1.0, windScale=0.76,
            )
            chain['windPhase'] = float(phase)
            chain['windNodePhase'] = -0.10
            chain['idleMotion'] = _idle(phase, amp=(0.72, 0.14, 0.98), lag=0.165, scale=(0.16, 1.0))
        elif category == 'Fringe':
            chain['runResponse'] = dict(
                startSpeed=1.15, fullSpeed=4.65, horizontalFollow=0.58,
                spring=0.52, lateralAngleScale=1.0, windScale=0.68,
            )
            chain['windPhase'] = float(phase)
            chain['windNodePhase'] = -0.09
            chain['idleMotion'] = _idle(phase, amp=(0.48, 0.10, 0.68), lag=0.14, scale=(0.18, 1.0))

        if rest_drape_weights is not None:
            assert len(rest_drape_weights) == len(nodes)
            drape = dict(
                bone='Spine2',
                weights=[float(w) for w in rest_drape_weights],
                gravityAlignment=float(gravity_align),
                bindRotationOffsets=[[0.0, 0.0, 0.0, 1.0] for _ in nodes],
            )
            if category in ('Tail', 'TailStem'):
                drape['localChildren'] = 1.0
                drape['alignMax'] = 30.0
            chain['restDrape'] = drape
        self.chains.append(chain)
        return prefix, names

    def _trace(self, root_name):
        chain = [self.bm[root_name]]
        while True:
            kids = [j for j, b in enumerate(self.model.bones) if b.parent == chain[-1]]
            if len(kids) == 1:
                chain.append(kids[0])
            else:
                break
        return chain

    def make_chains(self):
        # 1. Bangs (FHair_A..G). BrowPlane applies strictly to center brow bangs (B..E).
        for idx_l, letter in enumerate(('A', 'B', 'C', 'D', 'E', 'F')):
            ids = self._trace(f'FHair_{letter}_01')
            cols = self.head + (self.brow_plane if letter in ('B', 'C', 'D', 'E') else [])
            self._add_chain('Fringe', f'F_{letter}', ids, 'Head', cols, alpha=0.88, phase=0.5 * idx_l)
        self.assign[self.bm['FHair_G_01']] = [('Head', 0.0)]
        for k, sub in enumerate(('FHair_G_02', 'FHair_G_05')):
            ids = self._trace(sub)
            self._add_chain('Fringe', sub, ids, 'Head', self.head, alpha=0.90, phase=3.1 + 0.6 * k)

        # 2. Long left side-lock draped over front shoulder.
        sh_ids = self._trace('SHair_001')
        w_sh = np.linspace(0.18, 0.85, len(sh_ids)).tolist()
        self._add_chain('Side', 'L_Lock', sh_ids, 'Head', self.head + self.torso + self.front_guard + self.arms[:2],
                        alpha=0.95, rest_drape_weights=w_sh, phase=1.4)

        # 3. Right hair ribbon bow tails (4 playful dangling strands).
        for k, sub in enumerate(('HairBand_01', 'HairBand_03', 'HairBand_05', 'HairBand_08')):
            ids = self._trace(sub)
            self._add_chain('Ribbon', f'HB_{k + 1}', ids, 'Head', self.head + self.torso[:2], alpha=0.92, phase=2.0 + 0.7 * k)

        # 4. Iconic twin-tails (upper stem 01..06 holding hair-tie metal + 3 silky 10-bone strands A/B/C).
        # TailStem excludes UpperArmHair so hair-ties rest naturally against nape/shoulders without lift;
        # each Tail side only checks its own arm shield plus torso BackBarrel/BackDrape.
        stem_cols = ['NeckHair', 'BackShoulders', 'BackBarrel']
        for s_i, (side, jp_s) in enumerate((('R', '右'), ('L', '左'))):
            stem_ids = [self.bm[f'{jp_s}Tail_{k:02d}'] for k in range(1, 7)]
            w_stem = np.linspace(0.35, 0.92, len(stem_ids)).tolist()
            _, stem_names = self._add_chain('TailStem', f'{side}_Stem', stem_ids, 'Head',
                                            stem_cols, alpha=0.96,
                                            rest_drape_weights=w_stem, gravity_align=0.85,
                                            phase=0.8 + s_i * math.pi)
            tail_cols = ['Scalp', 'NeckHair', 'BackShoulders', 'BackBarrel', 'BackDrape', f'{side}UpperArmHair']
            strand_prefixes = []
            for l_i, letter in enumerate(('A', 'B', 'C')):
                ids = [self.bm[f'{jp_s}Tail_{letter}_{k:02d}'] for k in range(1, 11)]
                w_tail = [1.0] * len(ids)
                pref, _ = self._add_chain('Tail', f'{side}_{letter}', ids, stem_names[-1],
                                          tail_cols, alpha=0.97, rest_drape_weights=w_tail,
                                          gravity_align=0.85, over_cloth=True,
                                          phase=0.8 + s_i * math.pi + 0.35 * l_i)
                strand_prefixes.append(pref)
            # Relaxed slackLinks keep wisps silky and cohesive without turning tails into a rigid plank.
            self.slack_links.append(dict(
                chains=strand_prefixes,
                startNode=0,
                minRatio=0.78,
                maxRatio=1.22,
                strength=0.45,
                iterations=2,
                velBlend=0.24,
                relativeVel=True,
            ))

        # 5. Subtle chest physics.
        for s_i, side in enumerate(('L', 'R')):
            ids = [self.bm[f'Bone_Chest001_{side}'], self.bm[f'Bone_Chest002_{side}']]
            self._add_chain('Chest', side, ids, 'Spine2', (), alpha=0.72, phase=0.4 * s_i)

    def make_dress_bones(self):
        """Create 140 display bones directly under Spine for the continuous NROC v2 skirt cloth."""
        self.dress_rows = (1, 3, 5, 7, 9)
        self.dress_cols = 28
        raw = np.full((11, self.dress_cols, 3), np.nan, dtype=np.float64)
        for nm, idx in self.bm.items():
            if nm.startswith('Dress_'):
                _, r, c = nm.split('_')
                raw[int(r), int(c)] = self.m[idx]
        for c in range(self.dress_cols):
            valid = np.flatnonzero(np.isfinite(raw[:, c, 0]))
            assert len(valid) >= 2
            for r in range(11):
                if not np.isfinite(raw[r, c, 0]):
                    r0, r1 = valid[-2], valid[-1]
                    step = raw[r1, c] - raw[r0, c]
                    raw[r, c] = raw[r1, c] + step * (r - r1) / max(1, r1 - r0)
        self.dress_grid = raw

        for r in self.dress_rows:
            for c in range(self.dress_cols):
                name = f'Peach_Skirt_{r:02d}_{c:02d}'
                self.add(name, 'Spine', raw[r, c])
                self.dress_bones[(r, c)] = name

        for r in range(11):
            for c in range(self.dress_cols):
                nm = f'Dress_{r}_{c}'
                if nm not in self.bm:
                    continue
                idx = self.bm[nm]
                if r == 0:
                    self.assign[idx] = [(self.dress_bones[(self.dress_rows[0], c)], 0.35)]
                    continue
                t = float(np.interp(r, self.dress_rows, range(len(self.dress_rows))))
                j = min(len(self.dress_rows) - 1, int(t))
                f = t - j
                w = min(0.96, 0.36 + 0.14 * r)
                links = [(self.dress_bones[(self.dress_rows[j], c)], float(w * (1.0 - f)))]
                if f > 1e-6 and j + 1 < len(self.dress_rows):
                    links.append((self.dress_bones[(self.dress_rows[j + 1], c)], float(w * f)))
                self.assign[idx] = links

    def order(self, ids):
        used = set(self.base)
        for i in ids:
            for label, _ in self.assign.get(int(i), []):
                if label in self.base:
                    continue
                k = self.index[label]
                while k >= 0 and self.N[k]['name'] not in used:
                    used.add(self.N[k]['name'])
                    k = self.N[k]['parent']
        order = self.base + [b['name'] for b in self.N if b['name'] in used and b['name'] not in self.base]
        assert len(order) <= 255, ('8-bit FLVER palette overflow', len(order))
        return order + [b['name'] for b in self.N if b['name'] not in used], len(order)

    def weights(self, vertices, basew, order, size):
        n = len(vertices)
        out = np.zeros((n, size), dtype=np.float32)
        b = self.model.bone_ids[vertices]
        w = self.model.weights[vertices]
        names = {name: i for i, name in enumerate(order)}
        matrix = np.zeros((len(self.model.bones) + 1, 2, 2), dtype=np.float32)
        for i, links in self.assign.items():
            for k, (name, value) in enumerate(links):
                if name in names and names[name] < size and value > 0:
                    matrix[i, k] = (names[name], value)
        for j in range(4):
            for k in range(2):
                link = matrix[b[:, j], k]
                np.add.at(out, (np.arange(n), link[:, 0].astype(int)), link[:, 1] * w[:, j])
        rem = np.clip(1.0 - out.sum(1, keepdims=True), 0.0, 1.0)
        out[:, :56] = basew[vertices] * rem
        assert np.allclose(out.sum(1), 1.0, atol=1e-4)
        return out

    def profile(self, orders, slot=SLOT):
        unique = []
        for k in ('bd', 'hd', 'am', 'lg'):
            if orders[k] not in unique:
                unique.append(orders[k])
        parents = []
        for names in unique:
            mapping = {self.index[name]: j for j, name in enumerate(names)}
            parents.append([mapping.get(self.N[self.index[name]]['parent'], -1) for name in names])
            assert all(-1 <= j < i for i, j in enumerate(parents[-1]))
        return dict(
            schema='EldenNR.PoseRetarget.Profile.v1',
            name=f'Peach-{slot}',
            source=self.source,
            target=self.N,
            skinIds=[1720001 + slot - 7900 + 100 * i for i in range(10)],
            partBoneOrders=unique,
            partBoneParents=parents,
            skinBlendDrivers=[],
            secondaryMotion=dict(
                engine='native-physbone-v1',
                schema='EldenNR.NativePhysBone.v1',
                sourceScale=1.0,
                originJumpContinuity=10.0,
                chains=self.chains,
                colliders=self.colliders,
                constraints=[],
                cloth=[],
                slackLinks=self.slack_links,
            ),
            nativeAxesOutput=True,
            facial=dict(
                enabled=True,
                profileAsset='expressions/peach-morph.bin',
                eventAsset='expressions/events.tsv',
                hotkey='Ctrl+Shift+F4',
            ),
            bodyShape=dict(shoulder=0.0, arm=3.0),
            secondaryInputPartOrder=0,
        )
