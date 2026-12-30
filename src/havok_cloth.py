"""Build Lily's real Havok hk_2018.1.0-r1 pure bone-driven cloth specification.

Matches the minimal proven 4-operator topology of bd_m_7271 (per docs/运行时物理实现.md §7.5):
  ObjectSpaceSkinPN -> MoveParticles -> Simulate -> SimpleMeshBoneDeform
with 4 constraint sets (CompressibleLink, StretchLink, LocalRange, BendStiffness),
no t=4/t=5 display buffers, zeroed CLM2, and model-space collidables via collidableTransformMap.

Per-inch physical grading:
  Every particle receives a continuous mobility coordinate u in [0, 1] combining:
    - true geodesic / arc-length fraction t_arc from its pinned anchor (NOT raw row index)
    - proximity to core body colliders prox = exp(-max(0, d_body) / d0)
  Every link receives anisotropic compression ratio, compression stiffness, and stretch
  stiffness classified by its rest orientation vs local fiber/hang direction (warp / weft / shear),
  plus smooth u-grading from structured root/body-hugging fabric to supple free hem/tip.
  Every interior bend hinge receives curvature-aware, direction-aware stiffness based on its
  rest dihedral angle and alignment with the fiber axis (holds curved dome/pleat/arch silhouettes
  near the body while letting flat free tails form soft S-waves without curling into stiff bars).

World bind axes (metres): +X character left, +Y up, +Z back.
"""
from __future__ import annotations

import heapq
import json
import math
from pathlib import Path
import numpy as np
from secondary import world_matrices
import veil_cloth


def _unit(v, fallback=(1.0, 0.0, 0.0)) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else np.asarray(fallback, dtype=float)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * float(np.clip(t, 0.0, 1.0))


def _dist_to_collider(p: np.ndarray, c: dict) -> float:
    a = np.asarray(c["a"], dtype=float)
    b = np.asarray(c["b"], dtype=float)
    ra = float(c["radiusA"])
    rb = float(c["radiusB"])
    if c["type"] == "sphere":
        return float(np.linalg.norm(p - a)) - ra
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-10:
        return float(np.linalg.norm(p - a)) - max(ra, rb)
    t = float(np.clip(((p - a) @ ab) / denom, 0.0, 1.0))
    closest = a + t * ab
    r = ra + t * (rb - ra) if c["type"] == "tapered" else ra
    return float(np.linalg.norm(p - closest)) - r


def _make_capsule(name: str, bone_idx: int, a, b, ra: float, rb: float | None = None) -> dict:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if rb is None or abs(rb - ra) < 1e-4:
        return dict(name=name, type="capsule", bone=int(bone_idx),
                    a=a.round(6).tolist(), b=b.round(6).tolist(),
                    radiusA=round(float(ra), 5), radiusB=round(float(ra), 5))
    return dict(name=name, type="tapered", bone=int(bone_idx),
                a=a.round(6).tolist(), b=b.round(6).tolist(),
                radiusA=round(float(ra), 5), radiusB=round(float(rb), 5))


def _make_sphere(name: str, bone_idx: int, center, r: float) -> dict:
    c = np.asarray(center, dtype=float)
    return dict(name=name, type="sphere", bone=int(bone_idx),
                a=c.round(6).tolist(), b=c.round(6).tolist(),
                radiusA=round(float(r), 5), radiusB=round(float(r), 5))


def _build_body_colliders(ids: dict[str, int], world: dict[str, np.ndarray]) -> dict[str, dict]:
    """Create Lily-fitted tapered capsules & spheres in bind space (+X left, +Y up, +Z back)."""
    cols: dict[str, dict] = {}
    cols["HeadCore"] = _make_sphere("Lily_Col_HeadCore", ids["Head"], [0.0, 1.600, 0.042], 0.072)
    cols["Scalp"] = _make_sphere("Lily_Col_Scalp", ids["Head"], [0.0, 1.655, 0.042], 0.072)
    cols["ForeheadGuard"] = _make_sphere("Lily_Col_Forehead", ids["Head"], [0.0, 1.652, 0.015], 0.056)
    cols["FaceGuard"] = _make_sphere("Lily_Col_Face", ids["Head"], [0.0, 1.592, 0.008], 0.048)
    cols["ChinGuard"] = _make_sphere("Lily_Col_Chin", ids["Head"], [0.0, 1.525, 0.015], 0.040)
    cols["Neck"] = _make_capsule("Lily_Col_Neck", ids["Neck"], [0.0, 1.430, 0.054], [0.0, 1.520, 0.052], 0.040, 0.038)
    # Torso tapered capsules (strictly fitted to Lily's slim silhouette).
    cols["ChestUpper"] = _make_capsule("Lily_Col_ChestUpper", ids["Spine2"], [0.0, 1.320, 0.012], [0.0, 1.425, 0.042], 0.082, 0.068)
    cols["ChestMid"] = _make_capsule("Lily_Col_ChestMid", ids["Spine2"], [0.0, 1.240, 0.010], [0.0, 1.345, 0.018], 0.070, 0.080)
    cols["Waist"] = _make_capsule("Lily_Col_Waist", ids["Spine1"], [0.0, 1.125, 0.022], [0.0, 1.240, 0.012], 0.066, 0.070)
    cols["Pelvis"] = _make_capsule("Lily_Col_Pelvis", ids["Pelvis"], [0.0, 0.990, 0.036], [0.0, 1.120, 0.028], 0.086, 0.066)
    # Shoulder pads (route front braid over left shoulder & veil clear shoulders).
    cols["ShoulderL"] = _make_capsule("Lily_Col_ShoulderL", ids["Spine2"], [0.055, 1.410, 0.038], [0.130, 1.390, 0.034], 0.034, 0.030)
    cols["ShoulderR"] = _make_capsule("Lily_Col_ShoulderR", ids["Spine2"], [-0.055, 1.410, 0.038], [-0.130, 1.390, 0.034], 0.034, 0.030)
    cols["FrontChestGuard"] = _make_sphere("Lily_Col_FrontChest", ids["Spine2"], [0.0, 1.310, -0.020], 0.068)
    cols["FrontLeftGuard"] = _make_capsule("Lily_Col_FrontLeft", ids["Spine2"], [0.068, 1.150, 0.016], [0.068, 1.360, 0.025], 0.080, 0.066)
    cols["BraidHipL"] = _make_capsule("Lily_Col_BraidHipL", ids["Pelvis"], [0.095, 0.880, 0.012], [0.082, 1.140, 0.012], 0.098, 0.078)
    # Directional skirt flare shields (so Sash rides outside front pleats, Train & BraidR stay behind back).
    cols["FrontSkirtGuard"] = _make_capsule("Lily_Col_FrontSkirt", ids["Pelvis"], [0.0, 0.880, -0.055], [0.0, 1.070, -0.020], 0.095, 0.068)
    # Matches outer pleated skirt contour so front sashes drape cleanly over pleats without clipping or floating.
    cols["FrontSashGuard"] = _make_capsule("Lily_Col_FrontSash", ids["Pelvis"], [0.0, 0.870, -0.058], [0.0, 1.150, -0.022], 0.118, 0.078)
    cols["BackSkirtGuard"] = _make_capsule("Lily_Col_BackSkirt", ids["Pelvis"], [0.0, 0.860, 0.092], [0.0, 1.095, 0.052], 0.084, 0.058)
    cols["BackUpperGuard"] = _make_capsule("Lily_Col_BackUpper", ids["Spine2"], [0.0, 1.180, 0.042], [0.0, 1.430, 0.062], 0.056, 0.042)
    for side in ("L", "R"):
        ua = world[f"{side}_UpperArm"][:3, 3]
        fa = world[f"{side}_Forearm"][:3, 3]
        ha = world[f"{side}_Hand"][:3, 3]
        f2 = world[f"{side}_Finger2"][:3, 3]
        th = world[f"{side}_Thigh"][:3, 3]
        ca = world[f"{side}_Calf"][:3, 3]
        ft = world[f"{side}_Foot"][:3, 3]
        cols[f"{side}_UpperArm"] = _make_capsule(
            f"Lily_Col_{side}_UpperArm", ids[f"{side}_UpperArm"],
            ua + 0.05 * (fa - ua), ua + 0.90 * (fa - ua), 0.028, 0.024)
        cols[f"{side}_UpperArmVeil"] = _make_capsule(
            f"Lily_Col_{side}_UpperArmVeil", ids[f"{side}_UpperArm"],
            ua + 0.05 * (fa - ua), ua + 0.92 * (fa - ua), 0.054, 0.046)
        cols[f"{side}_Forearm"] = _make_capsule(
            f"Lily_Col_{side}_Forearm", ids[f"{side}_Forearm"],
            fa + 0.05 * (ha - fa), fa + 0.90 * (ha - fa), 0.026, 0.022)
        cols[f"{side}_ForearmSleeve"] = _make_capsule(
            f"Lily_Col_{side}_ForearmSleeve", ids[f"{side}_Forearm"],
            fa + 0.04 * (ha - fa), fa + 0.94 * (ha - fa), 0.028, 0.023)
        cols[f"{side}_ForearmVeil"] = _make_capsule(
            f"Lily_Col_{side}_ForearmVeil", ids[f"{side}_Forearm"],
            fa + 0.05 * (ha - fa), fa + 0.92 * (ha - fa), 0.044, 0.040)
        cols[f"{side}_Hand"] = _make_capsule(
            f"Lily_Col_{side}_Hand", ids[f"{side}_Hand"],
            ha, f2, 0.030, 0.024)
        # Fitted hand collider inside bell-sleeve cuffs (matches real wrist/palm radius without kicking cuff off).
        cols[f"{side}_HandSleeve"] = _make_capsule(
            f"Lily_Col_{side}_HandSleeve", ids[f"{side}_Hand"],
            ha, f2, 0.022, 0.020)
        cols[f"{side}_Thigh"] = _make_capsule(
            f"Lily_Col_{side}_Thigh", ids[f"{side}_Thigh"],
            th + 0.06 * (ca - th), th + 0.94 * (ca - th), 0.068, 0.052)
        cols[f"{side}_Calf"] = _make_capsule(
            f"Lily_Col_{side}_Calf", ids[f"{side}_Calf"],
            ca + 0.06 * (ft - ca), ca + 0.90 * (ft - ca), 0.046, 0.034)
        cols[f"{side}_ThighSkirt"] = _make_capsule(
            f"Lily_Col_{side}_ThighSkirt", ids[f"{side}_Thigh"],
            th + 0.06 * (ca - th), th + 0.94 * (ca - th), 0.062, 0.048)
        # Outer-layer thigh colliders keep Sash & Train strictly outside Skirt when legs stride.
        cols[f"{side}_ThighSash"] = _make_capsule(
            f"Lily_Col_{side}_ThighSash", ids[f"{side}_Thigh"],
            th + 0.06 * (ca - th), th + 0.94 * (ca - th), 0.086, 0.068)
        cols[f"{side}_ThighTrain"] = _make_capsule(
            f"Lily_Col_{side}_ThighTrain", ids[f"{side}_Thigh"],
            th + 0.06 * (ca - th), th + 0.94 * (ca - th), 0.105, 0.086)
        cols[f"{side}_CalfSkirt"] = _make_capsule(
            f"Lily_Col_{side}_CalfSkirt", ids[f"{side}_Calf"],
            ca + 0.06 * (ft - ca), ca + 0.88 * (ft - ca), 0.046, 0.035)
        cols[f"{side}_PalmSkirt"] = _make_capsule(
            f"Lily_Col_{side}_PalmSkirt", ids[f"{side}_Hand"],
            ha, f2, 0.032, 0.026)
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        cols[f"VeilYoke{side}"] = _make_capsule(
            f"Lily_Col_VeilYoke{side}", ids["Spine2"],
            [0.153 * sgn, 1.446, 0.084], [0.224 * sgn, 1.302, 0.151], 0.030, 0.028)
        cols[f"VeilWing{side}"] = _make_capsule(
            f"Lily_Col_VeilWing{side}", ids["Spine2"],
            [0.211 * sgn, 1.298, 0.138], [0.286 * sgn, 1.030, 0.175], 0.038, 0.034)
    return cols


def _geodesic_t(
    positions: np.ndarray,
    triangles: list[list[int]],
    fixed: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (normalized t_arc in [0,1], raw geodesic dist, nearest fixed particle idx)."""
    n_p = len(positions)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_p)]
    seen = set()
    for a, b, c in triangles:
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            if key in seen:
                continue
            seen.add(key)
            w = float(np.linalg.norm(positions[v] - positions[u]))
            adj[u].append((v, w))
            adj[v].append((u, w))
    dist = np.full(n_p, float("inf"), dtype=float)
    nearest = np.full(n_p, -1, dtype=int)
    pq: list[tuple[float, int]] = []
    for f in fixed:
        fi = int(f)
        dist[fi] = 0.0
        nearest[fi] = fi
        heapq.heappush(pq, (0.0, fi))
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u] + 1e-12:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                nearest[v] = nearest[u]
                heapq.heappush(pq, (nd, v))
    finite = np.where(np.isfinite(dist), dist, 0.0)
    mx = float(finite.max())
    t_arc = finite / mx if mx > 1e-6 else np.zeros(n_p, dtype=float)
    return t_arc, finite, nearest


def _build_tether_links(
    pos: np.ndarray,
    fixed_set: set[int],
    nearest_fixed: np.ndarray,
    *,
    stiffness: float = 0.96,
) -> list[dict]:
    """Emit exactly one unidirectional fixed->dyn StretchLink tether per dynamic particle.

    Matches shipped Nightreign assets (bd_m_5050 BD_mantle/BD_hairveil/BD_sleeve) and working
    4-op mod bd_m_7271 (Cape/Skirt/Tabard) 1:1: fixA==dynCount, fixB==0, bothDyn==0,
    restLength == exact Euclidean distance(fixed, dyn). Edge-to-edge constraints live solely
    in CompressibleLink so StretchLink never over-constrains or turns ribbons into stiff rods.
    """
    links: list[dict] = []
    for i in range(len(pos)):
        if i in fixed_set:
            continue
        f_i = int(nearest_fixed[i])
        if f_i < 0 or f_i == i or f_i not in fixed_set:
            continue
        euclid = float(np.linalg.norm(pos[i] - pos[f_i]))
        if euclid < 1e-4:
            continue
        links.append(dict(
            a=f_i, b=int(i),
            restLength=round(euclid, 6),
            compressionRatio=1.0,
            stiffness=round(float(stiffness), 5),
        ))
    return links


def _body_proximity(positions: np.ndarray, body_cols: list[dict], d0: float = 0.065) -> tuple[np.ndarray, np.ndarray]:
    """Return (min_dist_to_body, prox=exp(-max(0,d)/d0)) for each particle."""
    n_p = len(positions)
    if not body_cols:
        return np.full(n_p, 1.0), np.zeros(n_p)
    dists = np.empty(n_p, dtype=float)
    for i, p in enumerate(positions):
        dists[i] = min(_dist_to_collider(p, c) for c in body_cols)
    prox = np.exp(-np.maximum(0.0, dists) / max(1e-3, d0))
    return dists, prox


def _mobility_field(
    positions: np.ndarray,
    t_arc: np.ndarray,
    fixed_set: set[int],
    body_cols: list[dict],
    d0: float = 0.065,
    alpha_arc: float = 0.68,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth per-particle mobility u in [0, 1] and body proximity prox in [0, 1]."""
    _, prox = _body_proximity(positions, body_cols, d0=d0)
    u = np.clip(alpha_arc * t_arc + (1.0 - alpha_arc) * (1.0 - prox), 0.0, 1.0)
    # Anchor stays strictly 0; fade body-proximity softly over the first ~12% of arc length.
    ramp = np.clip(t_arc / 0.14, 0.0, 1.0)
    u = u * np.sqrt(ramp)
    for i in fixed_set:
        u[i] = 0.0
    return u, prox


def _compute_normals(positions: np.ndarray, triangles: list[list[int]]) -> np.ndarray:
    norms = np.zeros_like(positions, dtype=float)
    for a, b, c in triangles:
        e1 = positions[b] - positions[a]
        e2 = positions[c] - positions[a]
        n = np.cross(e1, e2)
        norms[a] += n
        norms[b] += n
        norms[c] += n
    out = np.empty_like(norms)
    for i, n in enumerate(norms):
        out[i] = _unit(n, (0.0, 0.0, 1.0))
    return out


def _ensure_outward_winding(positions: np.ndarray, triangles: list[list[int]], ref_dir_fn) -> list[list[int]]:
    """Flip all triangles consistently if average dot(tri_normal, outward_dir) < 0."""
    score = 0.0
    for a, b, c in triangles:
        ctr = (positions[a] + positions[b] + positions[c]) / 3.0
        n = np.cross(positions[b] - positions[a], positions[c] - positions[a])
        score += float(np.dot(n, ref_dir_fn(ctr)))
    if score < 0.0:
        return [[a, c, b] for a, b, c in triangles]
    return triangles


def _build_bend_links_graded(
    positions: np.ndarray,
    triangles: list[list[int]],
    fixed_set: set[int],
    u_field: np.ndarray,
    fiber_dirs: np.ndarray,
    masses: list[float] | np.ndarray,
    *,
    bend_along_root: float,
    bend_along_tip: float,
    bend_cross_root: float,
    bend_cross_tip: float,
    curvature_gain: float = 0.45,
    curvature_ref_deg: float = 28.0,
    max_bend_k: float = 0.65,
) -> list[dict]:
    """Build per-hinge mass-scaled, curvature-aware & direction-aware BendStiffness links.

    Shipped Nightreign Havok hk_2018.1.0-r1 assets (bd_m_5000/5050/5060) store stiffness scaled
    by particle mass (e.g. BD_mantle: m=0.105, k_bend=0.014; BD_fronthair_out: m=0.625, k_bend=0.030;
    BD_OuterSkirt: k_bend=0.058; BD_skirt01: k_bend=0.63). So arguments here are dimensionless
    k_bend values multiplied by avg hinge particle mass before writing to HKX.
    """
    edge_map: dict[tuple[int, int], list[int]] = {}
    for a, b, c in triangles:
        for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
            key = (u, v) if u < v else (v, u)
            edge_map.setdefault(key, []).append(opp)
    links = []
    ref_rad = math.radians(max(4.0, curvature_ref_deg))
    for (c, d), opps in edge_map.items():
        if len(opps) != 2:
            continue
        a, b = opps
        if a == b:
            continue
        if a in fixed_set and b in fixed_set and c in fixed_set and d in fixed_set:
            continue
        pA, pB, pC, pD = positions[a], positions[b], positions[c], positions[d]
        edge_dir = _unit(pD - pC, (0.0, 1.0, 0.0))
        fib = _unit(fiber_dirs[c] + fiber_dirs[d], (0.0, -1.0, 0.0))
        align_cross = abs(float(np.dot(edge_dir, fib))) ** 1.5
        n1 = _unit(np.cross(pA - pC, pD - pC), (0.0, 0.0, 1.0))
        n2 = _unit(np.cross(pD - pC, pB - pC), (0.0, 0.0, 1.0))
        dihedral = math.acos(float(np.clip(np.dot(n1, n2), -1.0, 1.0)))
        curv_fac = min(1.0, dihedral / ref_rad)
        u_mid = 0.5 * (float(u_field[c]) + float(u_field[d]))
        s_along = _lerp(bend_along_root, bend_along_tip, u_mid ** 0.78)
        s_cross = _lerp(bend_cross_root, bend_cross_tip, u_mid ** 0.78)
        base_k = _lerp(s_along, s_cross, align_cross)
        boost = 1.0 + curvature_gain * curv_fac * _lerp(1.0, 0.25, u_mid)
        k_eff = float(np.clip(base_k * boost, 0.004, max_bend_k))
        m_avg = 0.25 * (float(masses[a]) + float(masses[b]) + float(masses[c]) + float(masses[d]))
        stiff = max(0.0002, k_eff * m_avg)
        links.append(dict(a=int(a), b=int(b), c=int(c), d=int(d), stiffness=round(stiff, 6)))
    return links


def _collision_masks(
    positions: np.ndarray,
    radii: np.ndarray,
    fixed_set: set[int],
    colliders: list[dict],
    per_particle_filter=None,
    clearance_tol: float = 0.0015,
    stats: dict | None = None,
) -> list[int]:
    """Compute per-particle bitmask; exclude colliders already penetrated at rest."""
    masks = []
    cleared = 0
    for i, p in enumerate(positions):
        if i in fixed_set:
            masks.append(0)
            continue
        m = 0
        r = float(radii[i])
        for k, col in enumerate(colliders):
            if per_particle_filter is not None and not per_particle_filter(i, p, col):
                continue
            d = _dist_to_collider(p, col)
            if d < r + clearance_tol:
                cleared += 1
                continue
            m |= (1 << k)
        masks.append(m)
    if stats is not None:
        stats["restPenetrationsCleared"] = stats.get("restPenetrationsCleared", 0) + cleared
    return masks


def _finalize_cloth(
    *,
    name: str,
    positions: list[np.ndarray] | np.ndarray,
    triangles: list[list[int]],
    fixed: list[int],
    skin: list[dict],
    colliders: list[dict],
    bone_outputs: list[dict],
    gravity=(0.0, -9.81, 0.0),
    damping: float = 0.968,
    substeps: int = 2,
    iterations: int = 4,
    masses: list[float] | np.ndarray,
    radii: list[float] | np.ndarray,
    frictions: list[float] | np.ndarray,
    comp_links: list[dict],
    stretch_links: list[dict],
    local_ranges: list[dict],
    bend_links: list[dict],
    per_particle_filter=None,
    transfer_translation: bool = False,
    stats: dict | None = None,
) -> dict:
    pos = np.asarray(positions, dtype=float)
    n_p = len(pos)
    fixed_sorted = sorted(set(int(x) for x in fixed))
    fixed_set = set(fixed_sorted)
    normals = _compute_normals(pos, triangles)
    rad_arr = np.asarray(radii, dtype=float)
    mass_arr = np.asarray(masses, dtype=float)
    fric_arr = np.asarray(frictions, dtype=float)
    assert len(rad_arr) == n_p and len(mass_arr) == n_p and len(fric_arr) == n_p
    masks = _collision_masks(pos, rad_arr, fixed_set, colliders, per_particle_filter=per_particle_filter, stats=stats)
    return dict(
        name=name,
        gravity=[float(x) for x in gravity],
        globalDampingPerSecond=float(damping),
        subSteps=int(substeps),
        solveIterations=int(iterations),
        transferTranslation=bool(transfer_translation),
        transferMinSpeed=0.5,
        transferMaxSpeed=8.0,
        transferMinBlend=0.0,
        transferMaxBlend=0.45,
        adaptConstraintStiffness=True,
        positions=np.round(pos, 6).tolist(),
        normals=np.round(normals, 6).tolist(),
        masses=np.round(mass_arr, 5).tolist(),
        radii=np.round(rad_arr, 5).tolist(),
        frictions=np.round(fric_arr, 4).tolist(),
        fixedParticles=fixed_sorted,
        skinVertices=skin,
        triangles=[[int(a), int(b), int(c)] for a, b, c in triangles],
        collisionMasks=masks,
        colliders=colliders,
        compressibleLinks=comp_links,
        stretchLinks=stretch_links,
        localRanges=local_ranges,
        bendLinks=bend_links,
        boneOutputs=bone_outputs,
    )


def _add_link(lst: list[dict], pos: np.ndarray, a: int, b: int, ratio: float, stiffness: float, seen: set):
    if a == b:
        return
    key = (a, b) if a < b else (b, a)
    if key in seen:
        return
    rest = float(np.linalg.norm(pos[b] - pos[a]))
    if rest < 1e-4:
        return
    seen.add(key)
    lst.append(dict(a=int(a), b=int(b), restLength=round(rest, 6),
                    compressionRatio=round(float(ratio), 4), stiffness=round(float(stiffness), 5)))


def _build_grid_cloth(
    *,
    name: str,
    grid_pos: np.ndarray,          # shape (R, C, 3)
    closed: bool,
    bone_grid: list[list[str]],    # shape (R-1, C) matching rows 1..R-1
    ids: dict[str, int],
    skin_fn,                       # (r, c, pos) -> {bones: [...], weights: [...]}
    colliders: list[dict],
    body_cols: list[dict],
    outward_ref_fn,                # (tri_center) -> outward vector
    gravity=(0.0, -9.81, 0.0),
    damping: float = 0.972,
    substeps: int = 2,
    iterations: int = 4,
    mass_root: float = 0.16,
    mass_tip: float = 0.12,
    radius_root: float = 0.006,
    radius_tip: float = 0.011,
    friction_root: float = 0.28,
    friction_tip: float = 0.14,
    d0: float = 0.075,
    alpha_arc: float = 0.65,
    warp_comp_root: float = 0.46,
    warp_comp_tip: float = 0.18,
    warp_ratio_root: float = 0.90,
    warp_ratio_tip: float = 0.78,
    weft_comp_root: float = 0.54,
    weft_comp_tip: float = 0.22,
    weft_ratio_root: float = 0.92,
    weft_ratio_tip: float = 0.82,
    shear_comp_root: float = 0.26,
    shear_comp_tip: float = 0.09,
    shear_ratio_root: float = 0.86,
    shear_ratio_tip: float = 0.72,
    warp_stretch: float = 1.0,
    weft_stretch: float = 0.96,
    shear_stretch: float = 0.88,
    bend_along_root: float = 0.085,
    bend_along_tip: float = 0.028,
    bend_cross_root: float = 0.175,
    bend_cross_tip: float = 0.070,
    curvature_gain: float = 0.55,
    curvature_ref_deg: float = 26.0,
    range_root: float = 0.008,
    range_tip: float = 0.30,
    range_power: float = 1.65,
    min_normal_root: float = -0.008,
    min_normal_tip: float = -0.095,
    lra_slack: float = 1.08,
    lra_stiff: float = 0.90,
    apply_normal: bool = True,
    max_normal_fn=None,
    per_particle_filter=None,
    stats: dict | None = None,
) -> dict:
    R, C, _ = grid_pos.shape
    positions = grid_pos.reshape(-1, 3)
    idx = lambda r, c: r * C + (c % C)
    tris = []
    cols_loop = C if closed else C - 1
    for r in range(R - 1):
        for c in range(cols_loop):
            a, b = idx(r, c), idx(r, c + 1)
            d, e = idx(r + 1, c), idx(r + 1, c + 1)
            if (r + c) % 2 == 0:
                tris.extend([[a, b, d], [d, b, e]])
            else:
                tris.extend([[a, b, e], [a, e, d]])
    tris = _ensure_outward_winding(positions, tris, outward_ref_fn)

    fixed = [idx(0, c) for c in range(C)]
    fixed_set = set(fixed)
    t_arc, geo_dist, nearest_fixed = _geodesic_t(positions, tris, fixed)
    u_field, _prox = _mobility_field(positions, t_arc, fixed_set, body_cols, d0=d0, alpha_arc=alpha_arc)

    # Local fiber tangent = downward along each column (r -> r+1).
    fiber_dirs = np.zeros_like(positions)
    for r in range(R):
        r0 = max(0, r - 1)
        r1 = min(R - 1, r + 1)
        for c in range(C):
            fiber_dirs[idx(r, c)] = _unit(grid_pos[r1, c] - grid_pos[r0, c], (0.0, -1.0, 0.0))

    skin = []
    masses, radii, frictions = [], [], []
    for r in range(R):
        for c in range(C):
            p = idx(r, c)
            u = float(u_field[p])
            skin.append(skin_fn(r, c, grid_pos[r, c]))
            masses.append(_lerp(mass_root, mass_tip, u))
            radii.append(_lerp(radius_root, radius_tip, u))
            frictions.append(_lerp(friction_root, friction_tip, u))

    comp = []
    seen_c = set()
    m_avg = lambda a, b: 0.5 * (float(masses[a]) + float(masses[b]))
    for r in range(R):
        for c in range(C):
            u_i = idx(r, c)
            # Weft (circumferential / across width): holds pleats, dome, cuff width.
            if closed or c + 1 < C:
                v_i = idx(r, c + 1)
                if not (u_i in fixed_set and v_i in fixed_set):
                    um = 0.5 * (float(u_field[u_i]) + float(u_field[v_i]))
                    _add_link(comp, positions, u_i, v_i,
                              _lerp(weft_ratio_root, weft_ratio_tip, um),
                              max(0.001, _lerp(weft_comp_root, weft_comp_tip, um) * m_avg(u_i, v_i)), seen_c)
            # Warp (longitudinal): resists taffy elongation without StretchLink over-constraint.
            if r + 1 < R:
                v_i = idx(r + 1, c)
                um = 0.5 * (float(u_field[u_i]) + float(u_field[v_i]))
                _add_link(comp, positions, u_i, v_i,
                          _lerp(warp_ratio_root, warp_ratio_tip, um),
                          max(0.001, _lerp(warp_comp_root, warp_comp_tip, um) * m_avg(u_i, v_i)), seen_c)
                # Shear diagonals: softer inside compression zone, holds panel silhouette cleanly.
                for dc in (1, -1):
                    if not closed and (c + dc < 0 or c + dc >= C):
                        continue
                    d_i = idx(r + 1, c + dc)
                    umd = 0.5 * (float(u_field[u_i]) + float(u_field[d_i]))
                    _add_link(comp, positions, u_i, d_i,
                              _lerp(shear_ratio_root, shear_ratio_tip, umd),
                              max(0.001, _lerp(shear_comp_root, shear_comp_tip, umd) * m_avg(u_i, d_i)), seen_c)

    stretch = _build_tether_links(positions, fixed_set, nearest_fixed, stiffness=lra_stiff)

    bend_links = _build_bend_links_graded(
        positions, tris, fixed_set, u_field, fiber_dirs, masses,
        bend_along_root=bend_along_root, bend_along_tip=bend_along_tip,
        bend_cross_root=bend_cross_root, bend_cross_tip=bend_cross_tip,
        curvature_gain=curvature_gain, curvature_ref_deg=curvature_ref_deg,
    )

    local_ranges = []
    for r in range(1, R):
        for c in range(C):
            p = idx(r, c)
            u = float(u_field[p])
            max_d = range_root + (range_tip - range_root) * (u ** range_power)
            min_n = _lerp(min_normal_root, min_normal_tip, u ** 1.35)
            max_n = float(max_normal_fn(r, c, grid_pos[r, c], u)) if max_normal_fn is not None else 1e9
            local_ranges.append(dict(
                particle=p,
                refVertex=p,
                maxDistance=round(float(max_d), 5),
                applyNormal=bool(apply_normal),
                minNormal=round(float(min_n), 5),
                maxNormal=round(max_n, 5) if max_n < 1e8 else 1e9,
                stiffness=1.0,
            ))

    tri_for_vert: dict[int, int] = {}
    for ti, tri in enumerate(tris):
        for v in tri:
            tri_for_vert.setdefault(v, ti)
    bone_outputs = [
        dict(bone=ids[bone_grid[r - 1][c]], triangle=tri_for_vert[idx(r, c)])
        for r in range(1, R) for c in range(C)
    ]

    return _finalize_cloth(
        name=name,
        positions=positions,
        triangles=tris,
        fixed=fixed,
        skin=skin,
        colliders=colliders,
        bone_outputs=bone_outputs,
        gravity=gravity,
        damping=damping,
        substeps=substeps,
        iterations=iterations,
        masses=masses,
        radii=radii,
        frictions=frictions,
        comp_links=comp,
        stretch_links=stretch,
        local_ranges=local_ranges,
        bend_links=bend_links,
        per_particle_filter=per_particle_filter,
        stats=stats,
    )


def _build_strands_cloth(
    *,
    name: str,
    strands: list[dict],
    ids: dict[str, int],
    world: dict[str, np.ndarray],
    colliders: list[dict],
    body_cols: list[dict],
    gravity=(0.0, -9.81, 0.0),
    damping: float = 0.965,
    substeps: int = 2,
    iterations: int = 3,
    mass_root: float = 0.16,
    mass_tip: float = 0.12,
    friction_root: float = 0.30,
    friction_tip: float = 0.18,
    d0: float = 0.055,
    alpha_arc: float = 0.72,
    warp_comp_root: float = 0.52,
    warp_comp_tip: float = 0.22,
    warp_ratio_root: float = 0.92,
    warp_ratio_tip: float = 0.80,
    width_comp_root: float = 0.58,
    width_comp_tip: float = 0.36,
    shear_comp_root: float = 0.26,
    shear_comp_tip: float = 0.10,
    warp_stretch: float = 1.0,
    width_stretch: float = 0.95,
    shear_stretch: float = 0.84,
    bend_along_root: float = 0.14,
    bend_along_tip: float = 0.04,
    bend_cross_root: float = 0.20,
    bend_cross_tip: float = 0.08,
    range_power: float = 1.55,
    lra_slack: float = 1.08,
    lra_stiff: float = 0.90,
    apply_normal: bool = False,
    min_normal_root: float = -0.004,
    min_normal_tip: float = -0.020,
    per_particle_filter=None,
    stats: dict | None = None,
) -> dict:
    """Pack one or more 1D bone chains as graded, anisotropic 2-column Havok ribbon strips."""
    positions: list[np.ndarray] = []
    tris: list[list[int]] = []
    fixed: list[int] = []
    skin: list[dict] = []
    masses: list[float] = []
    radii: list[float] = []
    frictions: list[float] = []
    u_vals: list[float] = []
    fiber_list: list[np.ndarray] = []
    comp: list[dict] = []
    stretch: list[dict] = []
    local_ranges: list[dict] = []
    bone_outputs: list[dict] = []
    seen_c, seen_s = set(), set()

    for st in strands:
        bnames: list[str] = st["bones"]
        parent_bone: str = st["parent"]
        drape_bone: str | None = st.get("drapeBone")
        drape_weights: list[float] | None = st.get("drapeWeights")
        st_skin_fn = st.get("skinFn")
        half_w: float = float(st.get("width", 0.014))
        rad_root: float = float(st.get("radiusRoot", 0.006))
        rad_tip: float = float(st.get("radiusTip", rad_root))
        range_root: float = float(st.get("rangeRoot", 0.006))
        range_tip: float = float(st.get("rangeTip", 0.12))
        st_power: float = float(st.get("rangePower", range_power))
        st_apply_normal: bool = bool(st.get("applyNormal", apply_normal))
        st_min_root: float = float(st.get("minNormalRoot", st.get("minNormal", min_normal_root)))
        st_min_tip: float = float(st.get("minNormalTip", st.get("minNormal", min_normal_tip)))
        st_wcomp_r: float = float(st.get("warpCompRoot", warp_comp_root))
        st_wcomp_t: float = float(st.get("warpCompTip", warp_comp_tip))
        st_wid_r: float = float(st.get("widthCompRoot", width_comp_root))
        st_wid_t: float = float(st.get("widthCompTip", width_comp_tip))
        st_mass_r: float = float(st.get("massRoot", mass_root))
        st_mass_t: float = float(st.get("massTip", mass_tip))
        outward_dir = st.get("outwardDir")
        side_hint = np.asarray(st.get("sideHint", outward_dir if outward_dir is not None else [0.0, 0.0, 1.0]), dtype=float)
        tip_dir = st.get("tipOffset")

        pts = [world[bn][:3, 3].copy() for bn in bnames]
        if len(pts) >= 2:
            ext = (pts[-1] - pts[-2]) * 0.78
            if np.linalg.norm(ext) < 0.025:
                ext = _unit(ext, (0.0, -1.0, 0.0)) * 0.035
            pts.append(pts[-1] + ext)
        else:
            off = np.asarray(tip_dir if tip_dir is not None else [0.0, -0.045, 0.0], dtype=float)
            pts.append(pts[0] + off)

        overall = _unit(pts[-1] - pts[0], (0.0, -1.0, 0.0))
        side = np.cross(overall, side_hint)
        if np.linalg.norm(side) < 1e-3:
            side = np.cross(overall, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(side) < 1e-3:
            side = np.cross(overall, np.array([0.0, 0.0, 1.0]))
        side = _unit(side, (1.0, 0.0, 0.0))

        flip_winding = False
        if outward_dir is not None:
            out_u = _unit(outward_dir, (0.0, 0.0, -1.0))
            n_test = np.cross(-2.0 * side * half_w, pts[1] - pts[0])
            if float(np.dot(n_test, out_u)) < 0.0:
                flip_winding = True

        # Per-strand cumulative arc length (handles uneven joint spacing accurately).
        seg_s = [0.0]
        for r in range(1, len(pts)):
            seg_s.append(seg_s[-1] + float(np.linalg.norm(pts[r] - pts[r - 1])))
        total_s = max(1e-4, seg_s[-1])
        pts_arr = np.asarray(pts, dtype=float)
        _, prox_row = _body_proximity(pts_arr, body_cols, d0=d0)

        base = len(positions)
        n_rows = len(pts)
        row_u = []
        for r, p in enumerate(pts):
            t = seg_s[r] / total_s
            if r == 0:
                u = 0.0
            else:
                ramp = min(1.0, t / 0.16)
                u = float(np.clip((alpha_arc * t + (1.0 - alpha_arc) * (1.0 - prox_row[r])) * math.sqrt(ramp), 0.0, 1.0))
            row_u.append(u)
            r0 = max(0, r - 1)
            r1 = min(n_rows - 1, r + 1)
            fdir = _unit(pts[r1] - pts[r0], overall)

            positions.append(p + side * half_w)
            positions.append(p - side * half_w)
            rr = _lerp(rad_root, rad_tip, u)
            mm = _lerp(st_mass_r, st_mass_t, u)
            ff = _lerp(friction_root, friction_tip, u)
            radii.extend([rr, rr])
            masses.extend([mm, mm])
            frictions.extend([ff, ff])
            u_vals.extend([u, u])
            fiber_list.extend([fdir, fdir])
            if r == 0:
                sv = dict(bones=[ids[parent_bone]], weights=[1.0])
                fixed.extend([base, base + 1])
            elif st_skin_fn is not None:
                sv = st_skin_fn(r, n_rows, p)
            elif drape_bone is not None and drape_weights is not None:
                dw = float(drape_weights[min(r - 1, len(drape_weights) - 1)])
                if dw <= 1e-4:
                    sv = dict(bones=[ids[parent_bone]], weights=[1.0])
                elif dw >= 1.0 - 1e-4:
                    sv = dict(bones=[ids[drape_bone]], weights=[1.0])
                else:
                    sv = dict(bones=[ids[parent_bone], ids[drape_bone]], weights=[round(1.0 - dw, 5), round(dw, 5)])
            else:
                sv = dict(bones=[ids[parent_bone]], weights=[1.0])
            skin.extend([sv, sv])

        pos_arr = np.asarray(positions, dtype=float)
        for r in range(n_rows - 1):
            l0, r0 = base + 2 * r, base + 2 * r + 1
            l1, r1 = base + 2 * (r + 1), base + 2 * (r + 1) + 1
            ti_a = len(tris)
            if flip_winding:
                tris.append([l0, l1, r0])
                tris.append([r0, l1, r1])
            else:
                tris.append([l0, r0, l1])
                tris.append([r0, r1, l1])
            bone_outputs.append(dict(bone=ids[bnames[r]], triangle=ti_a))

        for r in range(n_rows):
            l0, r0 = base + 2 * r, base + 2 * r + 1
            if r > 0:
                ur = row_u[r]
                ml = float(masses[l0])
                _add_link(comp, pos_arr, l0, r0, 0.88, max(0.001, _lerp(st_wid_r, st_wid_t, ur) * ml), seen_c)
            if r + 1 < n_rows:
                l1, r1 = base + 2 * (r + 1), base + 2 * (r + 1) + 1
                um = 0.5 * (row_u[r] + row_u[r + 1])
                mm = 0.5 * (float(masses[l0]) + float(masses[l1]))
                wc = max(0.001, _lerp(st_wcomp_r, st_wcomp_t, um) * mm)
                wr = _lerp(warp_ratio_root, warp_ratio_tip, um)
                sc = max(0.001, _lerp(shear_comp_root, shear_comp_tip, um) * mm)
                sr = _lerp(0.84, 0.68, um)
                _add_link(comp, pos_arr, l0, l1, wr, wc, seen_c)
                _add_link(comp, pos_arr, r0, r1, wr, wc, seen_c)
                _add_link(comp, pos_arr, l0, r1, sr, sc, seen_c)
                _add_link(comp, pos_arr, r0, l1, sr, sc, seen_c)

        for r in range(1, n_rows):
            u = row_u[r]
            max_d = range_root + (range_tip - range_root) * (u ** st_power)
            min_n = _lerp(st_min_root, st_min_tip, u ** 1.05)
            # Ensure positive outward minNormal stays strictly inside maxDistance sphere.
            if min_n > 0.0 and max_d < min_n + 0.025:
                max_d = min_n + 0.025
            for off in (0, 1):
                p_idx = base + 2 * r + off
                local_ranges.append(dict(
                    particle=p_idx,
                    refVertex=p_idx,
                    maxDistance=round(float(max_d), 5),
                    applyNormal=bool(st_apply_normal),
                    minNormal=round(float(min_n), 5),
                    maxNormal=1e9,
                    stiffness=1.0,
                ))

    pos_all = np.asarray(positions, dtype=float)
    u_arr = np.asarray(u_vals, dtype=float)
    fib_arr = np.asarray(fiber_list, dtype=float)
    fixed_set = set(fixed)
    _t_s, _geo_s, near_s = _geodesic_t(pos_all, tris, fixed)
    stretch = _build_tether_links(pos_all, fixed_set, near_s, stiffness=lra_stiff)
    bend_links = _build_bend_links_graded(
        pos_all, tris, fixed_set, u_arr, fib_arr, masses,
        bend_along_root=bend_along_root, bend_along_tip=bend_along_tip,
        bend_cross_root=bend_cross_root, bend_cross_tip=bend_cross_tip,
        curvature_gain=0.30, curvature_ref_deg=25.0,
    )

    return _finalize_cloth(
        name=name,
        positions=pos_all,
        triangles=tris,
        fixed=fixed,
        skin=skin,
        colliders=colliders,
        bone_outputs=bone_outputs,
        gravity=gravity,
        damping=damping,
        substeps=substeps,
        iterations=iterations,
        masses=masses,
        radii=radii,
        frictions=frictions,
        comp_links=comp,
        stretch_links=stretch,
        local_ranges=local_ranges,
        bend_links=bend_links,
        per_particle_filter=per_particle_filter,
        stats=stats,
    )


def _chain_bones(target: list[dict], prefix: str) -> list[str]:
    found = [n["name"] for n in target if n["name"].startswith(prefix + "_")]
    found.sort(key=lambda s: int(s.rsplit("_", 1)[1]))
    return found


def _chain_len(world: dict[str, np.ndarray], bnames: list[str]) -> float:
    return sum(float(np.linalg.norm(world[bnames[i + 1]][:3, 3] - world[bnames[i]][:3, 3]))
               for i in range(max(0, len(bnames) - 1)))


def _build_skirt(ids, world, cols, stats) -> dict:
    # Closed 20-col x 6-row pleated tube. Row 0 sits above row 00 pinned to Spine.
    rings = np.array([[world[f"Lily_Skirt_121_{c}_{r:02}"][:3, 3] for c in range(20)] for r in range(5)])
    top = rings[0] + 0.55 * (rings[0] - rings[1])
    grid = np.concatenate([top[None], rings], axis=0)
    bone_grid = [[f"Lily_Skirt_121_{c}_{r:02}" for c in range(20)] for r in range(5)]
    skirt_cols = [
        cols["Pelvis"], cols["Waist"],
        cols["L_ThighSkirt"], cols["R_ThighSkirt"],
        cols["L_CalfSkirt"], cols["R_CalfSkirt"],
        cols["L_UpperArm"], cols["R_UpperArm"],
        cols["L_Forearm"], cols["R_Forearm"],
        cols["L_PalmSkirt"], cols["R_PalmSkirt"],
    ]
    body_cols = [cols["Pelvis"], cols["Waist"], cols["L_Thigh"], cols["R_Thigh"]]
    axis_ctr = rings.mean(axis=(0, 1))

    def outward_fn(ctr):
        return np.array([ctr[0] - axis_ctr[0], 0.0, ctr[2] - axis_ctr[2]])

    def skin_fn(r, _c, p):
        if r == 0:
            return dict(bones=[ids["Spine"]], weights=[1.0])
        t = r / 5.0
        w_leg = min(0.30, 0.34 * (t ** 1.45))
        side = float(np.clip(0.5 + p[0] / 0.18, 0.0, 1.0))
        if side >= 0.5:
            return dict(bones=[ids["Spine"], ids["L_Thigh"]], weights=[round(1.0 - w_leg, 5), round(w_leg, 5)])
        return dict(bones=[ids["Spine"], ids["R_Thigh"]], weights=[round(1.0 - w_leg, 5), round(w_leg, 5)])

    def p_filter(_i, p, col):
        if "_L_Thigh" in col["name"] or "_L_Calf" in col["name"]:
            return p[0] > -0.045
        if "_R_Thigh" in col["name"] or "_R_Calf" in col["name"]:
            return p[0] < 0.045
        return True

    def max_n_fn(r, _c, p, _u):
        # Gently cap outward flare only directly behind Lily_Sash (front center) and in front of
        # Lily_Train (back center) so the ribbons never flicker or slice through the pleated skirt.
        # Outer left/right skirt panels keep full 1e9 billowing freedom!
        if r >= 1 and p[2] < -0.05 and abs(p[0]) < 0.12:
            return 0.0
        if r >= 1 and p[2] > 0.05 and abs(p[0]) < 0.16:
            return 0.0
        return 1e9

    return _build_grid_cloth(
        name="Lily_Skirt",
        grid_pos=grid,
        closed=True,
        bone_grid=bone_grid,
        ids=ids,
        skin_fn=skin_fn,
        colliders=skirt_cols,
        body_cols=body_cols,
        outward_ref_fn=outward_fn,
        # Pleated cotton/crepe dress: structured A-line loft matching vanilla BD_skirt01.
        gravity=(0.0, -8.8, 0.0),
        damping=0.97,
        substeps=2,
        iterations=2,
        mass_root=0.16,
        mass_tip=0.10,
        radius_root=0.005,
        radius_tip=0.011,
        friction_root=0.35,
        friction_tip=0.22,
        d0=0.075,
        alpha_arc=0.62,
        warp_comp_root=0.90,
        warp_comp_tip=0.70,
        warp_ratio_root=0.93,
        warp_ratio_tip=0.82,
        weft_comp_root=0.94,
        weft_comp_tip=0.78,
        weft_ratio_root=0.96,
        weft_ratio_tip=0.90,
        shear_comp_root=0.68,
        shear_comp_tip=0.46,
        shear_ratio_root=0.89,
        shear_ratio_tip=0.78,
        bend_along_root=0.28,
        bend_along_tip=0.072,
        bend_cross_root=0.56,
        bend_cross_tip=0.28,
        curvature_gain=0.42,
        curvature_ref_deg=26.0,
        range_root=0.008,
        range_tip=0.25,
        range_power=1.55,
        min_normal_root=-0.005,
        min_normal_tip=-0.026,
        lra_stiff=0.95,
        apply_normal=True,
        max_normal_fn=max_n_fn,
        per_particle_filter=p_filter,
        stats=stats,
    )


def _build_sleeve(side: str, pid: int, ids, world, cols, stats) -> dict:
    # Open 7-col x 6-row arched bell cuff draped around the forearm/hand.
    rings = np.array([[world[f"Lily_Sleeve_{pid}_{c}_{r:02}"][:3, 3] for c in range(7)] for r in range(5)])
    top = rings[0] + 0.50 * (rings[0] - rings[1])
    grid = np.concatenate([top[None], rings], axis=0)
    bone_grid = [[f"Lily_Sleeve_{pid}_{c}_{r:02}" for c in range(7)] for r in range(5)]
    fa = f"{side}_Forearm"
    ua = f"{side}_UpperArm"
    ha_sl = f"{side}_HandSleeve"
    p_fa = world[fa][:3, 3]
    p_ha = world[f"{side}_Hand"][:3, 3]
    arm_dir = p_ha - p_fa
    arm_d2 = float(arm_dir @ arm_dir)

    def outward_fn(ctr):
        t = float(np.clip(((ctr - p_fa) @ arm_dir) / arm_d2, -0.5, 1.8))
        return ctr - (p_fa + t * arm_dir)

    sl_cols = [cols["ChestUpper"], cols["Pelvis"],
               cols[ua], cols[f"{side}_ForearmSleeve"], cols[ha_sl]]
    body_cols = [cols[f"{side}_ForearmSleeve"], cols[ha_sl]]

    def skin_fn(_r, _c, _p):
        return dict(bones=[ids[fa]], weights=[1.0])

    return _build_grid_cloth(
        name=f"Lily_Sleeve_{side}",
        grid_pos=grid,
        closed=False,
        bone_grid=bone_grid,
        ids=ids,
        skin_fn=skin_fn,
        colliders=sl_cols,
        body_cols=body_cols,
        outward_ref_fn=outward_fn,
        # Light draped bell sleeve: full real-radius UpperArm/Forearm/Hand guards + higher contact
        # friction (0.55->0.42) & damping (0.97) prevent arm clipping without jitter.
        gravity=(0.0, -7.8, 0.0),
        damping=0.97,
        substeps=2,
        iterations=2,
        mass_root=0.14,
        mass_tip=0.08,
        radius_root=0.0055,
        radius_tip=0.012,
        friction_root=0.55,
        friction_tip=0.42,
        d0=0.060,
        alpha_arc=0.68,
        warp_comp_root=0.92,
        warp_comp_tip=0.70,
        warp_ratio_root=0.93,
        warp_ratio_tip=0.83,
        weft_comp_root=0.95,
        weft_comp_tip=0.80,
        weft_ratio_root=0.96,
        weft_ratio_tip=0.92,
        shear_comp_root=0.68,
        shear_comp_tip=0.46,
        shear_ratio_root=0.89,
        shear_ratio_tip=0.80,
        bend_along_root=0.21,
        bend_along_tip=0.058,
        bend_cross_root=0.48,
        bend_cross_tip=0.30,
        curvature_gain=0.35,
        curvature_ref_deg=28.0,
        range_root=0.008,
        range_tip=0.17,
        range_power=1.55,
        min_normal_root=-0.004,
        min_normal_tip=-0.010,
        lra_stiff=0.95,
        apply_normal=True,
        stats=stats,
    )


def _build_veil(ids, world, cols, stats) -> dict:
    # Exact forked continuous mesh from veil_cloth.surface(world): 297 verts, 480 tris.
    pos, tri, _centers, _basis, bindings, _tailrows = veil_cloth.surface(world)
    pos = np.asarray(pos, dtype=float)
    tris = [[int(a), int(b), int(c)] for a, b, c in tri]
    tris = _ensure_outward_winding(pos, tris, lambda _c: np.array([0.0, 0.0, 1.0]))
    fixed = list(range(veil_cloth.COLS))
    fixed_set = set(fixed)

    # Smooth geodesic distance from the skull clasp row and proximity to head/torso body capsules.
    t_arc, geo_dist, nearest_fixed = _geodesic_t(pos, tris, fixed)
    body_cols = [
        cols["HeadCore"], cols["Neck"],
        cols["ChestUpper"], cols["ChestMid"], cols["Waist"], cols["Pelvis"],
        cols["ShoulderL"], cols["ShoulderR"],
    ]
    u_field, _prox = _mobility_field(pos, t_arc, fixed_set, body_cols, d0=0.085, alpha_arc=0.72)

    # Estimate local fiber (hang) tangent from vertex normals projected away from horizontal X.
    fiber_dirs = np.zeros_like(pos)
    vert_nbrs: list[list[int]] = [[] for _ in range(len(pos))]
    for a, b, c in tris:
        for u_i, v_i in ((a, b), (b, c), (c, a)):
            vert_nbrs[u_i].append(v_i)
    for i, nbrs in enumerate(vert_nbrs):
        lower = [pos[j] - pos[i] for j in set(nbrs) if pos[j, 1] < pos[i, 1] - 0.004]
        upper = [pos[i] - pos[j] for j in set(nbrs) if pos[j, 1] > pos[i, 1] + 0.004]
        cand = lower + upper
        fiber_dirs[i] = _unit(np.mean(cand, axis=0) if cand else [0.0, -1.0, 0.0], (0.0, -1.0, 0.0))

    # Confine Head influence strictly to the crown/nape (0.15 m below clasp), then anchor
    # mid-veil to Spine2 and blend lower tails to Pelvis (matching vanilla BD_mantle &
    # bd_m_7271 Cape so rapid head/torso twists pull ONLY the top root and trail in a true arc).
    veil_head_span = 0.15
    y_top = float(pos[0, 1])
    skin = []
    masses, radii, frictions = [], [], []
    for i, p in enumerate(pos):
        if i in fixed_set:
            skin.append(dict(bones=[ids["Head"]], weights=[1.0]))
        elif p[1] > y_top - veil_head_span:
            h = float(np.clip((y_top - p[1]) / veil_head_span, 0.0, 1.0))
            s = h * h * (3.0 - 2.0 * h)
            if s <= 1e-4:
                skin.append(dict(bones=[ids["Head"]], weights=[1.0]))
            elif s >= 1.0 - 1e-4:
                skin.append(dict(bones=[ids["Spine2"]], weights=[1.0]))
            else:
                skin.append(dict(bones=[ids["Head"], ids["Spine2"]], weights=[round(1.0 - s, 5), round(s, 5)]))
        elif p[1] >= 1.28:
            skin.append(dict(bones=[ids["Spine2"]], weights=[1.0]))
        else:
            t = float(np.clip((1.28 - p[1]) / 0.43, 0.0, 1.0))
            s = t * t * (3.0 - 2.0 * t)
            if s <= 1e-4:
                skin.append(dict(bones=[ids["Spine2"]], weights=[1.0]))
            elif s >= 1.0 - 1e-4:
                skin.append(dict(bones=[ids["Pelvis"]], weights=[1.0]))
            else:
                skin.append(dict(bones=[ids["Spine2"], ids["Pelvis"]], weights=[round(1.0 - s, 5), round(s, 5)]))
        u = float(u_field[i])
        # Sheer silk chiffon: lighter trailing tails catch inertia & trail cleanly behind the root.
        masses.append(_lerp(0.14, 0.075, u ** 0.72))
        radii.append(_lerp(0.005, 0.011, u))
        frictions.append(_lerp(0.32, 0.22, u))

    # Clean non-overlapping collider set (drops VeilYoke/VeilWing/BackGuards that pinched rest veil).
    veil_cols = [
        cols["HeadCore"], cols["Neck"],
        cols["ChestUpper"], cols["Pelvis"],
        cols["L_UpperArmVeil"], cols["R_UpperArmVeil"],
        cols["L_ThighSkirt"], cols["R_ThighSkirt"],
    ]

    # Mesh edges belong strictly in CompressibleLink (matching bd_m_5050 BD_hairveil & bd_m_7271).
    # StretchLink uses ONLY 1:1 fixed->dyn Euclidean tethers below!
    comp = []
    seen_c = set()
    for a, b, c in tris:
        for u_i, v_i in ((a, b), (b, c), (c, a)):
            if u_i in fixed_set and v_i in fixed_set:
                continue
            edge_dir = _unit(pos[v_i] - pos[u_i], (0.0, -1.0, 0.0))
            fib = _unit(fiber_dirs[u_i] + fiber_dirs[v_i], (0.0, -1.0, 0.0))
            align_warp = abs(float(np.dot(edge_dir, fib)))
            um = 0.5 * (float(u_field[u_i]) + float(u_field[v_i]))
            m_uv = 0.5 * (float(masses[u_i]) + float(masses[v_i]))
            if align_warp >= 0.78:
                c_r = _lerp(0.95, 0.88, um)
                c_s = max(0.001, _lerp(0.94, 0.80, um) * m_uv)
            elif align_warp <= 0.35:
                # Weft stays wide, open & un-curled (keeps both sheer tails flared apart).
                c_r = _lerp(0.97, 0.94, um)
                c_s = max(0.001, _lerp(0.97, 0.88, um) * m_uv)
            else:
                c_r = _lerp(0.93, 0.85, um)
                c_s = max(0.001, _lerp(0.78, 0.60, um) * m_uv)
            _add_link(comp, pos, u_i, v_i, c_r, c_s, seen_c)

    stretch = _build_tether_links(pos, fixed_set, nearest_fixed, stiffness=0.95)

    # Match reference A-line wing flare (莉莉动作物理演示.mp4): firmer tip bend holds both lace wings parted.
    bend_links = _build_bend_links_graded(
        pos, tris, fixed_set, u_field, fiber_dirs, masses,
        bend_along_root=0.28, bend_along_tip=0.145,
        bend_cross_root=0.56, bend_cross_tip=0.40,
        curvature_gain=0.48, curvature_ref_deg=26.0,
    )

    # Tight upper/mid envelope keeps fork & lower pink lace wings cleanly separated at rest,
    # while leaving 0.37 m tip sweep for sprints, jumps and Waterfowl arcs.
    local_ranges = []
    for i in range(len(pos)):
        if i in fixed_set:
            continue
        u = float(u_field[i])
        max_d = 0.008 + 0.36 * (u ** 1.95)
        min_n = _lerp(-0.003, -0.012, u ** 1.60)
        local_ranges.append(dict(
            particle=i,
            refVertex=i,
            maxDistance=round(float(max_d), 5),
            applyNormal=True,
            minNormal=round(float(min_n), 5),
            maxNormal=1e9,
            stiffness=1.0,
        ))

    tri_for_vert: dict[int, int] = {}
    for ti, t in enumerate(tris):
        for v in t:
            tri_for_vert.setdefault(v, ti)
    bone_outputs = [
        dict(bone=ids[bname], triangle=tri_for_vert[int(vert)])
        for bname, vert in sorted(bindings.items(), key=lambda kv: ids[kv[0]])
        if bname != "Lily_Veil_771_3_00"
    ]

    def p_filter(_i, p, col):
        if "_L_Thigh" in col["name"] or "_L_Calf" in col["name"]:
            return p[0] > -0.06
        if "_R_Thigh" in col["name"] or "_R_Calf" in col["name"]:
            return p[0] < 0.06
        return True

    return _finalize_cloth(
        name="Lily_Veil",
        positions=pos,
        triangles=tris,
        fixed=fixed,
        skin=skin,
        colliders=veil_cols,
        bone_outputs=bone_outputs,
        # Airy buoyant sheer chiffon gravity (-1.6) holds the A-line wing flare from the demo video.
        gravity=(0.0, -1.6, 0.0),
        damping=0.965,
        substeps=2,
        iterations=2,
        masses=masses,
        radii=radii,
        frictions=frictions,
        comp_links=comp,
        stretch_links=stretch,
        local_ranges=local_ranges,
        bend_links=bend_links,
        per_particle_filter=p_filter,
        stats=stats,
    )


def _build_lily_cloth_datas(target: list[dict], ids: dict[str, int], world: dict[str, np.ndarray]) -> tuple[dict[str, list[dict]], dict]:
    cols = _build_body_colliders(ids, world)
    stats: dict = {"restPenetrationsCleared": 0}

    cd_skirt = _build_skirt(ids, world, cols, stats)
    cd_sleeve_l = _build_sleeve("L", 547, ids, world, cols, stats)
    cd_sleeve_r = _build_sleeve("R", 659, ids, world, cols, stats)
    cd_veil = _build_veil(ids, world, cols, stats)

    # Match Lily_Skirt's Spine + L/R_Thigh motion blend so back/front ribbons track the skirt
    # during idle lean, jogging, and sprinting without slicing through pleats!
    def _skirt_matched_skin(r, n_rows, p, *, root_bone: str = "Spine"):
        t = r / max(1, n_rows - 1)
        w_leg = min(0.30, 0.34 * (t ** 1.45))
        if p[0] >= 0.0:
            return dict(bones=[ids[root_bone], ids["L_Thigh"]], weights=[round(1.0 - w_leg, 5), round(w_leg, 5)])
        return dict(bones=[ids[root_bone], ids["R_Thigh"]], weights=[round(1.0 - w_leg, 5), round(w_leg, 5)])

    # Back Train (0.61 m satin streamers behind skirt): natural Newtonian drape (minNormal <= 0,
    # zero invisible force-field kink!) while ThighTrain & Skirt center maxNormal=0 reduce flicker.
    cd_train = _build_strands_cloth(
        name="Lily_Train",
        strands=[
            dict(bones=_chain_bones(target, "Lily_Train_361"), parent="Spine", width=0.018,
                 skinFn=lambda r, nr, p: _skirt_matched_skin(r, nr, p, root_bone="Spine"),
                 radiusRoot=0.006, radiusTip=0.012, rangeRoot=0.008, rangeTip=0.26,
                 minNormalRoot=0.0, minNormalTip=-0.006,
                 outwardDir=[0.0, 0.0, 1.0], sideHint=[0.0, 0.0, 1.0]),
            dict(bones=_chain_bones(target, "Lily_Train_374"), parent="Spine", width=0.018,
                 skinFn=lambda r, nr, p: _skirt_matched_skin(r, nr, p, root_bone="Spine"),
                 radiusRoot=0.006, radiusTip=0.012, rangeRoot=0.008, rangeTip=0.26,
                 minNormalRoot=0.0, minNormalTip=-0.006,
                 outwardDir=[0.0, 0.0, 1.0], sideHint=[0.0, 0.0, 1.0]),
        ],
        ids=ids, world=world,
        colliders=[cols["Pelvis"], cols["BackSkirtGuard"],
                   cols["L_ThighTrain"], cols["R_ThighTrain"]],
        body_cols=[cols["Pelvis"], cols["BackSkirtGuard"]],
        gravity=(0.0, -6.5, 0.0), damping=0.965, substeps=2, iterations=2,
        mass_root=0.14, mass_tip=0.09, friction_root=0.32, friction_tip=0.22,
        d0=0.065, alpha_arc=0.72,
        warp_comp_root=0.92, warp_comp_tip=0.74, width_comp_root=0.92, width_comp_tip=0.78,
        shear_comp_root=0.68, shear_comp_tip=0.48,
        bend_along_root=0.20, bend_along_tip=0.065, bend_cross_root=0.28, bend_cross_tip=0.12,
        range_power=1.45, lra_stiff=0.95, apply_normal=True, stats=stats,
    )

    # Front Sash (0.45 m satin ribbons outside front skirt): pure natural downward drape
    # (minNormal <= 0, ZERO forward elbow kink!), smooth Spine->Thigh follow, rests flush on skirt.
    def _sash_skin(r, n_rows, p):
        if r == 1:
            return dict(bones=[ids["Spine2"], ids["Spine"]], weights=[0.5, 0.5])
        return _skirt_matched_skin(r, n_rows, p, root_bone="Spine")

    cd_sash = _build_strands_cloth(
        name="Lily_Sash",
        strands=[
            dict(bones=_chain_bones(target, "Lily_Sash_394"), parent="Spine2", width=0.016,
                 skinFn=_sash_skin,
                 radiusRoot=0.006, radiusTip=0.010, rangeRoot=0.006, rangeTip=0.20,
                 minNormalRoot=0.0, minNormalTip=-0.006,
                 outwardDir=[0.0, 0.0, -1.0], sideHint=[0.0, 0.0, 1.0]),
            dict(bones=_chain_bones(target, "Lily_Sash_399"), parent="Spine2", width=0.016,
                 skinFn=_sash_skin,
                 radiusRoot=0.006, radiusTip=0.010, rangeRoot=0.006, rangeTip=0.20,
                 minNormalRoot=0.0, minNormalTip=-0.006,
                 outwardDir=[0.0, 0.0, -1.0], sideHint=[0.0, 0.0, 1.0]),
        ],
        ids=ids, world=world,
        colliders=[cols["ChestMid"], cols["Pelvis"], cols["FrontSashGuard"],
                   cols["L_ThighSash"], cols["R_ThighSash"]],
        body_cols=[cols["ChestMid"], cols["Pelvis"], cols["FrontSashGuard"]],
        gravity=(0.0, -9.81, 0.0), damping=0.96, substeps=2, iterations=2,
        mass_root=0.14, mass_tip=0.09, friction_root=0.32, friction_tip=0.22,
        d0=0.060, alpha_arc=0.70,
        warp_comp_root=0.89, warp_comp_tip=0.64, width_comp_root=0.89, width_comp_tip=0.66,
        shear_comp_root=0.60, shear_comp_tip=0.38,
        bend_along_root=0.12, bend_along_tip=0.025, bend_cross_root=0.18, bend_cross_tip=0.055,
        range_power=1.40, lra_stiff=0.95, apply_normal=True, stats=stats,
    )

    # Thick left front braid (496, 0.55 m): real chest/hip guards + higher contact friction
    # (0.65 -> 0.52) and damping (0.975) keep the braid tip resting calmly outside dress/waist.
    braid_l_bones = _chain_bones(target, "Lily_Braid_496")
    cd_braid_l = _build_strands_cloth(
        name="Lily_BraidL",
        strands=[dict(
            bones=braid_l_bones, parent="Head", drapeBone="Spine2",
            drapeWeights=[0.45, 0.72, 0.84, 0.90, 0.94, 0.97, 1.0],
            width=0.016, radiusRoot=0.010, radiusTip=0.022,
            rangeRoot=0.008, rangeTip=0.26,
            minNormalRoot=-0.003, minNormalTip=-0.012,
            outwardDir=[0.0, 0.0, -1.0], sideHint=[0.0, 0.0, 1.0],
        )],
        ids=ids, world=world,
        colliders=[cols["Neck"], cols["ShoulderL"], cols["ChestUpper"], cols["Pelvis"],
                   cols["FrontLeftGuard"], cols["BraidHipL"], cols["FrontSkirtGuard"], cols["L_UpperArm"]],
        body_cols=[cols["Neck"], cols["ShoulderL"], cols["ChestUpper"], cols["ChestMid"], cols["Waist"]],
        gravity=(0.0, -8.8, 0.0), damping=0.975, substeps=2, iterations=2,
        mass_root=0.22, mass_tip=0.14, friction_root=0.65, friction_tip=0.52,
        d0=0.055, alpha_arc=0.72,
        warp_comp_root=0.92, warp_comp_tip=0.72, width_comp_root=0.92, width_comp_tip=0.74,
        shear_comp_root=0.68, shear_comp_tip=0.46,
        bend_along_root=0.26, bend_along_tip=0.082, bend_cross_root=0.34, bend_cross_tip=0.135,
        range_power=1.55, lra_stiff=0.96, apply_normal=True, stats=stats,
    )

    # Thick right back braid (478, 0.69 m): stays behind back torso with calm contact friction.
    braid_r_bones = _chain_bones(target, "Lily_Hair_478")
    cd_braid_r = _build_strands_cloth(
        name="Lily_BraidR",
        strands=[dict(
            bones=braid_r_bones, parent="Head", drapeBone="Spine2",
            drapeWeights=[0.48, 0.65, 0.78, 0.86, 0.91, 0.95, 0.98],
            width=0.018, radiusRoot=0.010, radiusTip=0.022,
            rangeRoot=0.008, rangeTip=0.30,
            minNormalRoot=-0.003, minNormalTip=-0.016,
            outwardDir=[0.0, 0.0, 1.0], sideHint=[0.0, 0.0, 1.0],
        )],
        ids=ids, world=world,
        colliders=[cols["HeadCore"], cols["Neck"], cols["ChestUpper"],
                   cols["Pelvis"], cols["BackSkirtGuard"]],
        body_cols=[cols["HeadCore"], cols["Neck"], cols["ChestUpper"], cols["ChestMid"], cols["Waist"]],
        gravity=(0.0, -8.8, 0.0), damping=0.975, substeps=2, iterations=2,
        mass_root=0.22, mass_tip=0.14, friction_root=0.65, friction_tip=0.52,
        d0=0.055, alpha_arc=0.72,
        warp_comp_root=0.92, warp_comp_tip=0.72, width_comp_root=0.92, width_comp_tip=0.74,
        shear_comp_root=0.68, shear_comp_tip=0.46,
        bend_along_root=0.26, bend_along_tip=0.082, bend_cross_root=0.34, bend_cross_tip=0.135,
        range_power=1.55, lra_stiff=0.96, apply_normal=True, stats=stats,
    )

    # Back/side hair locks (0.07 - 0.15 m).
    hair_back_strands = []
    for rid in (485, 488, 492):
        bns = _chain_bones(target, f"Lily_Hair_{rid}")
        ln = _chain_len(world, bns)
        hair_back_strands.append(dict(
            bones=bns, parent="Head", width=0.015,
            radiusRoot=0.006, radiusTip=0.010,
            rangeRoot=0.004, rangeTip=round(max(0.075, min(0.14, ln * 0.88)), 4),
            minNormalRoot=-0.004, minNormalTip=-0.025,
            outwardDir=[0.0, 0.0, 1.0], sideHint=[0.0, 0.0, 1.0],
        ))
    cd_hair_back = _build_strands_cloth(
        name="Lily_HairBack",
        strands=hair_back_strands,
        ids=ids, world=world,
        colliders=[cols["HeadCore"], cols["Neck"], cols["ChestUpper"]],
        body_cols=[cols["HeadCore"], cols["Neck"], cols["ChestUpper"]],
        gravity=(0.0, -9.6, 0.0), damping=0.96, substeps=2, iterations=2,
        mass_root=0.16, mass_tip=0.10, friction_root=0.32, friction_tip=0.22,
        d0=0.045, alpha_arc=0.72,
        warp_comp_root=0.86, warp_comp_tip=0.60, width_comp_root=0.88, width_comp_tip=0.64,
        shear_comp_root=0.56, shear_comp_tip=0.34,
        bend_along_root=0.20, bend_along_tip=0.050, bend_cross_root=0.26, bend_cross_tip=0.095,
        lra_stiff=0.95, apply_normal=True, stats=stats,
    )

    # Forehead bangs & cheek locks: preserve proven ForeheadGuard + outwardDir + minNormal=-0.001.
    fringe_outward = {
        458: [0.614, 0.0, -0.790],
        460: [-0.855, 0.0, -0.519],
        463: [-0.518, 0.0, -0.855],
        465: [-0.999, 0.0, -0.054],
        468: [-0.972, 0.0, -0.236],
        472: [0.978, 0.0, -0.207],
        475: [0.998, 0.0, -0.069],
        494: [0.0, 0.0, -1.0],
        503: [0.845, 0.0, -0.535],
    }
    fringe_strands = []
    for rid in (458, 460, 463, 465, 468, 472, 475, 494, 503):
        bns = _chain_bones(target, f"Lily_Fringe_{rid}")
        ln = _chain_len(world, bns)
        short_bang = rid in (458, 463, 494)
        fringe_strands.append(dict(
            bones=bns, parent="Head", width=0.014,
            radiusRoot=0.005, radiusTip=0.007,
            rangeRoot=0.003,
            rangeTip=round(max(0.026, min(0.088, ln * (0.62 if short_bang else 0.60))), 4),
            minNormal=-0.001,
            outwardDir=fringe_outward[rid], sideHint=fringe_outward[rid],
        ))
    cd_fringe = _build_strands_cloth(
        name="Lily_Fringe",
        strands=fringe_strands,
        ids=ids, world=world,
        colliders=[cols["HeadCore"], cols["ForeheadGuard"], cols["FaceGuard"], cols["ChinGuard"]],
        body_cols=[cols["HeadCore"], cols["ForeheadGuard"], cols["FaceGuard"]],
        gravity=(0.0, -8.5, 0.0), damping=0.96, substeps=2, iterations=2,
        mass_root=0.14, mass_tip=0.09, friction_root=0.35, friction_tip=0.24,
        d0=0.040, alpha_arc=0.76,
        warp_comp_root=0.88, warp_comp_tip=0.62, width_comp_root=0.90, width_comp_tip=0.66,
        shear_comp_root=0.58, shear_comp_tip=0.36,
        bend_along_root=0.26, bend_along_tip=0.065, bend_cross_root=0.32, bend_cross_tip=0.11,
        lra_stiff=0.95, apply_normal=True, min_normal_root=-0.001, min_normal_tip=-0.001, stats=stats,
    )

    # Back flowers: supple 178 mm tassels vs crisp 23 mm petals.
    cd_flowers = _build_strands_cloth(
        name="Lily_Flowers",
        strands=[
            dict(bones=_chain_bones(target, "Lily_Flowers_848"), parent="Head", width=0.015,
                 radiusRoot=0.006, radiusTip=0.009, rangeRoot=0.005, rangeTip=0.14,
                 outwardDir=[0.0, 0.0, 1.0], sideHint=[0.0, 0.0, 1.0], minNormal=-0.003),
            dict(bones=_chain_bones(target, "Lily_Flowers_859"), parent="Head", width=0.015,
                 radiusRoot=0.006, radiusTip=0.009, rangeRoot=0.005, rangeTip=0.14,
                 outwardDir=[0.0, 0.0, 1.0], sideHint=[0.0, 0.0, 1.0], minNormal=-0.003),
            dict(bones=_chain_bones(target, "Lily_Flowers_855"), parent="Head", width=0.014,
                 radiusRoot=0.005, radiusTip=0.007, rangeRoot=0.002, rangeTip=0.020,
                 warpCompRoot=0.85, warpCompTip=0.65, widthCompRoot=0.85, widthCompTip=0.65,
                 outwardDir=[0.0, 0.0, 1.0], sideHint=[0.0, 0.0, 1.0], minNormal=-0.002),
            dict(bones=_chain_bones(target, "Lily_Flowers_866"), parent="Head", width=0.014,
                 radiusRoot=0.005, radiusTip=0.007, rangeRoot=0.002, rangeTip=0.020,
                 warpCompRoot=0.85, warpCompTip=0.65, widthCompRoot=0.85, widthCompTip=0.65,
                 outwardDir=[0.0, 0.0, 1.0], sideHint=[0.0, 0.0, 1.0], minNormal=-0.002),
        ],
        ids=ids, world=world,
        colliders=[cols["HeadCore"], cols["Neck"], cols["ChestUpper"]],
        body_cols=[cols["HeadCore"], cols["Neck"], cols["ChestUpper"]],
        gravity=(0.0, -8.2, 0.0), damping=0.96, substeps=2, iterations=2,
        mass_root=0.14, mass_tip=0.09, friction_root=0.32, friction_tip=0.22,
        d0=0.045, alpha_arc=0.75,
        warp_comp_root=0.86, warp_comp_tip=0.58, width_comp_root=0.88, width_comp_tip=0.62,
        shear_comp_root=0.56, shear_comp_tip=0.34,
        bend_along_root=0.18, bend_along_tip=0.040, bend_cross_root=0.24, bend_cross_tip=0.080,
        lra_stiff=0.95, apply_normal=True, stats=stats,
    )

    # Chest bow (crisp loops) & pendant charm (gentle swing).
    cd_chest_acc = _build_strands_cloth(
        name="Lily_ChestAcc",
        strands=[
            dict(bones=_chain_bones(target, "Lily_Ribbon_404"), parent="Spine2", width=0.014,
                 radiusRoot=0.005, radiusTip=0.006, rangeRoot=0.002, rangeTip=0.024,
                 warpCompRoot=0.85, warpCompTip=0.62, widthCompRoot=0.85, widthCompTip=0.62,
                 outwardDir=[0.0, 0.0, -1.0], sideHint=[0.0, 0.0, 1.0], minNormal=-0.001),
            dict(bones=_chain_bones(target, "Lily_Ribbon_410"), parent="Spine2", width=0.014,
                 radiusRoot=0.005, radiusTip=0.006, rangeRoot=0.002, rangeTip=0.024,
                 warpCompRoot=0.85, warpCompTip=0.62, widthCompRoot=0.85, widthCompTip=0.62,
                 outwardDir=[0.0, 0.0, -1.0], sideHint=[0.0, 0.0, 1.0], minNormal=-0.001),
            dict(bones=_chain_bones(target, "Lily_Charm_387"), parent="Spine2", width=0.014,
                 radiusRoot=0.005, radiusTip=0.008, rangeRoot=0.004, rangeTip=0.10,
                 outwardDir=[0.0, 0.0, -1.0], sideHint=[0.0, 0.0, 1.0], minNormal=-0.003),
            dict(bones=_chain_bones(target, "Lily_Buckle_416"), parent="Spine2", width=0.014,
                 radiusRoot=0.005, radiusTip=0.006, rangeRoot=0.002, rangeTip=0.018,
                 warpCompRoot=0.85, warpCompTip=0.65, widthCompRoot=0.85, widthCompTip=0.65,
                 outwardDir=[0.0, 0.0, -1.0], sideHint=[0.0, 0.0, 1.0], minNormal=-0.001),
        ],
        ids=ids, world=world,
        colliders=[cols["ChestUpper"], cols["ChestMid"], cols["Waist"], cols["FrontChestGuard"]],
        body_cols=[cols["ChestUpper"], cols["ChestMid"], cols["FrontChestGuard"]],
        gravity=(0.0, -8.5, 0.0), damping=0.965, substeps=2, iterations=2,
        mass_root=0.15, mass_tip=0.10, friction_root=0.34, friction_tip=0.24,
        d0=0.045, alpha_arc=0.74,
        warp_comp_root=0.86, warp_comp_tip=0.60, width_comp_root=0.88, width_comp_tip=0.66,
        shear_comp_root=0.58, shear_comp_tip=0.36,
        bend_along_root=0.26, bend_along_tip=0.075, bend_cross_root=0.32, bend_cross_tip=0.12,
        lra_stiff=0.95, apply_normal=True, stats=stats,
    )

    # Short upper-arm ribbons (38 - 43 mm).
    arm_rib_strands = []
    for parent, rids in (("L_UpperArm", (515, 519, 523, 527)), ("R_UpperArm", (531, 535, 539, 543))):
        for rid in rids:
            bns = _chain_bones(target, f"Lily_Ribbon_{rid}")
            ln = _chain_len(world, bns)
            arm_rib_strands.append(dict(
                bones=bns, parent=parent, width=0.014,
                radiusRoot=0.004, radiusTip=0.006,
                rangeRoot=0.004, rangeTip=round(max(0.042, min(0.060, ln * 1.15)), 4),
                sideHint=[0.0, 0.0, 1.0],
            ))
    cd_arm_ribbons = _build_strands_cloth(
        name="Lily_ArmRibbons",
        strands=arm_rib_strands,
        ids=ids, world=world,
        colliders=[cols["ChestUpper"], cols["L_UpperArm"], cols["R_UpperArm"]],
        body_cols=[cols["L_UpperArm"], cols["R_UpperArm"]],
        gravity=(0.0, -8.5, 0.0), damping=0.96, substeps=2, iterations=2,
        mass_root=0.14, mass_tip=0.09, friction_root=0.32, friction_tip=0.22,
        d0=0.045, alpha_arc=0.75,
        warp_comp_root=0.86, warp_comp_tip=0.60, width_comp_root=0.88, width_comp_tip=0.64,
        shear_comp_root=0.56, shear_comp_tip=0.34,
        bend_along_root=0.20, bend_along_tip=0.060, bend_cross_root=0.26, bend_cross_tip=0.095,
        lra_stiff=0.95, apply_normal=False, stats=stats,
    )

    # Small 1-bone charms on belt & forearm.
    cd_am_charms = _build_strands_cloth(
        name="Lily_AmCharms",
        strands=[
            dict(bones=_chain_bones(target, "Lily_Charm_958"), parent="Spine1", width=0.014,
                 radiusRoot=0.005, radiusTip=0.007, rangeRoot=0.004, rangeTip=0.042, tipOffset=[0.0, -0.045, 0.0]),
            dict(bones=_chain_bones(target, "Lily_Charm_960"), parent="Spine1", width=0.014,
                 radiusRoot=0.005, radiusTip=0.007, rangeRoot=0.004, rangeTip=0.042, tipOffset=[0.0, -0.045, 0.0]),
            dict(bones=_chain_bones(target, "Lily_Charm_962"), parent="L_Forearm", width=0.014,
                 radiusRoot=0.005, radiusTip=0.007, rangeRoot=0.004, rangeTip=0.042, tipOffset=[0.0, -0.045, 0.0]),
        ],
        ids=ids, world=world,
        colliders=[cols["Waist"], cols["L_Forearm"]],
        body_cols=[cols["Waist"], cols["L_Forearm"]],
        gravity=(0.0, -9.5, 0.0), damping=0.965, substeps=2, iterations=2,
        mass_root=0.18, mass_tip=0.14, friction_root=0.34, friction_tip=0.24,
        d0=0.040, alpha_arc=0.75,
        warp_comp_root=0.88, warp_comp_tip=0.66, width_comp_root=0.90, width_comp_tip=0.68,
        shear_comp_root=0.60, shear_comp_tip=0.40,
        bend_along_root=0.28, bend_along_tip=0.14, bend_cross_root=0.32, bend_cross_tip=0.18,
        lra_stiff=0.95, apply_normal=False, stats=stats,
    )

    # Short calf/boot ribbons (27 - 28 mm).
    cd_boot_ribbons = _build_strands_cloth(
        name="Lily_BootRibbons",
        strands=[
            dict(bones=_chain_bones(target, "Lily_Ribbon_949"), parent="L_Calf", width=0.014,
                 radiusRoot=0.004, radiusTip=0.006, rangeRoot=0.003, rangeTip=0.038, sideHint=[0.0, 0.0, 1.0]),
            dict(bones=_chain_bones(target, "Lily_Ribbon_951"), parent="L_Calf", width=0.014,
                 radiusRoot=0.004, radiusTip=0.006, rangeRoot=0.003, rangeTip=0.038, sideHint=[0.0, 0.0, 1.0]),
            dict(bones=_chain_bones(target, "Lily_Ribbon_954"), parent="R_Calf", width=0.014,
                 radiusRoot=0.004, radiusTip=0.006, rangeRoot=0.003, rangeTip=0.038, sideHint=[0.0, 0.0, 1.0]),
            dict(bones=_chain_bones(target, "Lily_Ribbon_956"), parent="R_Calf", width=0.014,
                 radiusRoot=0.004, radiusTip=0.006, rangeRoot=0.003, rangeTip=0.038, sideHint=[0.0, 0.0, 1.0]),
        ],
        ids=ids, world=world,
        colliders=[cols["L_Calf"], cols["R_Calf"]],
        body_cols=[cols["L_Calf"], cols["R_Calf"]],
        gravity=(0.0, -8.5, 0.0), damping=0.96, substeps=2, iterations=2,
        mass_root=0.14, mass_tip=0.10, friction_root=0.32, friction_tip=0.22,
        d0=0.040, alpha_arc=0.75,
        warp_comp_root=0.86, warp_comp_tip=0.60, width_comp_root=0.88, width_comp_tip=0.64,
        shear_comp_root=0.56, shear_comp_tip=0.36,
        bend_along_root=0.22, bend_along_tip=0.070, bend_cross_root=0.26, bend_cross_tip=0.11,
        lra_stiff=0.95, apply_normal=False, stats=stats,
    )

    parts = {
        "bd": [cd_fringe, cd_braid_l, cd_braid_r, cd_hair_back, cd_flowers, cd_chest_acc, cd_sash, cd_train, cd_skirt],
        "hd": [cd_skirt, cd_sleeve_l, cd_sleeve_r, cd_arm_ribbons],
        "am": [cd_veil, cd_train, cd_sash, cd_skirt, cd_am_charms],
        "lg": [cd_boot_ribbons],
    }
    return parts, stats


def build_spec(skeleton_nodes: list[dict], out_path: Path | None = None) -> tuple[dict, dict]:
    """Generate the complete JSON spec consumed by `Havok.dll skeleton.json out_dir --cloth spec.json`."""
    ids = {n["name"]: i for i, n in enumerate(skeleton_nodes)}
    world = world_matrices(skeleton_nodes)
    parts_map, stats = _build_lily_cloth_datas(skeleton_nodes, ids, world)

    spec = {"parts": [{"part": p, "clothDatas": cds} for p, cds in parts_map.items()]}
    rigid_anchors = {"Lily_Corset_449_00", "Lily_Corset_454_00", "Lily_Veil_771_3_00"}
    all_driven = {
        skeleton_nodes[bo["bone"]]["name"]
        for cds in parts_map.values()
        for cd in cds
        for bo in cd["boneOutputs"]
    }
    expected = {
        n["name"] for n in skeleton_nodes
        if n["name"].startswith("Lily_")
        and n["name"] not in ("LilyMeshCarrier", "LilyHead", "LilyRegistration")
        and n["name"] not in rigid_anchors
    }
    missing = sorted(expected - all_driven)
    extra = sorted(all_driven - expected)
    if missing or extra:
        raise ValueError(f"Bone coverage mismatch! missing={missing} extra={extra}")

    summary = {
        "engine": "havok-cloth-hk2018-bone-driven",
        "rigidAnchors": sorted(rigid_anchors),
        "drivenUniqueBones": len(all_driven),
        "restPenetrationsCleared": stats["restPenetrationsCleared"],
        "parts": {
            p: [
                {
                    "name": cd["name"],
                    "particles": len(cd["positions"]),
                    "fixed": len(cd["fixedParticles"]),
                    "triangles": len(cd["triangles"]),
                    "boneOutputs": len(cd["boneOutputs"]),
                    "colliders": len(cd["colliders"]),
                    "compressibleLinks": len(cd["compressibleLinks"]),
                    "stretchLinks": len(cd["stretchLinks"]),
                    "localRanges": len(cd["localRanges"]),
                    "bendLinks": len(cd["bendLinks"]),
                    "damping": cd["globalDampingPerSecond"],
                    "subSteps": cd["subSteps"],
                    "solveIterations": cd["solveIterations"],
                    "rangeMinMax": [
                        min(x["maxDistance"] for x in cd["localRanges"]),
                        max(x["maxDistance"] for x in cd["localRanges"]),
                    ],
                    "bendMinMax": [
                        min(x["stiffness"] for x in cd["bendLinks"]),
                        max(x["stiffness"] for x in cd["bendLinks"]),
                    ],
                    "compMinMax": [
                        min(x["stiffness"] for x in cd["compressibleLinks"]),
                        max(x["stiffness"] for x in cd["compressibleLinks"]),
                    ],
                }
                for cd in cds
            ]
            for p, cds in parts_map.items()
        },
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(spec, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return spec, summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("skeleton", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--summary", type=Path)
    args = ap.parse_args()
    nodes = json.loads(args.skeleton.read_text("utf-8"))
    _, summary = build_spec(nodes, args.out)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.summary:
        args.summary.write_text(text + "\n", encoding="utf-8")
    print(text)
