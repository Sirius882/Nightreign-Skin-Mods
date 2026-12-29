"""Build Lily's real Havok hk_2018.1.0-r1 pure bone-driven cloth specification.

Matches the minimal proven 4-operator topology of bd_m_7271 (per docs/运行时物理实现.md §7.5):
  ObjectSpaceSkinPN -> MoveParticles -> Simulate -> SimpleMeshBoneDeform
with 4 constraint sets (CompressibleLink, StretchLink, LocalRange, BendStiffness),
no t=4/t=5 display buffers, zeroed CLM2, and model-space collidables via collidableTransformMap.

World bind axes (metres): +X character left, +Y up, +Z back.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from secondary import world_matrices
import veil_cloth


def _unit(v, fallback=(1.0, 0.0, 0.0)):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else np.asarray(fallback, dtype=float)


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
    cols["Waist"] = _make_capsule("Lily_Col_Waist", ids["Spine1"], [0.0, 1.125, 0.022], [0.0, 1.240, 0.012], 0.068, 0.072)
    cols["Pelvis"] = _make_capsule("Lily_Col_Pelvis", ids["Pelvis"], [0.0, 0.990, 0.036], [0.0, 1.120, 0.028], 0.089, 0.068)
    # Shoulder pads (help front braid route over left shoulder & veil clear shoulders).
    cols["ShoulderL"] = _make_capsule("Lily_Col_ShoulderL", ids["Spine2"], [0.055, 1.410, 0.038], [0.130, 1.390, 0.034], 0.034, 0.030)
    cols["ShoulderR"] = _make_capsule("Lily_Col_ShoulderR", ids["Spine2"], [-0.055, 1.410, 0.038], [-0.130, 1.390, 0.034], 0.034, 0.030)
    cols["FrontChestGuard"] = _make_sphere("Lily_Col_FrontChest", ids["Spine2"], [0.0, 1.310, -0.020], 0.068)
    # Left front-torso/waist barrier so BraidL (x≈+0.10..0.15, z≈0..-0.11) stays in front during sprints & turns.
    cols["FrontLeftGuard"] = _make_capsule("Lily_Col_FrontLeft", ids["Spine2"], [0.100, 1.120, 0.032], [0.088, 1.350, 0.032], 0.044, 0.040)
    # Directional skirt flare shields (so Sash rides outside front pleats, Train & BraidR stay behind back).
    cols["FrontSkirtGuard"] = _make_capsule("Lily_Col_FrontSkirt", ids["Pelvis"], [0.0, 0.880, -0.055], [0.0, 1.070, -0.020], 0.095, 0.068)
    cols["BackSkirtGuard"] = _make_capsule("Lily_Col_BackSkirt", ids["Pelvis"], [0.0, 0.860, 0.092], [0.0, 1.095, 0.052], 0.084, 0.058)
    cols["BackUpperGuard"] = _make_capsule("Lily_Col_BackUpper", ids["Spine2"], [0.0, 1.180, 0.042], [0.0, 1.430, 0.062], 0.058, 0.044)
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
            ua + 0.05 * (fa - ua), ua + 0.92 * (fa - ua), 0.058, 0.050)
        cols[f"{side}_Forearm"] = _make_capsule(
            f"Lily_Col_{side}_Forearm", ids[f"{side}_Forearm"],
            fa + 0.05 * (ha - fa), fa + 0.90 * (ha - fa), 0.028, 0.024)
        cols[f"{side}_ForearmVeil"] = _make_capsule(
            f"Lily_Col_{side}_ForearmVeil", ids[f"{side}_Forearm"],
            fa + 0.05 * (ha - fa), fa + 0.92 * (ha - fa), 0.048, 0.044)
        cols[f"{side}_Hand"] = _make_capsule(
            f"Lily_Col_{side}_Hand", ids[f"{side}_Hand"],
            ha, f2, 0.032, 0.026)
        cols[f"{side}_Thigh"] = _make_capsule(
            f"Lily_Col_{side}_Thigh", ids[f"{side}_Thigh"],
            th + 0.06 * (ca - th), th + 0.94 * (ca - th), 0.072, 0.054)
        cols[f"{side}_Calf"] = _make_capsule(
            f"Lily_Col_{side}_Calf", ids[f"{side}_Calf"],
            ca + 0.06 * (ft - ca), ca + 0.90 * (ft - ca), 0.048, 0.034)
        cols[f"{side}_ThighSkirt"] = _make_capsule(
            f"Lily_Col_{side}_ThighSkirt", ids[f"{side}_Thigh"],
            th + 0.05 * (ca - th), th + 0.94 * (ca - th), 0.070, 0.054)
        cols[f"{side}_CalfSkirt"] = _make_capsule(
            f"Lily_Col_{side}_CalfSkirt", ids[f"{side}_Calf"],
            ca + 0.05 * (ft - ca), ca + 0.88 * (ft - ca), 0.048, 0.036)
        cols[f"{side}_PalmSkirt"] = _make_capsule(
            f"Lily_Col_{side}_PalmSkirt", ids[f"{side}_Hand"],
            ha, f2, 0.048, 0.040)
    # Left & right veil wing/cuff shields (in Spine2/Forearm space)
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        cols[f"VeilYoke{side}"] = _make_capsule(
            f"Lily_Col_VeilYoke{side}", ids["Spine2"],
            [0.153 * sgn, 1.446, 0.084], [0.224 * sgn, 1.302, 0.151], 0.032, 0.030)
        cols[f"VeilWing{side}"] = _make_capsule(
            f"Lily_Col_VeilWing{side}", ids["Spine2"],
            [0.211 * sgn, 1.298, 0.138], [0.286 * sgn, 1.030, 0.175], 0.042, 0.038)
    return cols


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


def _build_bend_links(triangles: list[list[int]], fixed_set: set[int], stiffness: float) -> list[dict]:
    """Find every interior shared edge (C, D) between two triangles (A, C, D) and (B, C, D)."""
    edge_map: dict[tuple[int, int], list[int]] = {}
    for a, b, c in triangles:
        for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
            key = (u, v) if u < v else (v, u)
            edge_map.setdefault(key, []).append(opp)
    links = []
    for (c, d), opps in edge_map.items():
        if len(opps) != 2:
            continue
        a, b = opps
        if a == b:
            continue
        if a in fixed_set and b in fixed_set and c in fixed_set and d in fixed_set:
            continue
        links.append(dict(a=int(a), b=int(b), c=int(c), d=int(d), stiffness=float(stiffness)))
    return links


def _collision_masks(
    positions: np.ndarray,
    radii: np.ndarray,
    fixed_set: set[int],
    colliders: list[dict],
    per_particle_filter=None,
    clearance_tol: float = 0.002,
    stats: dict | None = None,
) -> list[int]:
    """Compute per-particle bitmask; automatically exclude colliders already penetrated at rest."""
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
    damping: float = 0.96,
    substeps: int = 2,
    iterations: int = 2,
    mass: float = 0.15,
    radius: float | list[float] = 0.012,
    friction: float = 0.3,
    comp_links: list[dict],
    stretch_links: list[dict],
    local_ranges: list[dict],
    bend_stiffness: float = 0.04,
    per_particle_filter=None,
    transfer_translation: bool = False,
    stats: dict | None = None,
) -> dict:
    pos = np.asarray(positions, dtype=float)
    n_p = len(pos)
    fixed_sorted = sorted(set(int(x) for x in fixed))
    fixed_set = set(fixed_sorted)
    normals = _compute_normals(pos, triangles)
    radii = np.full(n_p, float(radius), dtype=float) if np.isscalar(radius) else np.asarray(radius, dtype=float)
    masks = _collision_masks(pos, radii, fixed_set, colliders, per_particle_filter=per_particle_filter, stats=stats)
    bend_links = _build_bend_links(triangles, fixed_set, bend_stiffness)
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
        masses=[float(mass)] * n_p,
        radii=np.round(radii, 5).tolist(),
        frictions=[float(friction)] * n_p,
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
    row_bones: list[str],          # for bone_outputs: bones[r-1][c] driven by row r>=1 (length R-1 * C)
    bone_grid: list[list[str]],    # shape (R-1, C) matching rows 1..R-1
    ids: dict[str, int],
    world: dict[str, np.ndarray],
    skin_fn,                       # (r, c, pos) -> {bones: [...], weights: [...]}
    colliders: list[dict],
    gravity=(0.0, -9.81, 0.0),
    damping: float = 0.96,
    substeps: int = 2,
    iterations: int = 3,
    mass: float = 0.14,
    radius_root: float = 0.012,
    radius_tip: float = 0.018,
    friction: float = 0.3,
    comp_stiff: float = 0.22,
    comp_ratio: float = 0.68,
    shear_stiff: float = 0.14,
    stretch_stiff: float = 0.98,
    bend_stiff: float = 0.030,
    range_root: float = 0.04,
    range_tip: float = 0.45,
    apply_normal: bool = True,
    min_normal: float = -0.012,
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

    fixed = [idx(0, c) for c in range(C)]
    fixed_set = set(fixed)
    skin = []
    radii = []
    for r in range(R):
        t = r / max(1, R - 1)
        for c in range(C):
            skin.append(skin_fn(r, c, grid_pos[r, c]))
            radii.append(radius_root + t * (radius_tip - radius_root))

    comp, stretch = [], []
    seen_c, seen_s = set(), set()
    for r in range(R):
        for c in range(C):
            u = idx(r, c)
            # Structural weft (horizontal).
            if closed or c + 1 < C:
                v = idx(r, c + 1)
                if not (u in fixed_set and v in fixed_set):
                    _add_link(comp, positions, u, v, comp_ratio, comp_stiff, seen_c)
            # Structural warp (vertical).
            if r + 1 < R:
                v = idx(r + 1, c)
                _add_link(comp, positions, u, v, comp_ratio, comp_stiff, seen_c)
                _add_link(stretch, positions, u, v, 1.0, stretch_stiff, seen_s)
                # Shear diagonals.
                if closed or c + 1 < C:
                    _add_link(comp, positions, u, idx(r + 1, c + 1), comp_ratio, shear_stiff, seen_c)
                if closed or c - 1 >= 0:
                    _add_link(comp, positions, u, idx(r + 1, c - 1), comp_ratio, shear_stiff, seen_c)

    # LocalRange relative to skinned scratch reference buffer.
    local_ranges = []
    for r in range(1, R):
        t = r / max(1, R - 1)
        max_d = range_root + (range_tip - range_root) * (t ** 1.35)
        for c in range(C):
            p = idx(r, c)
            local_ranges.append(dict(
                particle=p,
                refVertex=p,
                maxDistance=round(float(max_d), 5),
                applyNormal=bool(apply_normal),
                minNormal=float(min_normal),
                maxNormal=1e9,
                stiffness=1.0,
            ))

    # Map each bone (row r-1, col c) to a triangle whose vertex 0 is its particle!
    bone_outputs = []
    tri_for_vert: dict[int, int] = {}
    for ti, tri in enumerate(tris):
        for v in tri:
            tri_for_vert.setdefault(v, ti)
    for r in range(1, R):
        for c in range(C):
            bname = bone_grid[r - 1][c]
            v = idx(r, c)
            bone_outputs.append(dict(bone=ids[bname], triangle=tri_for_vert[v]))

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
        mass=mass,
        radius=radii,
        friction=friction,
        comp_links=comp,
        stretch_links=stretch,
        local_ranges=local_ranges,
        bend_stiffness=bend_stiff,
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
    gravity=(0.0, -9.81, 0.0),
    damping: float = 0.975,
    substeps: int = 2,
    iterations: int = 2,
    mass: float = 0.12,
    friction: float = 0.35,
    comp_stiff: float = 0.40,
    comp_ratio: float = 0.85,
    stretch_stiff: float = 1.0,
    bend_stiff: float = 0.25,
    apply_normal: bool = False,
    min_normal: float = -0.008,
    per_particle_filter=None,
    stats: dict | None = None,
) -> dict:
    """Pack one or more 1D bone chains as 2-column non-degenerate Havok ribbon strips."""
    positions: list[np.ndarray] = []
    tris: list[list[int]] = []
    fixed: list[int] = []
    skin: list[dict] = []
    radii: list[float] = []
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
        half_w: float = float(st.get("width", 0.014))
        rad_root: float = float(st.get("radiusRoot", 0.010))
        rad_tip: float = float(st.get("radiusTip", rad_root))
        range_root: float = float(st.get("rangeRoot", 0.025))
        range_tip: float = float(st.get("rangeTip", 0.18))
        st_apply_normal: bool = bool(st.get("applyNormal", apply_normal))
        st_min_normal: float = float(st.get("minNormal", min_normal))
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

        # Build orthogonal side vector perpendicular to both strand direction and outward normal hint.
        overall = _unit(pts[-1] - pts[0], (0.0, -1.0, 0.0))
        side = np.cross(overall, side_hint)
        if np.linalg.norm(side) < 1e-3:
            side = np.cross(overall, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(side) < 1e-3:
            side = np.cross(overall, np.array([0.0, 0.0, 1.0]))
        side = _unit(side, (1.0, 0.0, 0.0))

        # Orient strip winding so triangle/vertex normals align with outwardDir (prevents inward sinking).
        flip_winding = False
        if outward_dir is not None:
            out_u = _unit(outward_dir, (0.0, 0.0, -1.0))
            n_test = np.cross(-2.0 * side * half_w, pts[1] - pts[0])
            if float(np.dot(n_test, out_u)) < 0.0:
                flip_winding = True

        base = len(positions)
        n_rows = len(pts)
        for r, p in enumerate(pts):
            t = r / max(1, n_rows - 1)
            positions.append(p + side * half_w)
            positions.append(p - side * half_w)
            rr = rad_root + t * (rad_tip - rad_root)
            radii.extend([rr, rr])
            if r == 0:
                sv = dict(bones=[ids[parent_bone]], weights=[1.0])
                fixed.extend([base, base + 1])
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
            # Drive bone r from triangle ti_a (non-degenerate, outward-oriented).
            bone_outputs.append(dict(bone=ids[bnames[r]], triangle=ti_a))

        # Soft width/warp/shear links (avoid overly rigid width bar that can cause high-frequency jitter).
        width_stiff = min(0.28, max(comp_stiff * 1.25, 0.14))
        for r in range(n_rows):
            l0, r0 = base + 2 * r, base + 2 * r + 1
            if r > 0:
                _add_link(comp, pos_arr, l0, r0, 0.85, width_stiff, seen_c)
                _add_link(stretch, pos_arr, l0, r0, 1.0, 0.92, seen_s)
            if r + 1 < n_rows:
                l1, r1 = base + 2 * (r + 1), base + 2 * (r + 1) + 1
                _add_link(comp, pos_arr, l0, l1, comp_ratio, comp_stiff, seen_c)
                _add_link(comp, pos_arr, r0, r1, comp_ratio, comp_stiff, seen_c)
                _add_link(stretch, pos_arr, l0, l1, 1.0, stretch_stiff, seen_s)
                _add_link(stretch, pos_arr, r0, r1, 1.0, stretch_stiff, seen_s)
                _add_link(comp, pos_arr, l0, r1, comp_ratio, comp_stiff * 0.5, seen_c)
                _add_link(comp, pos_arr, r0, l1, comp_ratio, comp_stiff * 0.5, seen_c)

        # LocalRange constraints for dynamic rows.
        for r in range(1, n_rows):
            t = r / max(1, n_rows - 1)
            max_d = range_root + (range_tip - range_root) * (t ** 1.15)
            for off in (0, 1):
                p_idx = base + 2 * r + off
                local_ranges.append(dict(
                    particle=p_idx,
                    refVertex=p_idx,
                    maxDistance=round(float(max_d), 5),
                    applyNormal=bool(st_apply_normal),
                    minNormal=float(st_min_normal),
                    maxNormal=1e9,
                    stiffness=1.0,
                ))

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
        mass=mass,
        radius=radii,
        friction=friction,
        comp_links=comp,
        stretch_links=stretch,
        local_ranges=local_ranges,
        bend_stiffness=bend_stiff,
        per_particle_filter=per_particle_filter,
        stats=stats,
    )


def _chain_bones(target: list[dict], prefix: str) -> list[str]:
    found = [n["name"] for n in target if n["name"].startswith(prefix + "_")]
    found.sort(key=lambda s: int(s.rsplit("_", 1)[1]))
    return found


def _build_skirt(ids, world, cols, stats) -> dict:
    # Closed 20-col x 6-row pleated tube. Row 0 sits above row 00 pinned to Spine/Pelvis.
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

    def skin_fn(r, c, p):
        if r == 0:
            return dict(bones=[ids["Spine"]], weights=[1.0])
        t = r / 5.0
        w_leg = min(0.32, 0.36 * (t ** 1.4))
        side = float(np.clip(0.5 + p[0] / 0.18, 0.0, 1.0))
        if side >= 0.5:
            return dict(bones=[ids["Spine"], ids["L_Thigh"]], weights=[round(1.0 - w_leg, 5), round(w_leg, 5)])
        return dict(bones=[ids["Spine"], ids["R_Thigh"]], weights=[round(1.0 - w_leg, 5), round(w_leg, 5)])

    def p_filter(_i, p, col):
        # Prevent opposite-side leg capsules from pinching the skirt across the midline.
        if "_L_Thigh" in col["name"] or "_L_Calf" in col["name"]:
            return p[0] > -0.045
        if "_R_Thigh" in col["name"] or "_R_Calf" in col["name"]:
            return p[0] < 0.045
        return True

    return _build_grid_cloth(
        name="Lily_Skirt",
        grid_pos=grid,
        closed=True,
        row_bones=[],
        bone_grid=bone_grid,
        ids=ids,
        world=world,
        skin_fn=skin_fn,
        colliders=skirt_cols,
        gravity=(0.0, -9.81, 0.0),
        damping=0.90,
        substeps=2,
        iterations=2,
        mass=0.14,
        radius_root=0.008,
        radius_tip=0.014,
        friction=0.18,
        comp_stiff=0.055,
        comp_ratio=0.70,
        shear_stiff=0.035,
        stretch_stiff=0.98,
        bend_stiff=0.025,
        range_root=0.025,
        range_tip=0.38,
        apply_normal=True,
        min_normal=-0.010,
        per_particle_filter=p_filter,
        stats=stats,
    )


def _build_sleeve(side: str, pid: int, ids, world, cols, stats) -> dict:
    # Open 7-col x 6-row draped wing panel hanging from the forearm.
    rings = np.array([[world[f"Lily_Sleeve_{pid}_{c}_{r:02}"][:3, 3] for c in range(7)] for r in range(5)])
    top = rings[0] + 0.50 * (rings[0] - rings[1])
    grid = np.concatenate([top[None], rings], axis=0)
    bone_grid = [[f"Lily_Sleeve_{pid}_{c}_{r:02}" for c in range(7)] for r in range(5)]
    fa = f"{side}_Forearm"
    ua = f"{side}_UpperArm"
    ha = f"{side}_Hand"
    sl_cols = [cols["ChestUpper"], cols["ChestMid"], cols["Waist"], cols["Pelvis"],
               cols[ua], cols[fa], cols[ha]]

    def skin_fn(r, _c, _p):
        if r == 0:
            return dict(bones=[ids[fa]], weights=[1.0])
        return dict(bones=[ids[fa]], weights=[1.0])

    return _build_grid_cloth(
        name=f"Lily_Sleeve_{side}",
        grid_pos=grid,
        closed=False,
        row_bones=[],
        bone_grid=bone_grid,
        ids=ids,
        world=world,
        skin_fn=skin_fn,
        colliders=sl_cols,
        gravity=(0.0, -7.5, 0.0),
        damping=0.88,
        substeps=2,
        iterations=2,
        mass=0.12,
        radius_root=0.008,
        radius_tip=0.012,
        friction=0.18,
        comp_stiff=0.080,
        comp_ratio=0.72,
        shear_stiff=0.045,
        stretch_stiff=0.98,
        bend_stiff=0.022,
        range_root=0.030,
        range_tip=0.48,
        apply_normal=False,
        min_normal=-0.012,
        stats=stats,
    )


def _build_veil(ids, world, cols, stats) -> dict:
    # Exact forked continuous mesh from veil_cloth.surface(world): 297 verts, 480 tris.
    pos, tri, _centers, _basis, bindings, _tailrows = veil_cloth.surface(world)
    pos = np.asarray(pos, dtype=float)
    tris = [[int(a), int(b), int(c)] for a, b, c in tri]
    fixed = list(range(veil_cloth.COLS))
    fixed_set = set(fixed)

    # Gradual Head -> Spine2 blend on reference scratch vertices so head glances don't whip the veil.
    y_top = float(pos[0, 1])
    skin = []
    radii = []
    depth_span = max(1e-4, float(np.ptp(pos[:, 1])))
    for i, p in enumerate(pos):
        h = float(np.clip((y_top - p[1]) / veil_cloth.TURN_SPAN, 0.0, 1.0))
        u = h * h * (3.0 - 2.0 * h)
        if i in fixed_set or u <= 1e-4:
            skin.append(dict(bones=[ids["Head"]], weights=[1.0]))
        elif u >= 1.0 - 1e-4:
            skin.append(dict(bones=[ids["Spine2"]], weights=[1.0]))
        else:
            skin.append(dict(bones=[ids["Head"], ids["Spine2"]], weights=[round(1.0 - u, 5), round(u, 5)]))
        d_norm = float(np.clip((pos[:, 1].max() - p[1]) / depth_span, 0.0, 1.0))
        radii.append(0.006 + 0.012 * d_norm)

    veil_cols = [
        cols["HeadCore"], cols["Neck"],
        cols["ChestUpper"], cols["ChestMid"], cols["Waist"], cols["Pelvis"],
        cols["BackUpperGuard"], cols["BackSkirtGuard"],
        cols["L_UpperArmVeil"], cols["R_UpperArmVeil"],
        cols["L_ForearmVeil"], cols["R_ForearmVeil"],
        cols["VeilYokeL"], cols["VeilYokeR"],
        cols["VeilWingL"], cols["VeilWingR"],
        cols["L_ThighSkirt"], cols["R_ThighSkirt"],
        cols["L_CalfSkirt"], cols["R_CalfSkirt"],
    ]

    comp, stretch = [], []
    seen_c, seen_s = set(), set()
    for a, b, c in tris:
        for u, v in ((a, b), (b, c), (c, a)):
            if u in fixed_set and v in fixed_set:
                continue
            _add_link(comp, pos, u, v, 0.70, 0.075, seen_c)
            # Keep vertical/diagonal stretch tight without over-stiffening weft.
            if abs(pos[u, 1] - pos[v, 1]) > 0.02:
                _add_link(stretch, pos, u, v, 1.0, 1.0, seen_s)

    # LocalRange relative to skinned scratch reference buffer (airy billowing trails on fast spins).
    local_ranges = []
    for i, p in enumerate(pos):
        if i in fixed_set:
            continue
        d_norm = float(np.clip((pos[:, 1].max() - p[1]) / depth_span, 0.0, 1.0))
        max_d = 0.030 + 0.65 * (d_norm ** 1.25)
        local_ranges.append(dict(
            particle=i,
            refVertex=i,
            maxDistance=round(max_d, 5),
            applyNormal=True,
            minNormal=-0.012,
            maxNormal=1e9,
            stiffness=1.0,
        ))

    # Map every veil/lace bone except the fixed center clasp Lily_Veil_771_3_00 (shared with bd:Up).
    tri_for_vert: dict[int, int] = {}
    for ti, t in enumerate(tris):
        for v in t:
            tri_for_vert.setdefault(v, ti)
    bone_outputs = []
    for bname, vert in sorted(bindings.items(), key=lambda kv: ids[kv[0]]):
        if bname == "Lily_Veil_771_3_00":
            continue
        bone_outputs.append(dict(bone=ids[bname], triangle=tri_for_vert[int(vert)]))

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
        gravity=(0.0, -8.5, 0.0),
        damping=0.88,
        substeps=2,
        iterations=2,
        mass=0.12,
        radius=radii,
        friction=0.15,
        comp_links=comp,
        stretch_links=stretch,
        local_ranges=local_ranges,
        bend_stiffness=0.015,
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

    # Shared Train & Sash (weighted in BOTH am:Veil and bd:Up hanging tips).
    # Outward normals prevent slicing backward through the skirt/pleats at idle while allowing huge trailing whip.
    cd_train = _build_strands_cloth(
        name="Lily_Train",
        strands=[
            dict(bones=_chain_bones(target, "Lily_Train_361"), parent="Spine", width=0.018,
                 radiusRoot=0.010, radiusTip=0.014, rangeRoot=0.025, rangeTip=0.52,
                 outwardDir=[0.0, 0.0, 1.0], sideHint=[0.0, 0.0, 1.0]),
            dict(bones=_chain_bones(target, "Lily_Train_374"), parent="Spine", width=0.018,
                 radiusRoot=0.010, radiusTip=0.014, rangeRoot=0.025, rangeTip=0.52,
                 outwardDir=[0.0, 0.0, 1.0], sideHint=[0.0, 0.0, 1.0]),
        ],
        ids=ids, world=world,
        colliders=[cols["Waist"], cols["Pelvis"], cols["BackSkirtGuard"],
                   cols["L_ThighSkirt"], cols["R_ThighSkirt"], cols["L_CalfSkirt"], cols["R_CalfSkirt"]],
        gravity=(0.0, -8.5, 0.0), damping=0.86, substeps=2, iterations=2,
        mass=0.14, friction=0.18, comp_stiff=0.09, comp_ratio=0.76, bend_stiff=0.020,
        apply_normal=True, min_normal=-0.008, stats=stats,
    )

    cd_sash = _build_strands_cloth(
        name="Lily_Sash",
        strands=[
            dict(bones=_chain_bones(target, "Lily_Sash_394"), parent="Spine2", width=0.016,
                 radiusRoot=0.009, radiusTip=0.012, rangeRoot=0.020, rangeTip=0.34,
                 outwardDir=[0.0, 0.0, -1.0], sideHint=[0.0, 0.0, 1.0]),
            dict(bones=_chain_bones(target, "Lily_Sash_399"), parent="Spine2", width=0.016,
                 radiusRoot=0.009, radiusTip=0.012, rangeRoot=0.020, rangeTip=0.34,
                 outwardDir=[0.0, 0.0, -1.0], sideHint=[0.0, 0.0, 1.0]),
        ],
        ids=ids, world=world,
        colliders=[cols["ChestUpper"], cols["ChestMid"], cols["Waist"], cols["Pelvis"],
                   cols["FrontSkirtGuard"], cols["L_ThighSkirt"], cols["R_ThighSkirt"]],
        gravity=(0.0, -8.5, 0.0), damping=0.88, substeps=2, iterations=2,
        mass=0.14, friction=0.18, comp_stiff=0.10, comp_ratio=0.78, bend_stiff=0.024,
        apply_normal=True, min_normal=-0.005, stats=stats,
    )

    # Left front braid (496) stays over left clavicle & in front of torso/skirt.
    braid_l_bones = _chain_bones(target, "Lily_Braid_496")
    cd_braid_l = _build_strands_cloth(
        name="Lily_BraidL",
        strands=[dict(
            bones=braid_l_bones, parent="Head", drapeBone="Spine2",
            drapeWeights=[0.45, 0.72, 0.84, 0.90, 0.94, 0.97, 1.0],
            width=0.016, radiusRoot=0.013, radiusTip=0.024,
            rangeRoot=0.018, rangeTip=0.36, outwardDir=[0.0, 0.0, -1.0], sideHint=[0.0, 0.0, 1.0],
        )],
        ids=ids, world=world,
        colliders=[cols["Neck"], cols["ChinGuard"], cols["ShoulderL"],
                   cols["ChestUpper"], cols["ChestMid"], cols["Waist"], cols["Pelvis"],
                   cols["FrontLeftGuard"], cols["FrontSkirtGuard"], cols["L_UpperArm"], cols["L_Forearm"]],
        gravity=(0.0, -9.0, 0.0), damping=0.86, substeps=2, iterations=2,
        mass=0.16, friction=0.22, comp_stiff=0.12, comp_ratio=0.82, bend_stiff=0.025,
        apply_normal=True, min_normal=-0.008, stats=stats,
    )

    # Right back braid (478) stays behind back torso.
    braid_r_bones = _chain_bones(target, "Lily_Hair_478")
    cd_braid_r = _build_strands_cloth(
        name="Lily_BraidR",
        strands=[dict(
            bones=braid_r_bones, parent="Head", drapeBone="Spine2",
            drapeWeights=[0.48, 0.65, 0.78, 0.86, 0.91, 0.95, 0.98],
            width=0.018, radiusRoot=0.016, radiusTip=0.028,
            rangeRoot=0.020, rangeTip=0.40, outwardDir=[0.0, 0.0, 1.0], sideHint=[0.0, 0.0, 1.0],
        )],
        ids=ids, world=world,
        colliders=[cols["HeadCore"], cols["Neck"], cols["ChestUpper"], cols["ChestMid"],
                   cols["Waist"], cols["Pelvis"], cols["BackUpperGuard"], cols["BackSkirtGuard"]],
        gravity=(0.0, -9.0, 0.0), damping=0.86, substeps=2, iterations=2,
        mass=0.16, friction=0.22, comp_stiff=0.12, comp_ratio=0.82, bend_stiff=0.025,
        apply_normal=True, min_normal=-0.008, stats=stats,
    )

    cd_hair_back = _build_strands_cloth(
        name="Lily_HairBack",
        strands=[
            dict(bones=_chain_bones(target, f"Lily_Hair_{rid}"), parent="Head",
                 width=0.015, radiusRoot=0.010, radiusTip=0.014,
                 rangeRoot=0.018, rangeTip=0.28, outwardDir=[0.0, 0.0, 1.0], sideHint=[0.0, 0.0, 1.0])
            for rid in (485, 488, 492)
        ],
        ids=ids, world=world,
        colliders=[cols["HeadCore"], cols["Neck"], cols["ChestUpper"], cols["BackUpperGuard"]],
        gravity=(0.0, -8.5, 0.0), damping=0.87, substeps=2, iterations=2,
        mass=0.14, friction=0.22, comp_stiff=0.12, comp_ratio=0.82, bend_stiff=0.028,
        apply_normal=True, min_normal=-0.008, stats=stats,
    )

    # Align every fringe/side-lock strip normal strictly outward from head center (0, y, 0.035)
    # and enforce minNormal=-0.001 so forehead bangs never sink behind Face.mesh at idle or fast turns.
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
    cd_fringe = _build_strands_cloth(
        name="Lily_Fringe",
        strands=[
            dict(bones=_chain_bones(target, f"Lily_Fringe_{rid}"), parent="Head",
                 width=0.014, radiusRoot=0.006, radiusTip=0.008,
                 rangeRoot=0.006, rangeTip=0.065 if rid in (460, 465, 468, 472, 475, 503) else 0.038,
                 outwardDir=fringe_outward[rid], sideHint=fringe_outward[rid])
            for rid in (458, 460, 463, 465, 468, 472, 475, 494, 503)
        ],
        ids=ids, world=world,
        colliders=[cols["HeadCore"], cols["ForeheadGuard"], cols["FaceGuard"], cols["ChinGuard"]],
        gravity=(0.0, -7.0, 0.0), damping=0.88, substeps=2, iterations=2,
        mass=0.14, friction=0.25, comp_stiff=0.18, comp_ratio=0.84, bend_stiff=0.045,
        apply_normal=True, min_normal=-0.001, stats=stats,
    )

    cd_flowers = _build_strands_cloth(
        name="Lily_Flowers",
        strands=[
            dict(bones=_chain_bones(target, "Lily_Flowers_848"), parent="Head",
                 width=0.015, radiusRoot=0.008, radiusTip=0.010,
                 rangeRoot=0.010, rangeTip=0.18, outwardDir=[0.0, 0.0, 1.0], sideHint=[0.0, 0.0, 1.0], minNormal=-0.004),
            dict(bones=_chain_bones(target, "Lily_Flowers_859"), parent="Head",
                 width=0.015, radiusRoot=0.008, radiusTip=0.010,
                 rangeRoot=0.010, rangeTip=0.18, outwardDir=[0.0, 0.0, 1.0], sideHint=[0.0, 0.0, 1.0], minNormal=-0.004),
            dict(bones=_chain_bones(target, "Lily_Flowers_855"), parent="Head",
                 width=0.014, radiusRoot=0.008, radiusTip=0.010,
                 rangeRoot=0.006, rangeTip=0.045, outwardDir=[0.0, 0.0, 1.0], sideHint=[0.0, 0.0, 1.0], minNormal=-0.003),
            dict(bones=_chain_bones(target, "Lily_Flowers_866"), parent="Head",
                 width=0.014, radiusRoot=0.008, radiusTip=0.010,
                 rangeRoot=0.006, rangeTip=0.045, outwardDir=[0.0, 0.0, 1.0], sideHint=[0.0, 0.0, 1.0], minNormal=-0.003),
        ],
        ids=ids, world=world,
        colliders=[cols["HeadCore"], cols["Neck"], cols["ChestUpper"]],
        gravity=(0.0, -5.5, 0.0), damping=0.89, substeps=2, iterations=2,
        mass=0.14, friction=0.22, comp_stiff=0.16, comp_ratio=0.84, bend_stiff=0.035,
        apply_normal=True, min_normal=-0.004, stats=stats,
    )

    cd_chest_acc = _build_strands_cloth(
        name="Lily_ChestAcc",
        strands=[
            dict(bones=_chain_bones(target, "Lily_Ribbon_404"), parent="Spine2", width=0.014,
                 rangeRoot=0.005, rangeTip=0.025, outwardDir=[0.0, 0.0, -1.0], sideHint=[0.0, 0.0, 1.0], minNormal=-0.001),
            dict(bones=_chain_bones(target, "Lily_Ribbon_410"), parent="Spine2", width=0.014,
                 rangeRoot=0.005, rangeTip=0.025, outwardDir=[0.0, 0.0, -1.0], sideHint=[0.0, 0.0, 1.0], minNormal=-0.001),
            dict(bones=_chain_bones(target, "Lily_Charm_387"), parent="Spine2", width=0.014,
                 rangeRoot=0.008, rangeTip=0.075, outwardDir=[0.0, 0.0, -1.0], sideHint=[0.0, 0.0, 1.0], minNormal=-0.003),
            dict(bones=_chain_bones(target, "Lily_Buckle_416"), parent="Spine2", width=0.014,
                 rangeRoot=0.005, rangeTip=0.020, outwardDir=[0.0, 0.0, -1.0], sideHint=[0.0, 0.0, 1.0], minNormal=-0.001),
        ],
        ids=ids, world=world,
        colliders=[cols["ChestUpper"], cols["ChestMid"], cols["Waist"], cols["FrontChestGuard"]],
        gravity=(0.0, -5.5, 0.0), damping=0.90, substeps=2, iterations=2,
        mass=0.14, friction=0.22, comp_stiff=0.20, comp_ratio=0.86, bend_stiff=0.050,
        apply_normal=True, min_normal=-0.002, stats=stats,
    )

    cd_arm_ribbons = _build_strands_cloth(
        name="Lily_ArmRibbons",
        strands=[
            *[dict(bones=_chain_bones(target, f"Lily_Ribbon_{rid}"), parent="L_UpperArm",
                   width=0.014, rangeRoot=0.015, rangeTip=0.22, sideHint=[0.0, 0.0, 1.0])
              for rid in (515, 519, 523, 527)],
            *[dict(bones=_chain_bones(target, f"Lily_Ribbon_{rid}"), parent="R_UpperArm",
                   width=0.014, rangeRoot=0.015, rangeTip=0.22, sideHint=[0.0, 0.0, 1.0])
              for rid in (531, 535, 539, 543)],
        ],
        ids=ids, world=world,
        colliders=[cols["ChestUpper"], cols["L_UpperArm"], cols["R_UpperArm"]],
        gravity=(0.0, -7.8, 0.0), damping=0.87, substeps=2, iterations=2,
        mass=0.14, friction=0.22, comp_stiff=0.14, comp_ratio=0.82, bend_stiff=0.030,
        apply_normal=False, stats=stats,
    )

    cd_am_charms = _build_strands_cloth(
        name="Lily_AmCharms",
        strands=[
            dict(bones=_chain_bones(target, "Lily_Charm_958"), parent="Spine1", width=0.014, rangeRoot=0.008, rangeTip=0.075, tipOffset=[0.0, -0.045, 0.0]),
            dict(bones=_chain_bones(target, "Lily_Charm_960"), parent="Spine1", width=0.014, rangeRoot=0.008, rangeTip=0.075, tipOffset=[0.0, -0.045, 0.0]),
            dict(bones=_chain_bones(target, "Lily_Charm_962"), parent="L_Forearm", width=0.014, rangeRoot=0.008, rangeTip=0.075, tipOffset=[0.0, -0.045, 0.0]),
        ],
        ids=ids, world=world,
        colliders=[cols["Waist"], cols["L_Forearm"]],
        gravity=(0.0, -9.0, 0.0), damping=0.89, substeps=2, iterations=2,
        mass=0.14, friction=0.22, comp_stiff=0.20, comp_ratio=0.85, bend_stiff=0.055,
        apply_normal=False, stats=stats,
    )

    cd_boot_ribbons = _build_strands_cloth(
        name="Lily_BootRibbons",
        strands=[
            dict(bones=_chain_bones(target, "Lily_Ribbon_949"), parent="L_Calf", width=0.014, rangeRoot=0.008, rangeTip=0.12, sideHint=[0.0, 0.0, 1.0]),
            dict(bones=_chain_bones(target, "Lily_Ribbon_951"), parent="L_Calf", width=0.014, rangeRoot=0.008, rangeTip=0.12, sideHint=[0.0, 0.0, 1.0]),
            dict(bones=_chain_bones(target, "Lily_Ribbon_954"), parent="R_Calf", width=0.014, rangeRoot=0.008, rangeTip=0.12, sideHint=[0.0, 0.0, 1.0]),
            dict(bones=_chain_bones(target, "Lily_Ribbon_956"), parent="R_Calf", width=0.014, rangeRoot=0.008, rangeTip=0.12, sideHint=[0.0, 0.0, 1.0]),
        ],
        ids=ids, world=world,
        colliders=[cols["L_Calf"], cols["R_Calf"]],
        gravity=(0.0, -8.0, 0.0), damping=0.88, substeps=2, iterations=2,
        mass=0.14, friction=0.22, comp_stiff=0.18, comp_ratio=0.84, bend_stiff=0.045,
        apply_normal=False, stats=stats,
    )

    parts = {
        # Share identical deterministic Skirt/Train/Sash ClothDatas across every part that weights them
        # so cross-part seams remain welded whether Master transforms are per-part or shared.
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
    # Validate complete bone coverage (all 403 Lily_* physics bones minus 3 rigid seam anchors).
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
