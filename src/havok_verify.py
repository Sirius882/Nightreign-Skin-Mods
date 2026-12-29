"""Offline Verlet physics & contract verifier for Lily's Havok hk_2018.1.0-r1 cloth spec.

Mirrors nightreign.exe's hclSimulateOperator semantics (per docs/运行时物理实现.md §3.3):
  - World-space simulation (transferMotion disabled unless specified)
  - Effective damping per substep: pow(1 - globalDampingPerSecond, subDt)
  - Linearly interpolated fixed/reference positions and colliders across substeps
  - Constraint order: LocalRange -> CompressibleLink -> BendStiffness -> StretchLink

Checks EVERY triangle edge (warp, weft, AND diagonal) for both stretching and collapsing,
plus silhouette health (skirt hoop radius, veil lace width, sleeve cuff attachment),
braid front/back side discipline, and forehead/chest inward-sink bounds.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from secondary import world_matrices
import veil_cloth


def _bone_poses(nodes: list[dict], root_pos: np.ndarray, root_yaw: float, head_yaw: float = 0.0, head_pitch: float = 0.0) -> list[np.ndarray]:
    n = len(nodes)
    mats = [np.eye(4) for _ in range(n)]
    r_root = Rotation.from_euler("y", root_yaw).as_matrix()
    r_head = Rotation.from_euler("yx", [head_yaw, head_pitch]).as_matrix()
    for i, b in enumerate(nodes):
        loc = np.eye(4)
        loc[:3, :3] = Rotation.from_quat(b["rotation"]).as_matrix()
        loc[:3, 3] = b["translation"]
        if i == 0:
            loc[:3, :3] = r_root @ loc[:3, :3]
            loc[:3, 3] = root_pos + r_root @ loc[:3, 3]
        elif b["name"] == "Head":
            loc[:3, :3] = loc[:3, :3] @ r_head
        par = b["parent"]
        mats[i] = loc if par < 0 else mats[par] @ loc
    return mats


def _collider_closest(p: np.ndarray, col_type: str, a: np.ndarray, b: np.ndarray, ra: float, rb: float) -> tuple[np.ndarray, float, float]:
    if col_type == "sphere":
        v = p - a
        d = float(np.linalg.norm(v))
        return a, d - ra, ra
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-10:
        d = float(np.linalg.norm(p - a))
        return a, d - max(ra, rb), max(ra, rb)
    t = float(np.clip(((p - a) @ ab) / denom, 0.0, 1.0))
    q = a + t * ab
    r = ra + t * (rb - ra) if col_type == "tapered" else ra
    d = float(np.linalg.norm(p - q))
    return q, d - r, r


def _build_scenario(name: str, nodes: list[dict], dt: float = 1.0 / 60.0):
    frames = []
    if name == "idle":
        for _ in range(120):
            frames.append((np.zeros(3), 0.0, 0.0, 0.0))
    elif name == "sprint":
        z = 0.0
        for f in range(90):
            v = min(6.8, 6.8 * f / 12.0)
            z -= v * dt
            frames.append((np.array([0.0, 0.0, z]), 0.0, 0.0, 0.0))
    elif name == "turn180":
        z = 0.0
        yaw = 0.0
        for f in range(90):
            if f < 25:
                v = 6.5 * min(1.0, f / 8.0)
                z -= v * dt
            elif f < 40:
                t = (f - 25) / 15.0
                yaw = -math.pi * t
                v = 6.5 * (1.0 - 0.5 * t)
                z -= v * math.cos(yaw) * dt
            else:
                yaw = -math.pi
                v = 6.5 * min(1.0, (f - 40) / 10.0)
                z += v * dt
            frames.append((np.array([0.0, 0.0, z]), yaw, 0.0, 0.0))
    elif name == "jump_land":
        y = 0.0
        vy = 0.0
        z = 0.0
        for f in range(90):
            z -= 4.0 * dt
            if f == 12:
                vy = 5.4
            if f >= 12:
                vy -= 14.0 * dt
                y += vy * dt
                if y <= 0.0:
                    y = 0.0
                    vy = 0.0
            frames.append((np.array([0.0, y, z]), 0.0, 0.0, 0.0))
    elif name == "head_turn":
        for f in range(90):
            phase = f / 90.0 * 2.0 * math.pi
            hy = math.radians(35.0) * math.sin(phase)
            hp = math.radians(20.0) * math.sin(phase * 2.0)
            frames.append((np.zeros(3), 0.0, hy, hp))
    elif name == "waterfowl":
        pos = np.zeros(3)
        yaw = 0.0
        for f in range(120):
            if 10 <= f < 35:
                yaw += math.radians(18.0)
                pos += np.array([math.sin(yaw), 0.0, -math.cos(yaw)]) * (7.5 * dt)
            elif 42 <= f < 66:
                yaw -= math.radians(22.0)
                pos += np.array([math.sin(yaw), 0.0, -math.cos(yaw)]) * (8.2 * dt)
            elif 72 <= f < 96:
                yaw += math.radians(24.0)
                pos += np.array([math.sin(yaw), 0.0, -math.cos(yaw)]) * (6.8 * dt)
            elif f < 10:
                pos[2] -= 5.0 * dt
            y_off = 0.45 * math.sin(math.pi * min(1.0, max(0.0, (f - 10) / 86.0))) if 10 <= f <= 96 else 0.0
            frames.append((np.array([pos[0], y_off, pos[2]]), yaw, 0.0, 0.0))
    else:
        raise ValueError(name)
    return [_bone_poses(nodes, *fr) for fr in frames]


def _all_tri_edges(pos: np.ndarray, tris: list[list[int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seen = set()
    ea, eb, rl = [], [], []
    for a, b, c in tris:
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            if key in seen:
                continue
            d = float(np.linalg.norm(pos[v] - pos[u]))
            if d < 1e-5:
                continue
            seen.add(key)
            ea.append(u)
            eb.append(v)
            rl.append(d)
    return np.asarray(ea, dtype=int), np.asarray(eb, dtype=int), np.asarray(rl, dtype=float)


def _veil_tail_width(pos: np.ndarray, start_row: int = 12) -> float:
    # tail 0 starts right after crown (9*13=117 verts), 18 rows x 5 cols each (row 0 shared).
    w_list = []
    for tail in (0, 1):
        base = 117 + tail * 18 * 5
        for r in range(start_row - 1, 18):
            i_l = base + r * 5
            i_r = i_l + 4
            w_list.append(float(np.linalg.norm(pos[i_r] - pos[i_l])))
    return float(np.mean(w_list))


def _skirt_hem_radius(pos: np.ndarray) -> float:
    hem = pos[100:120]
    ctr = hem.mean(axis=0)
    return float(np.mean(np.linalg.norm(hem - ctr, axis=1)))


def _simulate_cd(cd: dict, sc_name: str, bind_inv: list[np.ndarray], frames: list[list[np.ndarray]], ids: dict[str, int], dt: float = 1.0 / 60.0) -> dict:
    pos = np.asarray(cd["positions"], dtype=float)
    pos0_ref = pos.copy()
    prev = pos.copy()
    n_p = len(pos)
    fixed_set = set(cd["fixedParticles"])
    inv_mass = np.array([0.0 if i in fixed_set else 1.0 / cd["masses"][i] for i in range(n_p)], dtype=float)
    radii = np.asarray(cd["radii"], dtype=float)
    grav = np.asarray(cd["gravity"], dtype=float)
    damp_sec = float(cd["globalDampingPerSecond"])
    substeps = max(1, int(cd["subSteps"]))
    iters = max(1, int(cd["solveIterations"]))
    sub_dt = dt / substeps
    eff_damp = 1.0 if damp_sec <= 0.0 else (0.0 if damp_sec >= 1.0 else (1.0 - damp_sec) ** sub_dt)

    ea, eb, edge_rest = _all_tri_edges(pos0_ref, cd["triangles"])
    veil_w0 = _veil_tail_width(pos0_ref) if cd["name"] == "Lily_Veil" else 1.0
    skirt_r0 = _skirt_hem_radius(pos0_ref) if cd["name"] == "Lily_Skirt" else 1.0

    skin_items = []
    for sv in cd["skinVertices"]:
        bs = sv["bones"]
        ws = np.asarray(sv["weights"], dtype=float)
        ws = ws / ws.sum()
        skin_items.append((bs, ws))
    local_ref = [[(b, bind_inv[b][:3, :3] @ pos[i] + bind_inv[b][:3, 3]) for b in bs]
                 for i, (bs, _ws) in enumerate(skin_items)]

    def skin_at(pose):
        out = np.empty_like(pos)
        for i, ((_bs, ws), lrs) in enumerate(zip(skin_items, local_ref)):
            acc = np.zeros(3)
            for (b, lp), w in zip(lrs, ws):
                m = pose[b]
                acc += w * (m[:3, :3] @ lp + m[:3, 3])
            out[i] = acc
        return out

    col_local = []
    for col in cd["colliders"]:
        bi = col["bone"]
        inv = bind_inv[bi]
        a_l = inv[:3, :3] @ np.asarray(col["a"], dtype=float) + inv[:3, 3]
        b_l = inv[:3, :3] @ np.asarray(col["b"], dtype=float) + inv[:3, 3]
        col_local.append((bi, col["type"], a_l, b_l, float(col["radiusA"]), float(col["radiusB"])))

    def cols_at(pose):
        return [(ct, pose[bi][:3, :3] @ al + pose[bi][:3, 3],
                 pose[bi][:3, :3] @ bl + pose[bi][:3, 3], ra, rb)
                for bi, ct, al, bl, ra, rb in col_local]

    masks = cd["collisionMasks"]
    comp = [(lk["a"], lk["b"], lk["restLength"], lk["restLength"] * lk["compressionRatio"], lk["stiffness"])
            for lk in cd["compressibleLinks"]]
    stretch = [(lk["a"], lk["b"], lk["restLength"], lk["stiffness"])
               for lk in cd["stretchLinks"]]
    lranges = [(lr["particle"], lr["refVertex"], lr["maxDistance"], bool(lr.get("applyNormal")), float(lr["minNormal"]))
               for lr in cd["localRanges"]]
    bend = []
    for bl in cd["bendLinks"]:
        a, b, c, d = bl["a"], bl["b"], bl["c"], bl["d"]
        pA, pB, pC, pD = pos[a], pos[b], pos[c], pos[d]
        cdv = pD - pC
        cd2 = float(cdv @ cdv)
        if cd2 < 1e-8:
            continue
        tA = float((pA - pC) @ cdv) / cd2
        tB = float((pB - pC) @ cdv) / cd2
        eA = float(np.linalg.norm((pA - pC) - tA * cdv))
        eB = float(np.linalg.norm((pB - pC) - tB * cdv))
        if eA < 1e-5 or eB < 1e-5:
            continue
        wA = eB / (eA + eB)
        wB = eA / (eA + eB)
        wC = -(wA * (1.0 - tA) + wB * (1.0 - tB))
        wD = -(wA * tA + wB * tB)
        bend.append((a, b, c, d, wA, wB, wC, wD, min(0.25, abs(bl["stiffness"]))))

    pre_normals = np.asarray(cd["normals"], dtype=float)

    def skin_normals_at(pose):
        out = np.empty_like(pre_normals)
        for i, (bs, ws) in enumerate(skin_items):
            acc = np.zeros(3)
            for b, w in zip(bs, ws):
                acc += w * (pose[b][:3, :3] @ (bind_inv[b][:3, :3] @ pre_normals[i]))
            nl = float(np.linalg.norm(acc))
            out[i] = acc / nl if nl > 1e-6 else pre_normals[i]
        return out

    prev_ref = skin_at(frames[0])
    prev_ref_n = skin_normals_at(frames[0])
    prev_cols = cols_at(frames[0])

    max_edge_ratio = 1.0
    min_edge_ratio = 1.0
    min_veil_w_ratio = 1.0
    min_skirt_r_ratio = 1.0
    max_row1_disp = 0.0
    max_disp_from_ref = 0.0
    max_pen = 0.0
    max_back_sink = 0.0
    side_violations = 0
    spine2_idx = ids["Spine2"]
    head_idx = ids["Head"]

    for f_idx, pose in enumerate(frames[1:], start=1):
        curr_ref = skin_at(pose)
        curr_ref_n = skin_normals_at(pose)
        curr_cols = cols_at(pose)
        for s in range(substeps):
            alpha = (s + 1) / substeps
            ref_s = (1.0 - alpha) * prev_ref + alpha * curr_ref
            ref_n_s = (1.0 - alpha) * prev_ref_n + alpha * curr_ref_n
            vel = (pos - prev) * eff_damp
            prev = pos.copy()
            for i in range(n_p):
                if inv_mass[i] == 0.0:
                    pos[i] = ref_s[i]
                else:
                    pos[i] = pos[i] + vel[i] + grav * (sub_dt * sub_dt)

            for i in range(n_p):
                m = masks[i]
                if m == 0 or inv_mass[i] == 0.0:
                    continue
                r = radii[i]
                for k in range(len(col_local)):
                    if not (m & (1 << k)):
                        continue
                    ct, a0, b0, ra, rb = prev_cols[k]
                    _, a1, b1, _, _ = curr_cols[k]
                    ak = (1.0 - alpha) * a0 + alpha * a1
                    bk = (1.0 - alpha) * b0 + alpha * b1
                    q, sd, _rc = _collider_closest(pos[i], ct, ak, bk, ra, rb)
                    if sd < r:
                        pen = r - sd
                        n = pos[i] - q
                        nl = float(np.linalg.norm(n))
                        pos[i] += (n / nl if nl > 1e-6 else np.array([0.0, 0.0, 1.0])) * pen
                        if f_idx > 15 and pen > max_pen:
                            max_pen = pen

            # Constraint solve: LocalRange -> Compressible -> Bend -> Stretch.
            for _ in range(iters):
                for p_i, rv_i, md, app_n, min_n in lranges:
                    if inv_mass[p_i] == 0.0:
                        continue
                    rv = ref_s[rv_i]
                    dx = pos[p_i, 0] - rv[0]
                    dy = pos[p_i, 1] - rv[1]
                    dz = pos[p_i, 2] - rv[2]
                    if app_n:
                        nx, ny, nz = ref_n_s[rv_i]
                        nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
                        if nlen > 1e-6:
                            inv_n = 1.0 / nlen
                            nx *= inv_n; ny *= inv_n; nz *= inv_n
                            proj = dx * nx + dy * ny + dz * nz
                            if proj < min_n:
                                push = min_n - proj
                                dx += nx * push; dy += ny * push; dz += nz * push
                                pos[p_i, 0] = rv[0] + dx
                                pos[p_i, 1] = rv[1] + dy
                                pos[p_i, 2] = rv[2] + dz
                    dl = math.sqrt(dx * dx + dy * dy + dz * dz)
                    if dl > md and dl > 1e-8:
                        sc = md / dl
                        pos[p_i, 0] = rv[0] + dx * sc
                        pos[p_i, 1] = rv[1] + dy * sc
                        pos[p_i, 2] = rv[2] + dz * sc

                for a, b, rest, comp_l, stf in comp:
                    wa, wb = inv_mass[a], inv_mass[b]
                    wsum = wa + wb
                    if wsum == 0.0:
                        continue
                    dx = pos[b, 0] - pos[a, 0]
                    dy = pos[b, 1] - pos[a, 1]
                    dz = pos[b, 2] - pos[a, 2]
                    dl = math.sqrt(dx * dx + dy * dy + dz * dz)
                    if dl < 1e-8:
                        continue
                    target = rest if dl > rest else (comp_l if dl < comp_l else dl)
                    if target != dl:
                        # Havok stores mass-weighted stiffness (stf = k * m_avg) across CompressibleLink/StandardLink.
                        k_eff = min(1.0, stf * (0.5 * wsum))
                        fac = (dl - target) / dl * k_eff / wsum
                        pos[a, 0] += wa * dx * fac; pos[a, 1] += wa * dy * fac; pos[a, 2] += wa * dz * fac
                        pos[b, 0] -= wb * dx * fac; pos[b, 1] -= wb * dy * fac; pos[b, 2] -= wb * dz * fac

                for a, b, c, d, wA, wB, wC, wD, bs in bend:
                    wa, wb, wc, wd = inv_mass[a], inv_mass[b], inv_mass[c], inv_mass[d]
                    denom = wa * wA * wA + wb * wB * wB + wc * wC * wC + wd * wD * wD
                    if denom < 1e-10:
                        continue
                    cvx = wA * pos[a, 0] + wB * pos[b, 0] + wC * pos[c, 0] + wD * pos[d, 0]
                    cvy = wA * pos[a, 1] + wB * pos[b, 1] + wC * pos[c, 1] + wD * pos[d, 1]
                    cvz = wA * pos[a, 2] + wB * pos[b, 2] + wC * pos[c, 2] + wD * pos[d, 2]
                    if cvx * cvx + cvy * cvy + cvz * cvz > 0.0016:
                        fac = min(0.2, bs) / denom * 0.25
                        pos[a, 0] -= wa * wA * cvx * fac; pos[a, 1] -= wa * wA * cvy * fac; pos[a, 2] -= wa * wA * cvz * fac
                        pos[b, 0] -= wb * wB * cvx * fac; pos[b, 1] -= wb * wB * cvy * fac; pos[b, 2] -= wb * wB * cvz * fac
                        pos[c, 0] -= wc * wC * cvx * fac; pos[c, 1] -= wc * wC * cvy * fac; pos[c, 2] -= wc * wC * cvz * fac
                        pos[d, 0] -= wd * wD * cvx * fac; pos[d, 1] -= wd * wD * cvy * fac; pos[d, 2] -= wd * wD * cvz * fac

                for a, b, rest, stf in stretch:
                    wa, wb = inv_mass[a], inv_mass[b]
                    wsum = wa + wb
                    if wsum == 0.0:
                        continue
                    dx = pos[b, 0] - pos[a, 0]
                    dy = pos[b, 1] - pos[a, 1]
                    dz = pos[b, 2] - pos[a, 2]
                    dl = math.sqrt(dx * dx + dy * dy + dz * dz)
                    if dl > rest and dl > 1e-8:
                        fac = (dl - rest) / dl * stf / wsum
                        pos[a, 0] += wa * dx * fac; pos[a, 1] += wa * dy * fac; pos[a, 2] += wa * dz * fac
                        pos[b, 0] -= wb * dx * fac; pos[b, 1] -= wb * dy * fac; pos[b, 2] -= wb * dz * fac

        prev_ref = curr_ref
        prev_ref_n = curr_ref_n
        prev_cols = curr_cols

        if not np.isfinite(pos).all():
            return {"ok": False, "error": f"NaN/Inf at frame {f_idx}"}

        # Check ALL triangle edges (warp, weft, AND diagonal).
        el = np.linalg.norm(pos[eb] - pos[ea], axis=1)
        ratios = el / edge_rest
        rmx = float(ratios.max())
        rmn = float(ratios.min())
        if rmx > max_edge_ratio:
            max_edge_ratio = rmx
        if rmn < min_edge_ratio:
            min_edge_ratio = rmn

        disp_vec = np.linalg.norm(pos - curr_ref, axis=1)
        disp = float(disp_vec.max())
        if disp > max_disp_from_ref:
            max_disp_from_ref = disp

        if cd["name"].startswith("Lily_Sleeve_"):
            r1 = float(disp_vec[7:14].max())
            if r1 > max_row1_disp:
                max_row1_disp = r1
        elif cd["name"] == "Lily_Skirt":
            rr = _skirt_hem_radius(pos) / max(1e-4, skirt_r0)
            if rr < min_skirt_r_ratio:
                min_skirt_r_ratio = rr
            r1 = float(disp_vec[20:40].max())
            if r1 > max_row1_disp:
                max_row1_disp = r1
        elif cd["name"] == "Lily_Veil":
            wr = _veil_tail_width(pos) / max(1e-4, veil_w0)
            if wr < min_veil_w_ratio:
                min_veil_w_ratio = wr
            r1 = float(disp_vec[13:26].max())
            if r1 > max_row1_disp:
                max_row1_disp = r1

        if cd["name"] in ("Lily_BraidL", "Lily_BraidR"):
            sp_inv = np.linalg.inv(pose[spine2_idx] @ bind_inv[spine2_idx])
            for pi in range(max(4, n_p - 8), n_p):
                loc = sp_inv[:3, :3] @ pos[pi] + sp_inv[:3, 3]
                if cd["name"] == "Lily_BraidL" and loc[2] > 0.02:
                    side_violations += 1
                if cd["name"] == "Lily_BraidR" and loc[2] < -0.02:
                    side_violations += 1
        elif cd["name"] in ("Lily_Fringe", "Lily_ChestAcc", "Lily_Sash"):
            # Measure true inward sink opposite each particle's outward normal (matches minNormal).
            for pi in range(n_p):
                if inv_mass[pi] == 0.0:
                    continue
                sink = -float((pos[pi] - curr_ref[pi]) @ curr_ref_n[pi])
                if sink > max_back_sink:
                    max_back_sink = sink
            # Also explicitly verify front-facing forehead bangs (458/463/494) never sink +Z behind Face.mesh.
            if cd["name"] == "Lily_Fringe":
                ref_inv = np.linalg.inv(pose[head_idx] @ bind_inv[head_idx])
                for pi in range(n_p):
                    if inv_mass[pi] == 0.0:
                        continue
                    if pre_normals[pi, 2] > -0.70 or pos0_ref[pi, 1] < 1.56:
                        continue
                    loc_p = ref_inv[:3, :3] @ pos[pi] + ref_inv[:3, 3]
                    loc_r = ref_inv[:3, :3] @ curr_ref[pi] + ref_inv[:3, 3]
                    zs = float(loc_p[2] - loc_r[2])
                    if zs > max_back_sink:
                        max_back_sink = zs

    final_disp = float(np.linalg.norm(pos - prev_ref, axis=1).max())
    final_med = float(np.median(np.linalg.norm(pos - prev_ref, axis=1)))

    # Strict scenario-aware limits so shattered/detached/taffy geometry can NEVER pass silently.
    stretch_lim = 1.12 if sc_name == "idle" else (1.24 if sc_name in ("sprint", "head_turn") else 1.38)
    collapse_lim = 0.65 if sc_name == "idle" else 0.42
    idle_sag_lim = 0.45 if cd["name"] == "Lily_Veil" else (0.14 if cd["name"] == "Lily_Skirt" else (0.20 if cd["name"].startswith("Lily_Sleeve_") else 0.30))
    sag_ok = (final_disp <= idle_sag_lim) if sc_name == "idle" else True
    sink_ok = (max_back_sink < 0.004) if cd["name"] in ("Lily_Fringe", "Lily_ChestAcc") else (max_back_sink < 0.025 if cd["name"] == "Lily_Sash" else True)
    sil_ok = True
    if cd["name"] == "Lily_Skirt":
        sil_ok = min_skirt_r_ratio >= 0.65 and max_row1_disp <= 0.08
    elif cd["name"] == "Lily_Veil":
        sil_ok = min_veil_w_ratio >= 0.60 and max_row1_disp <= 0.06
    elif cd["name"].startswith("Lily_Sleeve_"):
        sil_ok = max_row1_disp <= 0.08
    ok = (max_edge_ratio <= stretch_lim) and (min_edge_ratio >= collapse_lim) and sag_ok and (side_violations == 0) and sink_ok and sil_ok
    return {
        "ok": ok,
        "maxEdgeRatio": round(max_edge_ratio, 4),
        "minEdgeRatio": round(min_edge_ratio, 4),
        "maxDispFromRef": round(max_disp_from_ref, 4),
        "finalMaxDisp": round(final_disp, 4),
        "finalMedianDisp": round(final_med, 4),
        "maxPenetration": round(max_pen, 4),
        "maxBackSink": round(max_back_sink, 4),
        "sideViolations": side_violations,
        "minSkirtR": round(min_skirt_r_ratio, 3),
        "minVeilW": round(min_veil_w_ratio, 3),
        "maxRow1Disp": round(max_row1_disp, 4),
    }


def run_all(spec_path: Path, skeleton_path: Path, out_path: Path | None = None) -> dict:
    spec = json.loads(spec_path.read_text("utf-8"))
    nodes = json.loads(skeleton_path.read_text("utf-8"))
    ids = {b["name"]: i for i, b in enumerate(nodes)}
    world = world_matrices(nodes)
    bind_inv = [np.linalg.inv(world[b["name"]]) for b in nodes]

    cds = []
    seen = set()
    for part in spec["parts"]:
        for cd in part["clothDatas"]:
            if cd["name"] not in seen:
                seen.add(cd["name"])
                cds.append(cd)

    scenarios = ("idle", "sprint", "turn180", "jump_land", "head_turn", "waterfowl")
    frame_sets = {sc: _build_scenario(sc, nodes) for sc in scenarios}
    report = {"scenarios": list(scenarios), "clothDatas": {}, "allOk": True}

    print("name               ok    idle(sag,str,minE)     sprint(disp,str)   wf(disp,str,minE,sv,sink)  sil")
    for cd in cds:
        res = {}
        cd_ok = True
        for sc in scenarios:
            r = _simulate_cd(cd, sc, bind_inv, frame_sets[sc], ids)
            res[sc] = r
            if not r.get("ok"):
                cd_ok = False
        report["clothDatas"][cd["name"]] = {"ok": cd_ok, "results": res}
        if not cd_ok:
            report["allOk"] = False
        sil = ""
        if cd["name"] == "Lily_Skirt":
            sil = f"r={res['waterfowl']['minSkirtR']:.2f},r1={res['waterfowl']['maxRow1Disp']:.3f}"
        elif cd["name"] == "Lily_Veil":
            sil = f"w={res['waterfowl']['minVeilW']:.2f},r1={res['waterfowl']['maxRow1Disp']:.3f}"
        elif cd["name"].startswith("Lily_Sleeve_"):
            sil = f"r1={res['waterfowl']['maxRow1Disp']:.3f}"
        print(
            f"{cd['name']:18s} {str(cd_ok):5s} "
            f"({res['idle']['finalMaxDisp']:.3f},{res['idle']['maxEdgeRatio']:.3f},{res['idle']['minEdgeRatio']:.2f})  "
            f"({res['sprint']['maxDispFromRef']:.3f},{res['sprint']['maxEdgeRatio']:.3f})    "
            f"({res['waterfowl']['maxDispFromRef']:.3f},{res['waterfowl']['maxEdgeRatio']:.3f},{res['waterfowl']['minEdgeRatio']:.2f},{res['waterfowl']['sideViolations']},{res['waterfowl']['maxBackSink']:.3f})  "
            f"{sil}"
        )

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", type=Path)
    ap.add_argument("skeleton", type=Path)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    rep = run_all(args.spec, args.skeleton, args.output)
    if not rep["allOk"]:
        raise SystemExit(1)
