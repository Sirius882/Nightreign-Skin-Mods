"""Offline Verlet physics & contract verifier for Lily's Havok hk_2018.1.0-r1 cloth spec.

Mirrors nightreign.exe's hclSimulateOperator semantics (per docs/运行时物理实现.md §3.3):
  - World-space simulation (transferMotion disabled unless specified)
  - Effective damping per substep: pow(1 - globalDampingPerSecond, subDt)
  - Linearly interpolated fixed/reference positions and colliders across substeps
  - Constraint order: LocalRange -> CompressibleLink -> BendStiffness -> StretchLink
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from secondary import world_matrices


def _bone_poses(nodes: list[dict], root_pos: np.ndarray, root_yaw: float, head_yaw: float = 0.0, head_pitch: float = 0.0) -> list[np.ndarray]:
    """Compute world 4x4 matrices for all 556 bones with simple root & head transforms."""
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
    """Return (closest_point, signed_dist, radius_at_closest)."""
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
        # Accelerate to 6.8 m/s forward (-Z) and hold.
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
        # Rapid triple-flurry multi-spin + dash-slash motion (720 deg/s yaw bursts & 7.5 m/s surges).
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
            # Smooth landing deceleration after each flurry
            y_off = 0.45 * math.sin(math.pi * min(1.0, max(0.0, (f - 10) / 86.0))) if 10 <= f <= 96 else 0.0
            frames.append((np.array([pos[0], y_off, pos[2]]), yaw, 0.0, 0.0))
    else:
        raise ValueError(name)
    return [_bone_poses(nodes, *fr) for fr in frames]


def _simulate_cd(cd: dict, bind_inv: list[np.ndarray], frames: list[list[np.ndarray]], ids: dict[str, int], dt: float = 1.0 / 60.0) -> dict:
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
    # Exact formula verified from nightreign.exe 0x01778381:
    eff_damp = 1.0 if damp_sec <= 0.0 else (0.0 if damp_sec >= 1.0 else (1.0 - damp_sec) ** sub_dt)

    # Precompute reference local positions for skinning.
    skin_items = []
    for sv in cd["skinVertices"]:
        bs = sv["bones"]
        ws = np.asarray(sv["weights"], dtype=float)
        ws = ws / ws.sum()
        skin_items.append((bs, ws))
    local_ref = []
    for i, (bs, _ws) in enumerate(skin_items):
        local_ref.append([(b, bind_inv[b][:3, :3] @ pos[i] + bind_inv[b][:3, 3]) for b in bs])

    def skin_at(pose):
        out = np.empty_like(pos)
        for i, ((bs, ws), lrs) in enumerate(zip(skin_items, local_ref)):
            acc = np.zeros(3)
            for (b, lp), w in zip(lrs, ws):
                m = pose[b]
                acc += w * (m[:3, :3] @ lp + m[:3, 3])
            out[i] = acc
        return out

    # Precompute collider local endpoints.
    col_local = []
    for col in cd["colliders"]:
        bi = col["bone"]
        inv = bind_inv[bi]
        a_l = inv[:3, :3] @ np.asarray(col["a"], dtype=float) + inv[:3, 3]
        b_l = inv[:3, :3] @ np.asarray(col["b"], dtype=float) + inv[:3, 3]
        col_local.append((bi, col["type"], a_l, b_l, float(col["radiusA"]), float(col["radiusB"])))

    def cols_at(pose):
        out = []
        for bi, ctype, al, bl, ra, rb in col_local:
            m = pose[bi]
            out.append((ctype, m[:3, :3] @ al + m[:3, 3], m[:3, :3] @ bl + m[:3, 3], ra, rb))
        return out

    masks = cd["collisionMasks"]
    comp = cd["compressibleLinks"]
    stretch = cd["stretchLinks"]
    lranges = cd["localRanges"]
    # Precompute bend hinges.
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
        bend.append((a, b, c, d, wA, wB, wC, wD, min(0.25, abs(bl["stiffness"])), (wA * pA + wB * pB + wC * pC + wD * pD)))

    pre_normals = np.asarray(cd["normals"], dtype=float)
    prev_ref = skin_at(frames[0])
    prev_cols = cols_at(frames[0])
    max_stretch_ratio = 1.0
    max_disp_from_ref = 0.0
    max_pen = 0.0
    max_back_sink = 0.0
    side_violations = 0
    spine2_idx = ids["Spine2"]
    head_idx = ids["Head"]

    def skin_normals_at(pose):
        out = np.empty_like(pre_normals)
        for i, ((bs, ws), _lrs) in enumerate(zip(skin_items, local_ref)):
            acc = np.zeros(3)
            for b, w in zip(bs, ws):
                acc += w * (pose[b][:3, :3] @ (bind_inv[b][:3, :3] @ pre_normals[i]))
            nl = float(np.linalg.norm(acc))
            out[i] = acc / nl if nl > 1e-6 else pre_normals[i]
        return out

    prev_ref_n = skin_normals_at(frames[0])

    for f_idx, pose in enumerate(frames[1:], start=1):
        curr_ref = skin_at(pose)
        curr_ref_n = skin_normals_at(pose)
        curr_cols = cols_at(pose)
        for s in range(substeps):
            alpha = (s + 1) / substeps
            ref_s = (1.0 - alpha) * prev_ref + alpha * curr_ref
            ref_n_s = (1.0 - alpha) * prev_ref_n + alpha * curr_ref_n
            # Verlet integrate.
            vel = (pos - prev) * eff_damp
            prev = pos.copy()
            for i in range(n_p):
                if inv_mass[i] == 0.0:
                    pos[i] = ref_s[i]
                else:
                    pos[i] = pos[i] + vel[i] + grav * (sub_dt * sub_dt)

            # Collisions.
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
                    q, sd, rc = _collider_closest(pos[i], ct, ak, bk, ra, rb)
                    if sd < r:
                        pen = r - sd
                        n = pos[i] - q
                        nl = float(np.linalg.norm(n))
                        pos[i] += (n / nl if nl > 1e-6 else np.array([0.0, 0.0, 1.0])) * pen
                        if f_idx > 15 and pen > max_pen:
                            max_pen = pen

            # Constraint solve: LocalRange -> Compressible -> Bend -> Stretch.
            for _ in range(iters):
                for lr in lranges:
                    p_i = lr["particle"]
                    if inv_mass[p_i] == 0.0:
                        continue
                    rv = ref_s[lr["refVertex"]]
                    dvec = pos[p_i] - rv
                    if lr.get("applyNormal"):
                        nv = ref_n_s[lr["refVertex"]]
                        nlen = float(np.linalg.norm(nv))
                        if nlen > 1e-6:
                            nu = nv / nlen
                            proj = float(dvec @ nu)
                            min_n = float(lr["minNormal"])
                            if proj < min_n:
                                dvec = dvec + nu * (min_n - proj)
                                pos[p_i] = rv + dvec
                    dl = float(np.linalg.norm(dvec))
                    md = lr["maxDistance"]
                    if dl > md and dl > 1e-8:
                        pos[p_i] = rv + dvec * (md / dl)

                for lk in comp:
                    a, b = lk["a"], lk["b"]
                    wa, wb = inv_mass[a], inv_mass[b]
                    wsum = wa + wb
                    if wsum == 0.0:
                        continue
                    dv = pos[b] - pos[a]
                    dl = float(np.linalg.norm(dv))
                    if dl < 1e-8:
                        continue
                    rest = lk["restLength"]
                    comp_l = rest * lk["compressionRatio"]
                    target = rest if dl > rest else (comp_l if dl < comp_l else dl)
                    if target != dl:
                        corr = dv * ((dl - target) / dl * lk["stiffness"] / wsum)
                        pos[a] += wa * corr
                        pos[b] -= wb * corr

                for a, b, c, d, wA, wB, wC, wD, bs, _rest_v in bend:
                    if bs <= 0.0:
                        continue
                    # Simplified position-based Laplacian damping towards flat hinge.
                    wa, wb, wc, wd = inv_mass[a], inv_mass[b], inv_mass[c], inv_mass[d]
                    denom = wa * wA * wA + wb * wB * wB + wc * wC * wC + wd * wD * wD
                    if denom < 1e-10:
                        continue
                    cv = wA * pos[a] + wB * pos[b] + wC * pos[c] + wD * pos[d]
                    # Only gently damp extreme spikes (full rest-curvature needs Havok's exact Jacobian).
                    cl = float(np.linalg.norm(cv))
                    if cl > 0.04:
                        corr = cv * (min(0.2, bs) / denom * 0.25)
                        pos[a] -= wa * wA * corr
                        pos[b] -= wb * wB * corr
                        pos[c] -= wc * wC * corr
                        pos[d] -= wd * wD * corr

                for lk in stretch:
                    a, b = lk["a"], lk["b"]
                    wa, wb = inv_mass[a], inv_mass[b]
                    wsum = wa + wb
                    if wsum == 0.0:
                        continue
                    dv = pos[b] - pos[a]
                    dl = float(np.linalg.norm(dv))
                    rest = lk["restLength"]
                    if dl > rest and dl > 1e-8:
                        corr = dv * ((dl - rest) / dl * lk["stiffness"] / wsum)
                        pos[a] += wa * corr
                        pos[b] -= wb * corr

        prev_ref = curr_ref
        prev_ref_n = curr_ref_n
        prev_cols = curr_cols

        if not np.isfinite(pos).all():
            return {"ok": False, "error": f"NaN/Inf at frame {f_idx}"}

        # Track metrics.
        for lk in stretch:
            dl = float(np.linalg.norm(pos[lk["b"]] - pos[lk["a"]]))
            ratio = dl / lk["restLength"]
            if ratio > max_stretch_ratio:
                max_stretch_ratio = ratio
        disp = float(np.linalg.norm(pos - curr_ref, axis=1).max())
        if disp > max_disp_from_ref:
            max_disp_from_ref = disp

        # Front/back side check for braids and forehead inward-sink check for fringe.
        if cd["name"] in ("Lily_BraidL", "Lily_BraidR"):
            sp_inv = np.linalg.inv(pose[spine2_idx] @ bind_inv[spine2_idx])
            # Lower 4 rows (last 8 particles) must stay on their authored side.
            for pi in range(max(4, n_p - 8), n_p):
                loc = sp_inv[:3, :3] @ pos[pi] + sp_inv[:3, 3]
                if cd["name"] == "Lily_BraidL" and loc[2] > 0.02:
                    side_violations += 1
                if cd["name"] == "Lily_BraidR" and loc[2] < -0.02:
                    side_violations += 1
        elif cd["name"] in ("Lily_Fringe", "Lily_ChestAcc", "Lily_Sash"):
            ref_inv = np.linalg.inv(pose[head_idx if cd["name"] == "Lily_Fringe" else spine2_idx] @ bind_inv[head_idx if cd["name"] == "Lily_Fringe" else spine2_idx])
            for pi in range(n_p):
                if inv_mass[pi] == 0.0:
                    continue
                if cd["name"] == "Lily_Fringe" and pos0_ref[pi, 2] > -0.015:
                    continue
                loc_p = ref_inv[:3, :3] @ pos[pi] + ref_inv[:3, 3]
                loc_r = ref_inv[:3, :3] @ curr_ref[pi] + ref_inv[:3, 3]
                sink = float(loc_p[2] - loc_r[2])
                if sink > max_back_sink:
                    max_back_sink = sink

    final_disp = float(np.linalg.norm(pos - prev_ref, axis=1).max())
    final_med = float(np.median(np.linalg.norm(pos - prev_ref, axis=1)))
    sink_ok = (max_back_sink < 0.004) if cd["name"] in ("Lily_Fringe", "Lily_ChestAcc") else (max_back_sink < 0.015 if cd["name"] == "Lily_Sash" else True)
    ok = (max_stretch_ratio < 1.35) and (side_violations == 0) and sink_ok
    return {
        "ok": ok,
        "maxStretchRatio": round(max_stretch_ratio, 4),
        "maxDispFromRef": round(max_disp_from_ref, 4),
        "finalMaxDisp": round(final_disp, 4),
        "finalMedianDisp": round(final_med, 4),
        "maxPenetration": round(max_pen, 4),
        "maxBackSink": round(max_back_sink, 4),
        "sideViolations": side_violations,
    }


def run_all(spec_path: Path, skeleton_path: Path, out_path: Path | None = None) -> dict:
    spec = json.loads(spec_path.read_text("utf-8"))
    nodes = json.loads(skeleton_path.read_text("utf-8"))
    ids = {b["name"]: i for i, b in enumerate(nodes)}
    world = world_matrices(nodes)
    bind_inv = [np.linalg.inv(world[b["name"]]) for b in nodes]

    # Deduplicate shared ClothDatas across parts.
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

    for cd in cds:
        res = {}
        cd_ok = True
        for sc in scenarios:
            r = _simulate_cd(cd, bind_inv, frame_sets[sc], ids)
            res[sc] = r
            if not r.get("ok"):
                cd_ok = False
        report["clothDatas"][cd["name"]] = {"ok": cd_ok, "results": res}
        if not cd_ok:
            report["allOk"] = False
        print(
            f"{cd['name']:18s} ok={str(cd_ok):5s} "
            f"idle(max={res['idle']['finalMaxDisp']:.3f},sink={res['idle']['maxBackSink']:.3f}) "
            f"sprint(disp={res['sprint']['maxDispFromRef']:.3f},str={res['sprint']['maxStretchRatio']:.3f}) "
            f"wf(disp={res['waterfowl']['maxDispFromRef']:.3f},str={res['waterfowl']['maxStretchRatio']:.3f},sv={res['waterfowl']['sideViolations']},sink={res['waterfowl']['maxBackSink']:.3f})"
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
