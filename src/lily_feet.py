"""Synthesize sleek, anatomically-shaped silk-stocking feet inside Lily's boots.

Lily's source PMX (`莉莉.pmx`) cuts off both legs at y≈2.94 inside the boot cuffs
with no modeled feet. This module lofts a smooth, closed-toe stocking foot welded
to Lily's exact 18-vertex ankle ring, sculpted to sit naturally inside the boot's
heel pocket, arch, instep, ball, and rounded toe-box, then ray-clamped strictly
inside the boot shell so wearing boots shows zero poke-through.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

BOOT_Y_MAX = 3.5


def split_down_tris(model, mat_index: int = 15):
    """Split Lily MI_Down1 triangles into (body_and_stocking_tris, boot_tris)."""
    mat = model.materials[mat_index]
    tris = model.tri[mat.start:mat.start + mat.count]
    vs, inv = np.unique(tris.ravel(), return_inverse=True)
    t = inv.reshape(-1, 3)
    n = len(vs)
    rows = np.concatenate([t[:, 0], t[:, 1], t[:, 2], t[:, 1], t[:, 2], t[:, 0]])
    cols = np.concatenate([t[:, 1], t[:, 2], t[:, 0], t[:, 0], t[:, 1], t[:, 2]])
    _, labels = connected_components(
        csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n, n)),
        directed=False,
    )
    t_lab = labels[t[:, 0]]
    boot_mask = np.zeros(len(tris), dtype=bool)
    for c in range(int(t_lab.max()) + 1):
        m = t_lab == c
        if not m.any():
            continue
        fv = vs[np.unique(t[m])]
        if float(model.pos[fv, 1].max()) < BOOT_Y_MAX:
            boot_mask |= m
    return tris[~boot_mask], tris[boot_mask]


def _order_loop(pos, ids):
    p = pos[ids]
    c = p[:, [0, 2]].mean(0)
    ang = np.arctan2(p[:, 2] - c[1], p[:, 0] - c[0])
    return np.array([int(ids[i]) for i in np.argsort(ang)], dtype=np.int32)


def _find_lily_ankle_rings(model, body_tris):
    vs, inv = np.unique(body_tris.ravel(), return_inverse=True)
    _, wk = np.unique(np.round(model.pos[vs], 3), axis=0, return_inverse=True)
    wt = wk[inv.reshape(-1, 3)]
    w2o = {}
    for o, w in zip(vs, wk):
        w2o.setdefault(int(w), int(o))
    counts = {}
    for t in wt:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            e = (min(int(a), int(b)), max(int(a), int(b)))
            counts[e] = counts.get(e, 0) + 1
    adj = {}
    for (a, b), c in counts.items():
        if c == 1:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
    seen = set()
    rings = {}
    for start in adj:
        if start in seen:
            continue
        stack, comp = [start], []
        seen.add(start)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        oids = [w2o[u] for u in comp]
        ym = float(model.pos[oids, 1].mean())
        xm = float(model.pos[oids, 0].mean())
        if 2.8 <= ym <= 3.1:
            rings['L' if xm > 0 else 'R'] = _order_loop(model.pos, oids)
    assert set(rings) == {'L', 'R'}, f'Expected L/R ankle rings, got {list(rings)}'
    return rings


def _boot_shell_tris(lily, boot_tris, side: str):
    sign = 1.0 if side == 'L' else -1.0
    t = boot_tris[lily.pos[boot_tris, 0].mean(1) * sign > 0]
    vs, inv = np.unique(t.ravel(), return_inverse=True)
    lt = inv.reshape(-1, 3)
    rows = np.concatenate([lt[:, 0], lt[:, 1], lt[:, 2], lt[:, 1], lt[:, 2], lt[:, 0]])
    cols = np.concatenate([lt[:, 1], lt[:, 2], lt[:, 0], lt[:, 0], lt[:, 1], lt[:, 2]])
    _, labels = connected_components(
        csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(len(vs), len(vs))),
        directed=False,
    )
    tl = labels[lt[:, 0]]
    keep = np.zeros(len(t), dtype=bool)
    for c in range(int(tl.max()) + 1):
        m = tl == c
        if m.sum() >= 20:
            keep |= m
    st = t[keep]
    mid = lily.pos[st].mean(1)
    # Exclude protruding back pull-bow on upper cuff.
    st = st[~((mid[:, 2] > 1.43) & (mid[:, 1] > 2.35))]
    return st


def _ray_hits(origins, dirs, v0, e1, e2):
    out = np.full(len(origins), np.inf, dtype=np.float64)
    eps = 1e-9
    for i in range(len(origins)):
        o = origins[i]
        d = dirs[i]
        pvec = np.cross(d, e2)
        det = (e1 * pvec).sum(1)
        valid = np.abs(det) > eps
        if not valid.any():
            continue
        inv_det = 1.0 / det[valid]
        tvec = o - v0[valid]
        u = (tvec * pvec[valid]).sum(1) * inv_det
        m1 = (u >= -1e-4) & (u <= 1.0001)
        if not m1.any():
            continue
        tvec = tvec[m1]
        e1_m = e1[valid][m1]
        e2_m = e2[valid][m1]
        inv_d = inv_det[m1]
        qvec = np.cross(tvec, e1_m)
        v = (qvec @ d) * inv_d
        m2 = (v >= -1e-4) & (u[m1] + v <= 1.0001)
        if not m2.any():
            continue
        t = (e2_m[m2] * qvec[m2]).sum(1) * inv_d[m2]
        pos_t = t[t > 1e-4]
        if len(pos_t):
            out[i] = float(pos_t.min())
    return out


def _fit_inside_boot(pos, spine_pts, boot_v0, boot_e1, boot_e2, clearance=0.040):
    dirs = pos - spine_pts
    dist = np.linalg.norm(dirs, axis=1)
    safe = dist > 1e-6
    udirs = np.zeros_like(dirs)
    udirs[safe] = dirs[safe] / dist[safe, None]
    hits = _ray_hits(spine_pts[safe], udirs[safe], boot_v0, boot_e1, boot_e2)
    allowed = np.where(np.isfinite(hits), np.maximum(0.02, hits - clearance), dist[safe])
    clamp_m = (pos[safe, 1] < 2.82) & (dist[safe] > allowed)
    new_d = np.where(clamp_m, allowed, dist[safe])
    out = pos.copy()
    out[safe] = spine_pts[safe] + udirs[safe] * new_d[:, None]
    return out, int(clamp_m.sum())


def _resample_ring(pts, n_s):
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 2] - c[2], pts[:, 0] - c[0])
    oi = np.argsort(ang)
    ang, p = ang[oi], pts[oi]
    ae = np.r_[ang, ang[0] + 2.0 * np.pi]
    pe = np.vstack([p, p[:1]])
    ang_s = np.linspace(-np.pi, np.pi, n_s, endpoint=False)
    tw = np.where(ang_s < ae[0], ang_s + 2.0 * np.pi, ang_s)
    sg = np.clip(np.searchsorted(ae, tw, side='right') - 1, 0, len(ang) - 1)
    fr = (tw - ae[sg]) / np.maximum(1e-9, ae[sg + 1] - ae[sg])
    return pe[sg] * (1.0 - fr[:, None]) + pe[sg + 1] * fr[:, None], ang_s


def _build_side(lily, lily_ring, boot_tris, side: str):
    """Build a natural, feminine closed-toe stocking foot matching Lily's boot cavity.

    Constructed directly from anatomically curved YZ profile stations (heel cup sitting
    at z≈1.38/y≈0.62, slender Achilles taper, curved plantar arch, ball resting flat at
    y≈0.20..0.24, full rounded oval toe-box ending cleanly around z≈-0.59).
    """
    sign = 1.0 if side == 'L' else -1.0
    shell_t = _boot_shell_tris(lily, boot_tris, side)
    boot_p = lily.pos[shell_t].astype(np.float64)
    bv0 = boot_p[:, 0]
    be1 = boot_p[:, 1] - bv0
    be2 = boot_p[:, 2] - bv0

    ankle_pts = lily.pos[lily_ring].astype(np.float64)
    cx = float(ankle_pts[:, 0].mean())
    cz = float(ankle_pts[:, 2].mean())
    rx0 = float(np.ptp(ankle_pts[:, 0]) * 0.5)
    rz0 = float(np.ptp(ankle_pts[:, 2]) * 0.5)

    n_s = 36
    ang_s = np.linspace(-np.pi, np.pi, n_s, endpoint=False)
    ca = np.cos(ang_s)
    sa = np.sin(ang_s)  # sa=+1 -> back/heel/sole; sa=-1 -> front/shin/instep
    ring_top, _ = _resample_ring(ankle_pts, n_s)

    # Smooth centerline stations:
    # We interpolate explicit (z_front, y_front, z_back, y_back, rx, sole_flat, spine_y, spine_z)!
    # That gives direct artistic control over BOTH the front shin->instep->dorsum contour
    # AND the back calf->Achilles->heel cup->plantar arch->ball->toe sole contour!
    #
    # Remember measured Lily boot interior (x in [0.78, 1.12]):
    #   z=-0.55: y_top=0.39 | z=-0.35: y_top=0.40 | z=-0.20: y_top=0.45 | z=-0.05: y_top=0.57
    #   z=+0.10: y_top=0.73 | z=+0.25: y_top=0.82 | z=+0.40: y_top=1.01 | z=+0.55: y_top=1.28
    #   heel counter back z=1.45 at y=0.50..1.25; ball sole y>=0.16; heel sole y>=0.56.
    # Tuple: (front_y, front_z, back_y, back_z, half_w, flat_b, arch_lift, sp_y, sp_z)
    prof = [
        # Ankle shaft (seam locked to Lily's 18-vert ring at k=0)
        (2.94, cz - rz0,  2.94, cz + rz0,  rx0,   0.00, 0.000, 2.94, cz),
        (2.54, 0.70,      2.54, 1.32,      0.270, 0.00, 0.000, 2.54, 1.01),
        (2.14, 0.71,      2.14, 1.30,      0.242, 0.00, 0.000, 2.14, 1.00),
        (1.76, 0.72,      1.76, 1.29,      0.228, 0.00, 0.000, 1.76, 1.00),
        # Slender ankle narrowing + subtle malleolus flare
        (1.44, 0.68,      1.46, 1.31,      0.236, 0.00, 0.000, 1.45, 1.00),
        # Instep begins descending; Achilles flows smoothly out into plump heel cup!
        (1.18, 0.56,      1.16, 1.36,      0.248, 0.00, 0.000, 1.16, 0.96),
        (0.98, 0.44,      0.90, 1.39,      0.256, 0.08, 0.000, 0.95, 0.95),
        # Heel bottom rounds down into boot heel counter (z≈1.34..1.05, y≈0.62)
        (0.84, 0.30,      0.66, 1.33,      0.256, 0.25, 0.000, 0.80, 0.85),
        (0.73, 0.16,      0.59, 1.12,      0.250, 0.45, 0.000, 0.70, 0.68),
        # Plantar arch rises gracefully through midfoot!
        (0.58, 0.04,      0.52, 0.84,      0.246, 0.55, 0.028, 0.56, 0.46),
        (0.50, -0.07,     0.41, 0.54,      0.258, 0.64, 0.036, 0.46, 0.26),
        (0.43, -0.18,     0.30, 0.24,      0.278, 0.74, 0.024, 0.37, 0.06),
        # Ball of foot (plump & full, resting flat on insole!)
        (0.38, -0.28,     0.22, -0.04,     0.304, 0.82, 0.006, 0.30, -0.14),
        (0.36, -0.37,     0.19, -0.24,     0.312, 0.84, 0.000, 0.28, -0.28),
        # Rounded feminine stocking toe-box (wide & soft, NOT pointy!)
        (0.35, -0.45,     0.19, -0.39,     0.296, 0.80, 0.000, 0.27, -0.41),
        (0.34, -0.51,     0.20, -0.49,     0.258, 0.70, 0.000, 0.27, -0.50),
        (0.32, -0.56,     0.21, -0.55,     0.198, 0.55, 0.000, 0.265, -0.555),
        (0.30, -0.59,     0.23, -0.58,     0.118, 0.35, 0.000, 0.265, -0.585),
    ]

    rings = []
    spines = []
    for k, (fy, fz, by, bz, hw, flat_b, arch_l, spy, spz) in enumerate(prof):
        if k == 0:
            rings.append(ring_top.copy())
            spines.append(np.tile(np.array([cx, spy, spz]), (n_s, 1)))
            continue
        # Midpoint and half-vector from front (-1) to back (+1)
        cy = 0.5 * (fy + by)
        cz_k = 0.5 * (fz + bz)
        vy = 0.5 * (by - fy)
        vz = 0.5 * (bz - fz)
        fore_t = np.clip((0.12 - cz_k) / 0.70, 0.0, 1.0)
        # Subtle medial shift for realistic feminine big-toe alignment (medial = -sign).
        x_shift = -sign * 0.020 * fore_t * fore_t

        # Cross-section shape: smooth rounded squircle on sole (sa > 0), soft rounded on dorsum.
        sv = sa.copy()
        if flat_b > 0.0:
            sole_m = sa > 0.0
            sv[sole_m] = np.power(sa[sole_m], 1.0 - 0.36 * flat_b)
        # Subtle fuller ball width on forefoot
        cx_w = hw * (1.0 + 0.05 * flat_b * np.maximum(0.0, sa) ** 2)
        lx = cx + x_shift + cx_w * ca
        # Asymmetric big-toe-forward sweep near toe box!
        medial = np.maximum(0.0, -sign * ca)
        dz_asym = -sign * 0.040 * fore_t * ca * (0.55 + 0.45 * np.clip(-sign * ca, -1.0, 1.0))
        # Subtle plantar arch hollowing on medial midfoot
        arch_lift = arch_l * medial * np.maximum(0.0, sa)
        # Blend vertical/horizontal radius smoothly around cross-section.
        ly = cy + vy * sv + arch_lift
        lz = cz_k + vz * sv + dz_asym
        rings.append(np.stack([lx, ly, lz], axis=1))
        spines.append(np.tile(np.array([cx + x_shift, spy, spz]), (n_s, 1)))

    n_st = len(prof)
    pts_grid = np.vstack(rings)
    sp_grid = np.vstack(spines)

    # First clamp strictly inside Lily's boot shell (clearance >= 0.038 PMX ≈ 3.5 mm).
    fitted_grid, n_c1 = _fit_inside_boot(pts_grid, sp_grid, bv0, be1, be2, clearance=0.038)
    fitted_grid[:n_s] = ring_top
    # Enforce hard safety insole bounds.
    fitted_grid[n_s:, 2] = np.clip(fitted_grid[n_s:, 2], -0.61, 1.40)

    # Smooth any tiny clamping steps while preserving ankle seam & silhouette.
    g = fitted_grid.reshape(n_st, n_s, 3)
    for _ in range(4):
        g_new = g.copy()
        for k in range(1, n_st - 1):
            ring_avg = 0.5 * (np.roll(g[k], 1, axis=0) + np.roll(g[k], -1, axis=0))
            ax_avg = 0.5 * (g[k - 1] + g[k + 1])
            g_new[k] = 0.52 * g[k] + 0.24 * ring_avg + 0.24 * ax_avg
        g = g_new
    fitted_grid, n_c2 = _fit_inside_boot(g.reshape(-1, 3), sp_grid, bv0, be1, be2, clearance=0.034)
    fitted_grid[:n_s] = ring_top

    # Check final clearance.
    dirs = fitted_grid[n_s:] - sp_grid[n_s:]
    dlen = np.linalg.norm(dirs, axis=1)
    safe = dlen > 1e-6
    ud = dirs[safe] / dlen[safe, None]
    hits = _ray_hits(sp_grid[n_s:][safe], ud, bv0, be1, be2)
    mask_below = fitted_grid[n_s:][safe, 1] < 2.80
    fin = hits[mask_below] - dlen[safe][mask_below]
    fin = fin[np.isfinite(fin)]
    min_clr = float(fin.min()) if len(fin) else 999.0

    # Smooth rounded oval toe cap (bluntly rounded, NOT a cone point!).
    toe_tip = fitted_grid[-n_s:].mean(0) + np.array([-sign * 0.015, -0.004, -0.020])
    toe_sp = np.array([[cx, float(toe_tip[1]), -0.45]])
    toe_tip_fit, _ = _fit_inside_boot(toe_tip[None, :], toe_sp, bv0, be1, be2, clearance=0.040)
    pos_all = np.vstack([fitted_grid, toe_tip_fit])
    tip_idx = len(pos_all) - 1

    tris = []
    for k in range(n_st - 1):
        for j in range(n_s):
            jn = (j + 1) % n_s
            a = k * n_s + j
            b = k * n_s + jn
            c = (k + 1) * n_s + j
            d = (k + 1) * n_s + jn
            tris.append((a, b, d))
            tris.append((a, d, c))
    base_last = (n_st - 1) * n_s
    for j in range(n_s):
        jn = (j + 1) % n_s
        tris.append((base_last + j, base_last + jn, tip_idx))
    tris = np.asarray(tris, dtype=np.int32)

    # Orient winding outward (aligning cross product with vertex - spine).
    pt = pos_all[tris]
    fn = np.cross(pt[:, 1] - pt[:, 0], pt[:, 2] - pt[:, 0])
    sp_ext = np.vstack([sp_grid, toe_sp])
    out_dir = pt.mean(1) - sp_ext[tris].mean(1)
    if float((fn * out_dir).sum()) < 0:
        tris = tris[:, [0, 2, 1]]

    # Smooth vertex normals across the whole stocking surface.
    vn = np.zeros_like(pos_all)
    pt = pos_all[tris]
    fvec = np.cross(pt[:, 1] - pt[:, 0], pt[:, 2] - pt[:, 0])
    for col in range(3):
        np.add.at(vn, tris[:, col], fvec)
    vn /= np.maximum(1e-12, np.linalg.norm(vn, axis=1, keepdims=True))

    # Seamless UV inside Lily's uniform smooth stocking swatch (row v=0.997 matches ankle seam).
    u0, u1 = (0.76, 0.98) if side == 'L' else (0.51, 0.73)
    uu = np.empty(len(pos_all), dtype=np.float32)
    uu[:-1] = u0 + (u1 - u0) * (0.5 + 0.45 * np.sin(np.tile(ang_s, n_st)))
    uu[-1] = 0.5 * (u0 + u1)
    vv = 0.984 + 0.013 * np.clip((pos_all[:, 1] - 0.25) / (2.94 - 0.25), 0.0, 1.0)
    uv_all = np.stack([uu, vv], axis=1).astype(np.float32)

    # Skin weights matching Lily's leg skeleton: knee(28/24), ankle(29/25), toe(30/26).
    knee_id, ankle_id, toe_id = (28, 29, 30) if side == 'L' else (24, 25, 26)
    ring_w_knee = float(np.mean([
        sum(float(w) for b, w in zip(lily.bone_ids[v], lily.weights[v]) if b == knee_id)
        for v in lily_ring
    ]))
    t_ankle = np.clip((pos_all[:, 1] - 1.55) / (2.94 - 1.55), 0.0, 1.0)
    w_knee = np.clip(ring_w_knee, 0.0, 1.0) * (t_ankle ** 1.3)
    t_toe = np.clip((-0.02 - pos_all[:, 2]) / 0.26, 0.0, 1.0)
    t_toe = t_toe * t_toe * (3.0 - 2.0 * t_toe) * (1.0 - np.clip((pos_all[:, 1] - 0.65) / 0.35, 0.0, 1.0))
    w_toe = (1.0 - w_knee) * t_toe
    w_ankle = 1.0 - w_knee - w_toe
    b_ids = np.zeros((len(pos_all), 4), dtype=np.int32)
    b_wts = np.zeros((len(pos_all), 4), dtype=np.float32)
    b_ids[:, 0], b_wts[:, 0] = ankle_id, w_ankle
    b_ids[:, 1], b_wts[:, 1] = knee_id, w_knee
    b_ids[:, 2], b_wts[:, 2] = toe_id, w_toe
    b_wts /= np.maximum(1e-8, b_wts.sum(1, keepdims=True))

    print(f'Lily stocking foot {side}: {len(pos_all)} verts, {len(tris)} tris, clamped={n_c1}+{n_c2}, min_boot_clr={min_clr:.4f}')
    return (
        pos_all.astype(np.float32),
        vn.astype(np.float32),
        uv_all.astype(np.float32),
        b_ids,
        b_wts,
        tris,
    )


def winding_sign(model, mat_index: int = 15):
    m = model.materials[mat_index]
    t = model.tri[m.start:m.start + m.count]
    p = model.pos[t]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    vn = model.norm[t].mean(1)
    dots = (fn * vn).sum(1)
    return float(np.median(np.sign(dots[np.abs(dots) > 1e-8])))


def build_stocking_feet(lily, boot_tris):
    rings = _find_lily_ankle_rings(lily, split_down_tris(lily, 15)[0])
    sign = winding_sign(lily, 15)
    parts_p, parts_n, parts_u, parts_b, parts_w, parts_t = [], [], [], [], [], []
    off = 0
    for side in ('L', 'R'):
        vp, vn, vu, vb, vw, vt = _build_side(lily, rings[side], boot_tris, side)
        if sign < 0:
            vt = vt[:, [0, 2, 1]]
        parts_p.append(vp)
        parts_n.append(vn)
        parts_u.append(vu)
        parts_b.append(vb)
        parts_w.append(vw)
        parts_t.append(vt + off)
        off += len(vp)
    return (
        np.vstack(parts_p),
        np.vstack(parts_n),
        np.vstack(parts_u),
        np.vstack(parts_b),
        np.vstack(parts_w),
        np.vstack(parts_t),
    )
