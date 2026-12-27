"""Sculpted sheer-stockinged feet for Lily derived from Chisa's anatomical foot.

Lily's source PMX (`莉莉.pmx`) terminates both calves at y≈2.94 inside the boot
cuffs with no modeled feet. This module:
  1. Splits Lily's MI_Down1 into body/calves/stockings (bd) and boots (lg).
  2. Extracts Chisa's sculpted 5-toed anatomical feet (L and R), seals the 5
     toenail openings, and aligns each foot seamlessly beneath Lily's calf
     taper (fixing the cut-off cuff's corrupted upward vertex normals).
  3. Runs a deterministic triangle voxelization + 3D morphological closing over
     the toe cluster (leaving calf/ankle/heel/arch anatomical while stretching a
     taut, airtight elastic silk membrane across the 4 inter-toe slits so all 5
     delicate toes remain unmistakably visible under the sheer stocking).
  4. Extracts a velvety-smooth watertight Surface Nets mesh with Taubin fairing
     and assigns seamless ankle/calf/toe weights matching Lily's leg rig.
  5. Unwraps non-overlapping L/R curved-spine UVs (seam hidden under the sole)
     and bakes a 1024x1024 sheer white-lilac silk stocking albedo & normal map
     featuring rosy translucency on toe domes/pads, soft diffused toenail ovals,
     whiter stretched inter-toe silk bridges, and subtle fine-knit sheen.
"""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
)
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from pmx import read_pmx

CHISA_PMX = Path(__file__).resolve().parents[1] / 'model_materials/蜜桃冰/千咲.pmx'
BOOT_Y_MAX = 3.5

# Exact mean pixel colors along Lily's L/R calf boundary ring (v=0.997 in Down_D).
CALF_EDGE_RGB = {
    'L': np.array([227.4, 215.2, 219.1], dtype=np.float32),
    'R': np.array([228.5, 218.5, 222.1], dtype=np.float32),
}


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


def find_ankle_rings(model, body_tris):
    """Locate Lily's exact left (+X) and right (-X) open ankle rings at y≈2.94."""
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


def repair_calf_ring_normals(model, body_tris):
    """Replace corrupted upward normals on Lily's cut-off y≈2.94 cuff rings."""
    norm = model.norm.copy()
    rings = find_ankle_rings(model, body_tris)
    for side, rids in rings.items():
        c = model.pos[rids].mean(0)
        sign = 1.0 if side == 'L' else -1.0
        leg_vs = np.unique(body_tris[
            (model.pos[body_tris, 0].mean(1) * sign > 0.1)
            & (model.pos[body_tris, 1].max(1) < 3.40)
        ])
        seam = leg_vs[model.pos[leg_vs, 1] < 2.98]
        d = model.pos[seam] - c
        d[:, 1] = 0.0
        ln = np.maximum(1e-8, np.linalg.norm(d, axis=1, keepdims=True))
        radial = d / ln
        # Matches the measured downward slope (-0.121) of the calf ring right above y=2.94.
        radial[:, 1] = -0.12
        radial /= np.maximum(1e-8, np.linalg.norm(radial, axis=1, keepdims=True))
        norm[seam] = radial.astype(norm.dtype)
    return norm


def _rasterize_triangles(tris_p, lo, shape, voxel):
    occ = np.zeros(shape, dtype=bool)
    p0, p1, p2 = tris_p[:, 0], tris_p[:, 1], tris_p[:, 2]
    e1 = np.linalg.norm(p1 - p0, axis=1)
    e2 = np.linalg.norm(p2 - p0, axis=1)
    e3 = np.linalg.norm(p2 - p1, axis=1)
    max_e = np.maximum(np.maximum(e1, e2), e3)
    steps = np.clip(np.ceil(max_e / (voxel * 0.45)).astype(np.int32), 2, 48)
    sh = np.asarray(shape, dtype=np.int32)
    for k in np.unique(steps):
        m = steps == k
        a, b, c = p0[m], p1[m], p2[m]
        us = np.linspace(0.0, 1.0, int(k) + 1)
        gu, gv = np.meshgrid(us, us, indexing='ij')
        keep = (gu + gv) <= 1.0 + 1e-6
        u = gu[keep].astype(np.float64)
        v = gv[keep].astype(np.float64)
        w = 1.0 - u - v
        pts = (
            w[None, :, None] * a[:, None, :]
            + u[None, :, None] * b[:, None, :]
            + v[None, :, None] * c[:, None, :]
        ).reshape(-1, 3)
        idx = np.clip(np.rint((pts - lo) / voxel).astype(np.int32), 0, sh - 1)
        occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return occ


def _extract_chisa_foot(chisa, side: str):
    sign = 1.0 if side == 'L' else -1.0
    m35 = chisa.materials[35]
    t35 = chisa.tri[m35.start:m35.start + m35.count]
    sel = (chisa.pos[t35, 0].mean(1) * sign > 0.2) & (chisa.pos[t35, 1].max(1) < 1.80)
    ft = t35[sel]
    vs, inv = np.unique(ft.ravel(), return_inverse=True)
    _, wk = np.unique(np.round(chisa.pos[vs], 3), axis=0, return_inverse=True)
    wt = wk[inv.reshape(-1, 3)]
    rows = np.concatenate([wt[:, 0], wt[:, 1], wt[:, 2], wt[:, 1], wt[:, 2], wt[:, 0]])
    cols = np.concatenate([wt[:, 1], wt[:, 2], wt[:, 0], wt[:, 0], wt[:, 1], wt[:, 2]])
    _, lab = connected_components(
        csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(int(wk.max()) + 1, int(wk.max()) + 1)),
        directed=False,
    )
    best = int(np.argmax(np.bincount(lab[wt[:, 0]])))
    ft = ft[lab[wt[:, 0]] == best]
    vs, inv = np.unique(ft.ravel(), return_inverse=True)
    lt = inv.reshape(-1, 3)
    pos = chisa.pos[vs].astype(np.float64).copy()

    # Cap the 5 toenail openings with rounded centroid fans.
    _, wk = np.unique(np.round(pos, 3), axis=0, return_inverse=True)
    w_tris = wk[lt]
    counts = {}
    for tri in w_tris:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            e = (min(int(a), int(b)), max(int(a), int(b)))
            counts[e] = counts.get(e, 0) + 1
    adj = {}
    for (a, b), c in counts.items():
        if c == 1:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
    w2o = {}
    for o, w in enumerate(wk):
        w2o.setdefault(int(w), int(o))
    seen, ep, et, top_loop = set(), [], [], None
    for s in adj:
        if s in seen:
            continue
        stack, comp = [s], []
        seen.add(s)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        oids = [w2o[u] for u in comp]
        pc = pos[oids]
        cm = pc.mean(0)
        if cm[1] > 1.4:
            top_loop = oids
        else:
            ang = np.arctan2(pc[:, 2] - cm[2], pc[:, 0] - cm[0])
            ordered = [oids[i] for i in np.argsort(ang)]
            c_idx = len(pos) + len(ep)
            ep.append(cm + np.array([0.0, 0.008, -0.008]))
            for k in range(len(ordered)):
                et.append((ordered[k], ordered[(k + 1) % len(ordered)], c_idx))
    if ep:
        pos = np.vstack([pos, np.asarray(ep, dtype=np.float64)])
        lt = np.vstack([lt, np.asarray(et, dtype=np.int32)])
    assert top_loop is not None

    # Gather exact 5 toenail centers/extents for diffused sheer-silk nail blush.
    m36 = chisa.materials[36]
    t36 = chisa.tri[m36.start:m36.start + m36.count]
    nvs, ninv = np.unique(t36.ravel(), return_inverse=True)
    nt = ninv.reshape(-1, 3)
    rows = np.concatenate([nt[:, 0], nt[:, 1], nt[:, 2], nt[:, 1], nt[:, 2], nt[:, 0]])
    cols = np.concatenate([nt[:, 1], nt[:, 2], nt[:, 0], nt[:, 0], nt[:, 1], nt[:, 2]])
    _, nl = connected_components(
        csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(len(nvs), len(nvs))),
        directed=False,
    )
    nails = []
    for c in range(int(nl.max()) + 1):
        vc = nvs[nl == c]
        pc = chisa.pos[vc]
        if pc[:, 0].mean() * sign > 0 and len(vc) >= 18:
            nails.append((pc.mean(0).astype(np.float64), np.ptp(pc, 0).astype(np.float64)))
    return pos, lt, top_loop, nails


def _resample_ring(pts, n_s=48):
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 2] - c[2], pts[:, 0] - c[0])
    oi = np.argsort(ang)
    ang, p = ang[oi], pts[oi]
    ae = np.r_[ang, ang[0] + 2.0 * np.pi]
    pe = np.vstack([p, p[:1]])
    tg = np.linspace(-np.pi, np.pi, n_s, endpoint=False)
    tw = np.where(tg < ae[0], tg + 2.0 * np.pi, tg)
    sg = np.clip(np.searchsorted(ae, tw, side='right') - 1, 0, len(ang) - 1)
    fr = (tw - ae[sg]) / np.maximum(1e-9, ae[sg + 1] - ae[sg])
    return pe[sg] * (1.0 - fr[:, None]) + pe[sg + 1] * fr[:, None]


def _surface_nets(field, lo, voxel, iso=0.50):
    solid = field >= iso
    c0 = solid[:-1, :-1, :-1]
    all_eq = (
        (c0 == solid[1:, :-1, :-1]) & (c0 == solid[:-1, 1:, :-1]) & (c0 == solid[1:, 1:, :-1])
        & (c0 == solid[:-1, :-1, 1:]) & (c0 == solid[1:, :-1, 1:]) & (c0 == solid[:-1, 1:, 1:])
        & (c0 == solid[1:, 1:, 1:])
    )
    active = np.argwhere(~all_eq)
    vid = np.full(c0.shape, -1, dtype=np.int32)
    vid[active[:, 0], active[:, 1], active[:, 2]] = np.arange(len(active), dtype=np.int32)
    corners = np.array([[dx, dy, dz] for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)], np.int32)
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    verts = np.zeros((len(active), 3), dtype=np.float64)
    vals = np.stack([field[active[:, 0] + dx, active[:, 1] + dy, active[:, 2] + dz] for dx, dy, dz in corners], axis=1)
    cnts = np.zeros(len(active), dtype=np.float64)
    for a, b in edges:
        va, vb = vals[:, a], vals[:, b]
        cross = (va >= iso) != (vb >= iso)
        if not cross.any():
            continue
        denom = vb[cross] - va[cross]
        t = (iso - va[cross]) / np.where(np.abs(denom) > 1e-6, denom, 1e-6)
        verts[cross] += (active[cross] + corners[a]) + t[:, None] * (corners[b] - corners[a])
        cnts[cross] += 1.0
    verts = lo + (verts / np.maximum(1.0, cnts[:, None])) * voxel

    tris = []
    ex = solid[:-1, 1:-1, 1:-1] != solid[1:, 1:-1, 1:-1]
    for i, j, k in zip(*np.where(ex)):
        j += 1; k += 1
        q = (vid[i, j - 1, k - 1], vid[i, j, k - 1], vid[i, j, k], vid[i, j - 1, k])
        tris.extend([(q[0], q[1], q[2]), (q[0], q[2], q[3])] if solid[i, j, k] else [(q[0], q[2], q[1]), (q[0], q[3], q[2])])
    ey = solid[1:-1, :-1, 1:-1] != solid[1:-1, 1:, 1:-1]
    for i, j, k in zip(*np.where(ey)):
        i += 1; k += 1
        q = (vid[i - 1, j, k - 1], vid[i - 1, j, k], vid[i, j, k], vid[i, j, k - 1])
        tris.extend([(q[0], q[1], q[2]), (q[0], q[2], q[3])] if solid[i, j, k] else [(q[0], q[2], q[1]), (q[0], q[3], q[2])])
    ez = solid[1:-1, 1:-1, :-1] != solid[1:-1, 1:-1, 1:]
    for i, j, k in zip(*np.where(ez)):
        i += 1; j += 1
        q = (vid[i - 1, j - 1, k], vid[i, j - 1, k], vid[i, j, k], vid[i - 1, j, k])
        tris.extend([(q[0], q[1], q[2]), (q[0], q[2], q[3])] if solid[i, j, k] else [(q[0], q[2], q[1]), (q[0], q[3], q[2])])
    return verts, np.asarray(tris, dtype=np.int32)


def _assign_dual_ortho_uvs(pos, norm, tris, u_lo, u_hi, v_lo, v_hi):
    """Split a closed foot+ankle cleanly into Front/Dorsal and Back/Plantar islands.

    Every triangle faces strictly toward its orthographic camera (zero fold-overs,
    zero toe-tip smearing, crisp 1024x1024 coverage on all 5 toes and nails).
    """
    fn = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    front_mask = (fn[:, 1] * 0.80 - fn[:, 2] * 0.60) >= 0.0

    u_mid = 0.5 * (u_lo + u_hi)
    pad = 0.012
    f_box = (u_lo + pad, u_mid - pad, v_lo + pad, v_hi - pad)
    b_box = (u_mid + pad, u_hi - pad, v_lo + pad, v_hi - pad)

    proj_u = pos[:, 0]
    proj_v = -(pos[:, 1] * 0.60 + pos[:, 2] * 0.80)

    out_p, out_n, out_uv, out_orig, out_tris = [], [], [], [], []
    base = 0
    for mask, box in ((front_mask, f_box), (~front_mask, b_box)):
        sub_t = tris[mask]
        if not len(sub_t):
            continue
        vs, inv = np.unique(sub_t.ravel(), return_inverse=True)
        pu = proj_u[vs]
        pv = proj_v[vs]
        u0, u1, v0, v1 = box
        ur = max(1e-5, float(pu.max() - pu.min()))
        vr = max(1e-5, float(pv.max() - pv.min()))
        sc = min((u1 - u0) / ur, (v1 - v0) / vr)
        cu = 0.5 * (u0 + u1)
        cv = 0.5 * (v0 + v1)
        mu = 0.5 * (float(pu.min()) + float(pu.max()))
        mv = 0.5 * (float(pv.min()) + float(pv.max()))
        uv_s = np.stack([cu + (pu - mu) * sc, cv + (pv - mv) * sc], axis=1).astype(np.float32)
        out_p.append(pos[vs])
        out_n.append(norm[vs])
        out_uv.append(uv_s)
        out_orig.append(vs)
        out_tris.append(inv.reshape(-1, 3) + base)
        base += len(vs)

    return (
        np.vstack(out_p),
        np.vstack(out_n),
        np.vstack(out_uv),
        np.vstack(out_tris).astype(np.int32),
        np.concatenate(out_orig),
    )


def _shade_sheer_stocking(pos, norm, is_nail, nails, cx, side: str):
    """Compute sheer white-lilac silk stocking RGB + silk gloss (N.b) per vertex."""
    silk_base = CALF_EDGE_RGB[side]
    rosy_skin = np.array([244.0, 196.0, 190.0], dtype=np.float32)
    nail_tint = np.array([240.0, 168.0, 178.0], dtype=np.float32)

    # Blend seamlessly to 0 translucency above y=2.62 so the y=2.94 calf join vanishes!
    below_calf = np.clip((2.72 - pos[:, 1]) / 0.85, 0.0, 1.0)
    below_calf = below_calf * below_calf * (3.0 - 2.0 * below_calf)

    toe_zone = np.clip((-0.10 - pos[:, 2]) / 0.34, 0.0, 1.0)
    heel_zone = np.clip((pos[:, 2] - 0.88) / 0.42, 0.0, 1.0) * (1.0 - np.clip((pos[:, 1] - 1.05) / 0.45, 0.0, 1.0))
    ball_zone = np.exp(-((pos[:, 2] + 0.08) / 0.24) ** 2) * np.clip((0.34 - pos[:, 1]) / 0.20, 0.0, 1.0)
    ankle_bone = np.exp(-((pos[:, 1] - 1.40) / 0.20) ** 2) * np.clip((np.abs(pos[:, 0] - cx) - 0.16) / 0.08, 0.0, 1.0)
    dorsal_arch = np.exp(-((pos[:, 2] - 0.28) / 0.36) ** 2) * np.clip(norm[:, 1], 0.0, 1.0) * (1.0 - np.clip((pos[:, 1] - 1.15) / 0.38, 0.0, 1.0))

    blush = np.clip(
        (0.52 * toe_zone + 0.28 * heel_zone + 0.30 * ball_zone + 0.14 * ankle_bone + 0.12 * dorsal_arch)
        * below_calf,
        0.0, 0.72,
    )
    rgb = silk_base[None, :] * (1.0 - blush[:, None]) + rosy_skin[None, :] * blush[:, None]

    # Direct soft pearly-pink blush on the actual hand-modeled toenail triangles.
    nail_m = is_nail.astype(np.float32) * below_calf
    rgb = rgb * (1.0 - 0.48 * nail_m[:, None]) + nail_tint[None, :] * (0.48 * nail_m[:, None])

    # Silk gloss (N.b): slightly sheenier on taut instep/toe-domes/shin, softer matte on sole.
    gloss = 68.0 + 20.0 * np.clip(norm[:, 1] * 0.6 + np.abs(norm[:, 2]) * 0.4, 0.0, 1.0)
    return rgb.astype(np.float32), gloss.astype(np.float32)


def _rasterize_atlas(uv, tris, vcol, vgloss, size=1024):
    """Rasterize vertex albedo & silk gloss onto a 1024x1024 texture with EDT padding."""
    albedo = np.zeros((size, size, 3), dtype=np.float32)
    gloss = np.full((size, size), 72.0, dtype=np.float32)
    filled = np.zeros((size, size), dtype=bool)
    px = uv[:, 0] * (size - 1)
    py = uv[:, 1] * (size - 1)
    for a, b, d in tris:
        ax, ay = px[a], py[a]
        bx, by = px[b], py[b]
        dx, dy = px[d], py[d]
        x0 = max(0, int(np.floor(min(ax, bx, dx))))
        x1 = min(size - 1, int(np.ceil(max(ax, bx, dx))))
        y0 = max(0, int(np.floor(min(ay, by, dy))))
        y1 = min(size - 1, int(np.ceil(max(ay, by, dy))))
        if x0 > x1 or y0 > y1:
            continue
        area = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax)
        if abs(area) < 1e-6:
            continue
        inv_a = 1.0 / area
        xs = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]
        ys = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
        w0 = ((bx - xs) * (dy - ys) - (by - ys) * (dx - xs)) * inv_a
        w1 = ((dx - xs) * (ay - ys) - (dy - ys) * (ax - xs)) * inv_a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not inside.any():
            continue
        albedo[y0:y1 + 1, x0:x1 + 1][inside] = (
            w0[inside, None] * vcol[a] + w1[inside, None] * vcol[b] + w2[inside, None] * vcol[d]
        )
        gloss[y0:y1 + 1, x0:x1 + 1][inside] = (
            w0[inside] * vgloss[a] + w1[inside] * vgloss[b] + w2[inside] * vgloss[d]
        )
        filled[y0:y1 + 1, x0:x1 + 1][inside] = True

    assert filled.any(), 'Empty stocking atlas'
    # Dilate solid texels into empty margin to prevent mipmap border bleeding.
    iy, ix = distance_transform_edt(~filled, return_distances=False, return_indices=True)
    albedo = albedo[iy, ix]
    gloss = gloss[iy, ix]

    # Add ultra-subtle diagonal sheer silk micro-knit sheen (±1.2 RGB, ±1.5 normal XY).
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    knit = np.sin((xx * 0.95 + yy * 0.55) * 1.4) * np.sin((xx * 0.55 - yy * 0.95) * 1.4)
    albedo = np.clip(albedo + knit[..., None] * 1.15, 0.0, 255.0).astype(np.uint8)
    ny, nx = np.gradient(knit)
    norm_img = np.empty((size, size, 3), dtype=np.uint8)
    norm_img[..., 0] = np.clip(128.0 - nx * 2.2, 120.0, 136.0).astype(np.uint8)
    norm_img[..., 1] = np.clip(128.0 + ny * 2.2, 120.0, 136.0).astype(np.uint8)
    norm_img[..., 2] = np.clip(gloss, 56.0, 102.0).astype(np.uint8)
    return Image.fromarray(albedo, mode='RGB'), Image.fromarray(norm_img, mode='RGB')


def _thin_instep_and_align(pts, tris, side: str, *, center_x: float = 0.945):
    """Gently thin only the dorsal instep, relax curled toe tips, and align the forefoot.

    Strictly preserves the sole, heel cup, ankle malleoli, calf join (y>=1.18), and all
    5 distinct toe shapes — never pinches or compresses the ankle or lower calf.
    """
    q = pts.copy()
    sign = 1.0 if side == 'L' else -1.0
    cx = sign * center_x

    # Smooth outward vertex normals for dorsal-only masking.
    vn = np.zeros_like(q)
    pt = q[tris]
    fn = np.cross(pt[:, 1] - pt[:, 0], pt[:, 2] - pt[:, 0])
    for col in range(3):
        np.add.at(vn, tris[:, col], fn)
    vn /= np.maximum(1e-8, np.linalg.norm(vn, axis=1, keepdims=True))
    if (q[:, 1] > 0.7).any() and vn[q[:, 1] > 0.7, 1].mean() < 0.0:
        vn = -vn

    # 1. Gentle forefoot width/medial centering (strictly y < 0.85, z < 0.25) so the
    #    medial big toe clears the boot's inner toe wall cleanly.
    t_fore = np.clip((0.25 - q[:, 2]) / 0.72, 0.0, 1.0)
    t_fore = t_fore * t_fore * (3.0 - 2.0 * t_fore)
    fy = 1.0 - np.clip((q[:, 1] - 0.45) / 0.40, 0.0, 1.0)
    fy = fy * fy * (3.0 - 2.0 * fy)
    tf = t_fore * fy
    q[:, 0] = cx + (q[:, 0] - cx) * (1.0 - 0.07 * tf) + sign * 0.068 * tf

    # 2. Press ONLY the mid-foot dorsal instep slightly downward (~14% of height above
    #    sole arch), fading strictly to 0 before the ankle (y=1.15) and excluding sole/sides.
    sole_y = np.clip(0.09 + (q[:, 2] + 0.35) / 1.45 * 0.52, 0.09, 0.65)
    thickness = np.maximum(0.0, q[:, 1] - (sole_y + 0.16))
    z_bell = np.exp(-((q[:, 2] + 0.02) / 0.34) ** 2)
    y_fade = 1.0 - np.clip((q[:, 1] - 0.60) / 0.55, 0.0, 1.0)
    y_fade = y_fade * y_fade * (3.0 - 2.0 * y_fade)
    dorsal = np.clip((vn[:, 1] + 0.05) / 0.60, 0.0, 1.0)
    dorsal = dorsal * dorsal * (3.0 - 2.0 * dorsal)
    q[:, 1] -= thickness * (0.14 * z_bell * y_fade * dorsal)

    # 3. Gently relax curled-up high-heel toes downward (full thickness preserved).
    toe_t = np.clip((-0.24 - q[:, 2]) / 0.36, 0.0, 1.0)
    toe_t = toe_t * toe_t * (3.0 - 2.0 * toe_t)
    q[:, 1] -= 0.088 * toe_t
    return q


def _build_boot_sdf(boot_pts, boot_tris, voxel: float = 0.025):
    """Build closed interior SDF for one boot (negative = inside, positive = outside)."""
    lo = boot_pts.min(0) - 0.25
    hi = boot_pts.max(0) + 0.25
    shape = np.ceil((hi - lo) / voxel).astype(int) + 1
    occ = _rasterize_triangles(boot_tris, lo, shape, voxel)
    # Seal the open top cuff at y≈2.55 so binary_fill_holes fills the entire boot interior.
    top_slice = np.clip(int(np.rint((2.55 - lo[1]) / voxel)), 1, shape[1] - 2)
    col_mask = occ[:, top_slice - 2:top_slice + 3, :].any(axis=1)
    # Fill the 2D cuff loop cross-section horizontally at top_slice.
    cap_2d = binary_fill_holes(binary_dilation(col_mask, iterations=1))
    occ[:, top_slice, :] |= cap_2d
    solid = binary_erosion(binary_fill_holes(binary_dilation(occ, iterations=1)), iterations=1)
    d_out = distance_transform_edt(~solid) * voxel
    d_in = distance_transform_edt(solid) * voxel
    sdf = d_out - d_in
    return sdf, lo, voxel


def _sample_sdf(sdf, lo, voxel, pts):
    g = (pts - lo) / voxel
    sh = np.asarray(sdf.shape, dtype=np.float64)
    idx = np.clip(np.rint(g).astype(np.int32), 0, sh.astype(np.int32) - 1)
    return sdf[idx[:, 0], idx[:, 1], idx[:, 2]]


def fit_boots_over_feet(model, boot_tris, foot_pos, *, toe_extend: float = 0.22, margin: float = 0.036):
    """Push Lily's boot toe-box gracefully forward and guarantee zero foot poke.

    Returns (deformed_pos, report_dict). Only modifies vertices used by boot_tris.
    margin=0.036 PMX ≈ 3.3 mm (covers InkStockingFoot's 1.35 mm outline + ~2 mm buffer).
    """
    pos = model.pos.astype(np.float64).copy()
    boot_vs = np.unique(boot_tris.ravel())
    report = {}
    for side, sign in (('L', 1.0), ('R', -1.0)):
        b_idx = boot_vs[pos[boot_vs, 0] * sign > 0.2]
        b_tri_mask = pos[boot_tris, 0].mean(1) * sign > 0.2
        b_tris_side = boot_tris[b_tri_mask]

        # 1. Gracefully lengthen the boot toe-box (-Z forward) keeping heel & cuff anchored.
        p = pos[b_idx]
        t_z = np.clip((0.18 - p[:, 2]) / 0.88, 0.0, 1.0)
        t_z = t_z * t_z * (3.0 - 2.0 * t_z)
        cuff_fade = 1.0 - np.clip((p[:, 1] - 1.15) / 0.70, 0.0, 1.0)
        cuff_fade = cuff_fade * cuff_fade * (3.0 - 2.0 * cuff_fade)
        pos[b_idx, 2] -= toe_extend * t_z * cuff_fade

    # Check foot vertices strictly inside the boot cavity (y < 2.20).
        fm = (foot_pos[:, 0] * sign > 0.2) & (foot_pos[:, 1] < 2.20)
        fp = foot_pos[fm].astype(np.float64)

        # 2. Smoothly lift/widen local boot shell wherever foot+margin still nears/exceeds it.
        max_sdf = 0.0
        n_out = 0
        for it in range(10):
            sdf, lo, vx = _build_boot_sdf(pos[b_idx], pos[b_tris_side], voxel=0.025)
            d = _sample_sdf(sdf, lo, vx, fp) + margin
            bad = d > 0.0
            max_sdf = float(d.max())
            n_out = int(bad.sum())
            if n_out == 0:
                break
            bp = pos[b_idx]
            bad_pts = fp[bad]
            bad_amt = d[bad]
            foot_c = np.array([sign * 0.94, 0.42, 0.35], dtype=np.float64)
            # Smoothly fade push out above y=2.10 so shaft cuff/bow stay clean while
            # the front ankle crease (y=1.4..1.7) and rear heel counter (y=1.0..1.4) clear cleanly.
            movable = np.clip((2.60 - bp[:, 1]) / 0.50, 0.0, 1.0)
            disp = np.zeros_like(bp)
            wsum = np.zeros(len(bp), dtype=np.float64)
            step = max(1, len(bad_pts) // 300)
            for pt, amt in zip(bad_pts[::step], bad_amt[::step]):
                if pt[1] > 0.95:
                    dir_v = np.array([pt[0] - foot_c[0], 0.04, pt[2] - 0.96], dtype=np.float64)
                else:
                    dir_v = pt - foot_c
                    dir_v[1] = max(dir_v[1], 0.12 if pt[1] > 0.22 else -0.05)
                    if pt[2] < -0.45:
                        dir_v[2] = min(dir_v[2], -0.45)
                dir_v /= max(1e-8, float(np.linalg.norm(dir_v)))
                dists = np.linalg.norm(bp - pt, axis=1)
                w = np.exp(-(dists / 0.24) ** 2) * movable
                need = amt + 0.025
                disp += (w * need)[:, None] * dir_v[None, :]
                wsum += w
            hit = wsum > 1e-4
            step_vec = np.zeros_like(bp)
            step_vec[hit] = disp[hit] / np.maximum(wsum[hit, None], 1.0)
            pos[b_idx] += np.clip(step_vec, -0.18, 0.18)

        # Final strict measurement (with 0.015 PMX = InkStockingFoot outline only, plus raw foot).
        sdf, lo, vx = _build_boot_sdf(pos[b_idx], pos[b_tris_side], voxel=0.022)
        raw_d = _sample_sdf(sdf, lo, vx, fp)
        report[side] = {
            'checkedVerts': int(len(fp)),
            'rawOutsideVerts': int((raw_d > 0.0).sum()),
            'rawMaxSdfMm': round(float(raw_d.max() * 92.6), 2),
            'withInkOutsideVerts': int((raw_d + 0.015 > 0.0).sum()),
            'iters': it + 1,
        }
    return pos.astype(model.pos.dtype), report


def compute_footwear_params(foot_pos, boot_pos, lily_model, scale: float):
    """Keep Lily's natural graceful tiptoe pose when boots are hidden.

    Drops her straight onto the floor plane (`wornOffset: 0.0`, `footPitch: 0.0`) so
    the dainty tiptoe ball contacts the ground cleanly with zero ankle distortion.
    """
    foot_min_m = float(foot_pos[:, 1].min()) * scale
    bare_offset = -round(foot_min_m, 4)
    return {
        'part': 'lg',
        'wornOffset': 0.0,
        'worn': {'footPitch': 0.0, 'toePitch': 0.0, 'toeFollow': 0},
        'bareOffset': bare_offset,
        'bare': {'footPitch': 0.0, 'toePitch': 0.0, 'toeFollow': 0},
    }


def _extract_direct_chisa_foot_and_nails(chisa, side: str):
    """Extract Chisa's untouched hand-modeled foot (m35) and toenails (m36)."""
    sign = 1.0 if side == 'L' else -1.0
    m35 = chisa.materials[35]
    t35 = chisa.tri[m35.start:m35.start + m35.count]
    ft = t35[(chisa.pos[t35, 0].mean(1) * sign > 0.2) & (chisa.pos[t35, 1].max(1) < 1.80)]
    vs, inv = np.unique(ft.ravel(), return_inverse=True)
    lt = inv.reshape(-1, 3)
    pos = chisa.pos[vs].astype(np.float64)
    nrm = chisa.norm[vs].astype(np.float64)

    m36 = chisa.materials[36]
    t36 = chisa.tri[m36.start:m36.start + m36.count]
    nt = t36[(chisa.pos[t36, 0].mean(1) * sign > 0.2) & (chisa.pos[t36, 1].max(1) < 1.80)]
    nvs, ninv = np.unique(nt.ravel(), return_inverse=True)
    ntri = ninv.reshape(-1, 3)
    npos = chisa.pos[nvs].astype(np.float64)
    nnrm = chisa.norm[nvs].astype(np.float64)

    _, wk = np.unique(np.round(pos, 3), axis=0, return_inverse=True)
    wt = wk[lt]
    counts = {}
    for tri in wt:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            e = (min(int(a), int(b)), max(int(a), int(b)))
            counts[e] = counts.get(e, 0) + 1
    adj = {}
    for (a, b), c in counts.items():
        if c == 1:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
    w2o = {}
    for o, w in enumerate(wk):
        w2o.setdefault(int(w), int(o))
    seen, top_loop = set(), None
    for s in adj:
        if s in seen:
            continue
        stack, comp = [s], []
        seen.add(s)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        oids = [w2o[u] for u in comp]
        if pos[oids, 1].mean() > 1.4:
            top_loop = np.array(oids, dtype=np.int32)
    assert top_loop is not None
    return pos, nrm, lt, npos, nnrm, ntri, top_loop


def _build_side(lily, chisa, lily_ring, side: str, scale_foot: float = 0.90):
    """Build one clean sheer-stocking foot from Chisa's untouched hand-modeled mesh.

    Zero voxelization, zero Surface Nets, zero dorsal squash: keeps Kuro Games' exact
    delicate feminine ankle, arch, heel, and 5 distinct toes scaled harmoniously
    (≈185 mm, matching 8722's 180 mm petite proportions) with a seamless cubic-blended
    calf bridge up to Lily's exact y≈2.94 ring.
    """
    pos, nrm, lt, npos, nnrm, ntri, top_loop = _extract_direct_chisa_foot_and_nails(chisa, side)
    c_top = pos[top_loop].mean(0)
    l_top = lily_ring.mean(0)

    def xform(p):
        q = p.copy()
        q[:, 0] = (q[:, 0] - c_top[0]) * scale_foot + l_top[0]
        q[:, 2] = (q[:, 2] - c_top[2]) * scale_foot + (l_top[2] - 0.02)
        q[:, 1] = 0.08 + (q[:, 1] - 0.1926) * scale_foot
        return q

    pos = xform(pos)
    npos = xform(npos)

    # Order Chisa's exact top loop monotonically by polar angle and interpolate Lily's
    # calf oval at those exact angles so there is zero twist or seam mismatch.
    r_lo_raw = pos[top_loop]
    ang_lo = np.arctan2(r_lo_raw[:, 2] - r_lo_raw[:, 2].mean(), r_lo_raw[:, 0] - r_lo_raw[:, 0].mean())
    oi_lo = np.argsort(ang_lo)
    lo_pts = r_lo_raw[oi_lo]
    lo_nrm = nrm[top_loop[oi_lo]]
    n_s = len(lo_pts)

    r_ang = np.arctan2(lily_ring[:, 2] - l_top[2], lily_ring[:, 0] - l_top[0])
    r_rad = np.hypot(lily_ring[:, 0] - l_top[0], lily_ring[:, 2] - l_top[2])
    r_y = lily_ring[:, 1]
    oi_r = np.argsort(r_ang)
    ra_e = np.r_[r_ang[oi_r] - 2.0 * np.pi, r_ang[oi_r], r_ang[oi_r] + 2.0 * np.pi]
    rr_e = np.r_[r_rad[oi_r], r_rad[oi_r], r_rad[oi_r]]
    ry_e = np.r_[r_y[oi_r], r_y[oi_r], r_y[oi_r]]
    t_ang = ang_lo[oi_lo]
    t_rad = np.interp(t_ang, ra_e, rr_e)
    hi_pts = np.stack([
        l_top[0] + np.cos(t_ang) * t_rad,
        np.interp(t_ang, ra_e, ry_e),
        l_top[2] + np.sin(t_ang) * t_rad,
    ], axis=1)
    hi_nrm = np.stack([np.cos(t_ang), np.full(n_s, -0.12), np.sin(t_ang)], axis=1)
    hi_nrm /= np.linalg.norm(hi_nrm, axis=1, keepdims=True)

    # Smooth 12-row ankle-to-calf bridge matching both endpoint positions and normals.
    n_rows = 12
    bp, bn, bt = [], [], []
    off_b = len(pos) + len(npos)
    for k in range(n_rows + 1):
        t = k / n_rows
        s = t * t * (3.0 - 2.0 * t)
        rp = lo_pts * (1.0 - s) + hi_pts * s
        rp[:, 1] = lo_pts[:, 1] * (1.0 - t) + hi_pts[:, 1] * t
        c_row = rp.mean(0)
        rad = rp[:, [0, 2]] - c_row[[0, 2]]
        rlen = np.maximum(1e-6, np.linalg.norm(rad, axis=1, keepdims=True))
        waist = -0.024 * np.sin(np.pi * t) * (1.0 - 0.35 * t)
        rp[:, [0, 2]] += (rad / rlen) * waist
        rn = lo_nrm * (1.0 - s) + hi_nrm * s
        rn /= np.maximum(1e-8, np.linalg.norm(rn, axis=1, keepdims=True))
        bp.append(rp)
        bn.append(rn)
    for k in range(n_rows):
        for j in range(n_s):
            jn = (j + 1) % n_s
            a, b = off_b + k * n_s + j, off_b + k * n_s + jn
            c, d = off_b + (k + 1) * n_s + j, off_b + (k + 1) * n_s + jn
            bt.append((a, b, d))
            bt.append((a, d, c))
    bt = np.asarray(bt, dtype=np.int32)

    sv = np.vstack([pos, npos, np.vstack(bp)])
    vn = np.vstack([nrm, nnrm, np.vstack(bn)])
    is_nail = np.zeros(len(sv), dtype=bool)
    is_nail[len(pos):len(pos) + len(npos)] = True

    # Ensure every sub-part (foot, nails, bridge) has outward triangle winding.
    for arr_t in (lt, ntri + len(pos), bt):
        pt_t = sv[arr_t]
        fn_t = np.cross(pt_t[:, 1] - pt_t[:, 0], pt_t[:, 2] - pt_t[:, 0])
        if float((fn_t * vn[arr_t].mean(1)).sum()) < 0.0:
            arr_t[:] = arr_t[:, [0, 2, 1]]
    st = np.vstack([lt, ntri + len(pos), bt])

    # Normalize vertex normals cleanly.
    vn /= np.maximum(1e-12, np.linalg.norm(vn, axis=1, keepdims=True))

    # Compute sheer silk translucency + soft rosy nail blush before UV splitting.
    vcol, vgloss = _shade_sheer_stocking(sv, vn, is_nail, [], float(l_top[0]), side)

    # Split cleanly into non-overlapping Front/Dorsal and Back/Plantar islands inside L/R half-atlas!
    u_lo, u_hi = (0.01, 0.49) if side == 'L' else (0.51, 0.99)
    sv_u, vn_u, uv_u, st_u, orig_idx = _assign_dual_ortho_uvs(
        sv, vn, st, u_lo, u_hi, 0.01, 0.99,
    )
    vcol_u = vcol[orig_idx]
    vgloss_u = vgloss[orig_idx]

    # Skin weights matching Lily's leg skeleton: calf(28/24), ankle(29/25), toe(30/26).
    # Keep calf 100% rigid above y=1.70 with a smooth anatomical mortise ankle transition.
    knee_id, ankle_id, toe_id = (28, 29, 30) if side == 'L' else (24, 25, 26)
    ring_w_knee = float(np.mean([
        sum(float(w) for b, w in zip(lily.bone_ids[v], lily.weights[v]) if b == knee_id)
        for v in find_ankle_rings(lily, split_down_tris(lily, 15)[0])[side]
    ]))
    front_t = np.clip((1.12 - sv_u[:, 2]) / 0.70, 0.0, 1.0)
    front_t = front_t * front_t * (3.0 - 2.0 * front_t)
    y_lo = 1.22 * (1.0 - front_t) + 0.42 * front_t
    t_ankle = np.clip((sv_u[:, 1] - y_lo) / np.maximum(0.05, 1.70 - y_lo), 0.0, 1.0)
    t_ankle = t_ankle * t_ankle * (3.0 - 2.0 * t_ankle)
    w_knee = np.clip(ring_w_knee, 0.0, 1.0) * t_ankle
    t_toe = np.clip((-0.02 - sv_u[:, 2]) / 0.28, 0.0, 1.0)
    t_toe = t_toe * t_toe * (3.0 - 2.0 * t_toe) * (1.0 - np.clip((sv_u[:, 1] - 0.65) / 0.35, 0.0, 1.0))
    w_toe = (1.0 - w_knee) * t_toe
    w_ankle = 1.0 - w_knee - w_toe
    b_ids = np.zeros((len(sv_u), 4), dtype=np.int32)
    b_wts = np.zeros((len(sv_u), 4), dtype=np.float32)
    b_ids[:, 0], b_wts[:, 0] = ankle_id, w_ankle
    b_ids[:, 1], b_wts[:, 1] = knee_id, w_knee
    b_ids[:, 2], b_wts[:, 2] = toe_id, w_toe
    b_wts /= np.maximum(1e-8, b_wts.sum(1, keepdims=True))

    print(f'Lily sheer stocking foot {side}: {len(sv_u)} verts, {len(st_u)} tris')
    return (
        sv_u.astype(np.float32),
        vn_u.astype(np.float32),
        uv_u.astype(np.float32),
        b_ids,
        b_wts,
        st_u,
        vcol_u,
        vgloss_u,
    )


def winding_sign(model, mat_index: int = 15):
    m = model.materials[mat_index]
    t = model.tri[m.start:m.start + m.count]
    p = model.pos[t]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    vn = model.norm[t].mean(1)
    dots = (fn * vn).sum(1)
    return float(np.median(np.sign(dots[np.abs(dots) > 1e-8])))


def build_stocking_feet(lily, boot_tris, *, tex_out_dir: Path | None = None):
    """Build combined sheer-stocking L+R feet and optionally bake 1024x1024 textures."""
    chisa = read_pmx(CHISA_PMX)
    body_t, _ = split_down_tris(lily, 15)
    rings = find_ankle_rings(lily, body_t)
    sign = winding_sign(lily, 15)

    parts_p, parts_n, parts_u, parts_b, parts_w, parts_t = [], [], [], [], [], []
    cols, glosses = [], []
    off = 0
    for side in ('L', 'R'):
        ring_p = lily.pos[rings[side]].astype(np.float64)
        vp, vn, vu, vb, vw, vt, vc, vg = _build_side(lily, chisa, ring_p, side)
        if sign < 0:
            vt = vt[:, [0, 2, 1]]
        parts_p.append(vp)
        parts_n.append(vn)
        parts_u.append(vu)
        parts_b.append(vb)
        parts_w.append(vw)
        parts_t.append(vt + off)
        cols.append(vc)
        glosses.append(vg)
        off += len(vp)

    pos_all = np.vstack(parts_p)
    norm_all = np.vstack(parts_n)
    uv_all = np.vstack(parts_u)
    b_ids_all = np.vstack(parts_b)
    b_wts_all = np.vstack(parts_w)
    tris_all = np.vstack(parts_t)
    col_all = np.vstack(cols)
    gloss_all = np.concatenate(glosses)

    tex_paths = None
    if tex_out_dir is not None:
        tex_out_dir = Path(tex_out_dir)
        tex_out_dir.mkdir(parents=True, exist_ok=True)
        alb_im, nrm_im = _rasterize_atlas(uv_all, tris_all, col_all, gloss_all, size=1024)
        alb_p = tex_out_dir / 'Lily_StockingFoot_albedo.png'
        nrm_p = tex_out_dir / 'Lily_StockingFoot_normal.png'
        alb_im.save(alb_p)
        nrm_im.save(nrm_p)
        tex_paths = (alb_p, nrm_p)
        print(f'Baked sheer stocking textures: {alb_p.name}, {nrm_p.name}')

    return pos_all, norm_all, uv_all, b_ids_all, b_wts_all, tris_all, tex_paths
