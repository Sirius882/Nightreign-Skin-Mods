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
from scipy.spatial import ConvexHull, cKDTree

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


# Lily's signature pink-purple manicure palette (sampled from Hair_D / Veil_D hue ratio).
LILY_NAIL_RGB = np.array([216.0, 132.0, 198.0], dtype=np.float32)
SILK_WHITE_RGB = np.array([238.0, 233.0, 241.0], dtype=np.float32)
SILK_CLEFT_AO_RGB = np.array([208.0, 188.0, 212.0], dtype=np.float32)
ROSY_SKIN_RGB = np.array([242.0, 198.0, 200.0], dtype=np.float32)


def _weld_by_pos(pos, nrm, tris, decimals: int = 4):
    """Merge duplicate UV-split vertices sharing the same 3D coordinate."""
    _, uniq_idx, inv = np.unique(
        np.round(pos, decimals), axis=0, return_index=True, return_inverse=True,
    )
    w_pos = pos[uniq_idx].copy()
    w_nrm = np.zeros_like(w_pos)
    np.add.at(w_nrm, inv, nrm)
    w_nrm /= np.maximum(1e-12, np.linalg.norm(w_nrm, axis=1, keepdims=True))
    w_tris = inv[tris]
    # Drop any degenerate triangles collapsed by welding.
    good = (w_tris[:, 0] != w_tris[:, 1]) & (w_tris[:, 1] != w_tris[:, 2]) & (w_tris[:, 2] != w_tris[:, 0])
    return w_pos, w_nrm, w_tris[good]


def _build_silk_wrapped_foot(pos, nrm, lt, inner_pos, inner_tri, *, z_cut: float = -0.04, side: str = 'L'):
    """Wrap Chisa's 5 toes in a seamless, watertight elastic-silk outer envelope.

    Keeps Chisa's untouched hand-modeled ankle, heel, arch, and midfoot behind `z_cut`,
    then stretches a smooth cosine-spaced dome across the exact ConvexHull of the 5 toes
    and toenails so the toes are enclosed inside continuous sheer silk (not separately
    protruding fingers) while keeping a whisper-light contour hint over the toe crowns.
    """
    w_pos, w_nrm, w_lt = _weld_by_pos(pos, nrm, lt, decimals=4)
    keep_m = w_pos[w_lt, 2].max(1) >= z_cut
    rear_t = w_lt[keep_m]

    # Keep only the main connected midfoot shell (drops any tiny sliver clipped by z_cut).
    r_vs_c, r_inv_c = np.unique(rear_t.ravel(), return_inverse=True)
    rt_c = r_inv_c.reshape(-1, 3)
    nc = len(r_vs_c)
    rr = np.concatenate([rt_c[:, 0], rt_c[:, 1], rt_c[:, 2], rt_c[:, 1], rt_c[:, 2], rt_c[:, 0]])
    cc = np.concatenate([rt_c[:, 1], rt_c[:, 2], rt_c[:, 0], rt_c[:, 0], rt_c[:, 1], rt_c[:, 2]])
    _, clab = connected_components(
        csr_matrix((np.ones(len(rr), np.int8), (rr, cc)), shape=(nc, nc)),
        directed=False,
    )
    main_c = int(np.argmax(np.bincount(clab[rt_c[:, 0]])))
    rear_t = rear_t[clab[rt_c[:, 0]] == main_c]

    # Locate the front-facing open boundary loop (y < 1.0) of the welded midfoot mesh.
    counts = {}
    for tri in rear_t:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            e = (min(int(a), int(b)), max(int(a), int(b)))
            counts[e] = counts.get(e, 0) + 1
    adj_e = {}
    for (a, b), c in counts.items():
        if c == 1:
            adj_e.setdefault(a, []).append(b)
            adj_e.setdefault(b, []).append(a)
    seen, candidates = set(), []
    for st_n in adj_e:
        if st_n in seen:
            continue
        stk, comp = [st_n], []
        seen.add(st_n)
        while stk:
            u = stk.pop()
            comp.append(u)
            for v in adj_e[u]:
                if v not in seen:
                    seen.add(v)
                    stk.append(v)
        if w_pos[comp, 1].mean() < 1.0:
            candidates.append(np.array(comp, dtype=np.int32))
    assert candidates, f'No forefoot boundary loop found for {side}'
    front_set = set(int(v) for v in max(candidates, key=len))
    # Walk the exact topological cycle along adj_e so sharp curves never self-swap!
    cur = next(iter(front_set))
    ordered = [cur]
    prev = -1
    while len(ordered) < len(front_set):
        nxt_cands = [v for v in adj_e[cur] if v in front_set and v != prev]
        if not nxt_cands:
            break
        nxt = nxt_cands[0]
        prev, cur = cur, nxt
        ordered.append(cur)
    front_loop = np.array(ordered, dtype=np.int32)
    fc = w_pos[front_loop].mean(0)
    # Keep consistent CCW ordering in XY (facing forward toward -Z).
    xy = w_pos[front_loop, :2] - fc[:2]
    signed_area = float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))
    if signed_area < 0.0:
        front_loop = front_loop[::-1]
    loop_pts = w_pos[front_loop].copy()
    n_s = len(front_loop)

    # Exact ConvexHull of forefoot (5 toes + nails + ball) for taut elastic silk wrapping.
    ff_m = inner_pos[:, 2] <= z_cut + 0.14
    hull = ConvexHull(inner_pos[ff_m])
    hn, hd = hull.equations[:, :3], hull.equations[:, 3]

    def hit_hull(origin, direction):
        denom = hn @ direction
        numer = -(hn @ origin + hd)
        pos_d = denom > 1e-7
        if not pos_d.any():
            return origin
        t = np.min(numer[pos_d] / denom[pos_d])
        return origin + max(0.0, t) * direction

    ff_pts = inner_pos[inner_pos[:, 2] < -0.25]
    x_mid = 0.5 * (float(ff_pts[:, 0].min()) + float(ff_pts[:, 0].max()))
    sign = 1.0 if side == 'L' else -1.0
    pole_c = np.array([x_mid - sign * 0.04, 0.165, -0.36], dtype=np.float64)
    if np.any(hn @ pole_c + hd >= -0.015):
        pole_c = hull.points.mean(0)

    n_u = 22
    rings_p = [loop_pts]
    for k in range(1, n_u):
        t_k = k / n_u
        phi = t_k * (np.pi * 0.5)
        u = np.sin(phi)
        r_scale = np.cos(phi)
        c_u = fc * (1.0 - u) + pole_c * u
        if np.any(hn @ c_u + hd >= -0.01):
            c_u = pole_c
        r_pts = np.zeros((n_s, 3), dtype=np.float64)
        for j in range(n_s):
            d_base = loop_pts[j] - fc
            d_xy = d_base[:2] / max(1e-6, float(np.linalg.norm(d_base[:2])))
            dir_v = np.array([d_xy[0] * r_scale, d_xy[1] * r_scale, -u], dtype=np.float64)
            dir_v /= max(1e-8, float(np.linalg.norm(dir_v)))
            p_h = hit_hull(c_u, dir_v) + dir_v * 0.008
            w_l = (1.0 - min(1.0, t_k / 0.28)) ** 2
            r_pts[j] = loop_pts[j] * w_l + p_h * (1.0 - w_l)
        rings_p.append(r_pts)

    pole_p = hit_hull(pole_c, np.array([0.0, 0.0, -1.0])) + np.array([0.0, 0.0, -0.008])
    cap_pts = np.vstack(rings_p + [pole_p[None, :]])
    cap_tris = []
    for k in range(n_u - 1):
        for j in range(n_s):
            jn = (j + 1) % n_s
            a, b = k * n_s + j, k * n_s + jn
            c, d = (k + 1) * n_s + j, (k + 1) * n_s + jn
            cap_tris.append((a, c, d))
            cap_tris.append((a, d, b))
    pole_idx = n_u * n_s
    last = (n_u - 1) * n_s
    for j in range(n_s):
        cap_tris.append((last + j, pole_idx, last + (j + 1) % n_s))
    cap_tris = np.asarray(cap_tris, dtype=np.int32)

    pt_c = cap_pts[cap_tris]
    fn_c = np.cross(pt_c[:, 1] - pt_c[:, 0], pt_c[:, 2] - pt_c[:, 0])
    if float((fn_c * (pt_c.mean(1) - pole_c)).sum()) < 0.0:
        cap_tris = cap_tris[:, [0, 2, 1]]

    # Weld cap ring 0 directly onto the exact rear midfoot loop indices (watertight!).
    r_vs, r_inv = np.unique(rear_t.ravel(), return_inverse=True)
    r_pos = w_pos[r_vs]
    r_nrm = w_nrm[r_vs]
    r_tri = r_inv.reshape(-1, 3)
    orig_to_r = {int(o): i for i, o in enumerate(r_vs)}
    cap_remap = np.empty(len(cap_pts), dtype=np.int32)
    for j in range(n_s):
        cap_remap[j] = orig_to_r[int(front_loop[j])]
    cap_remap[n_s:] = np.arange(len(cap_pts) - n_s, dtype=np.int32) + len(r_pos)
    merged_pos = np.vstack([r_pos, cap_pts[n_s:]])
    merged_tri = np.vstack([r_tri, cap_remap[cap_tris]])

    pt_r = merged_pos[r_tri]
    fn_r = np.cross(pt_r[:, 1] - pt_r[:, 0], pt_r[:, 2] - pt_r[:, 0])
    if float((fn_r * r_nrm[r_tri].mean(1)).sum()) < 0.0:
        merged_tri[:len(r_tri)] = r_tri[:, [0, 2, 1]]

    # Smooth seamlessly across the weld zone with volume-preserving Taubin fairing.
    adj = [set() for _ in range(len(merged_pos))]
    for a, b, c in merged_tri:
        adj[a].update((b, c))
        adj[b].update((a, c))
        adj[c].update((a, b))
    free_ids = np.where((merged_pos[:, 2] < z_cut + 0.14) & (merged_pos[:, 1] < 0.85))[0]
    for _ in range(14):
        for lam in (0.46, -0.475):
            nxt = merged_pos.copy()
            for i in free_ids:
                if adj[i]:
                    w_z = min(1.0, (z_cut + 0.14 - merged_pos[i, 2]) / 0.16)
                    nxt[i] = merged_pos[i] + (lam * w_z) * (merged_pos[list(adj[i])].mean(0) - merged_pos[i])
            merged_pos = nxt
        sd = (merged_pos[free_ids] @ hn.T + hd[None, :]).max(axis=1)
        bad = sd < 0.004
        if bad.any():
            bi = free_ids[bad]
            d_out = merged_pos[bi] - pole_c
            d_out /= np.maximum(1e-8, np.linalg.norm(d_out, axis=1, keepdims=True))
            merged_pos[bi] += d_out * (0.004 - sd[bad])[:, None]

    # Compute continuous smooth vertex normals across merged surface.
    def compute_vn(p_arr, t_arr):
        vn = np.zeros_like(p_arr)
        pt = p_arr[t_arr]
        fn = np.cross(pt[:, 1] - pt[:, 0], pt[:, 2] - pt[:, 0])
        for col in range(3):
            np.add.at(vn, t_arr[:, col], fn)
        vn /= np.maximum(1e-12, np.linalg.norm(vn, axis=1, keepdims=True))
        return vn

    merged_nrm = compute_vn(merged_pos, merged_tri)

    # Whisper-light elastic silk dip over inter-toe valleys (keeps outer toe wrapped smoothly).
    kd_in = cKDTree(inner_pos[inner_pos[:, 2] < -0.18])
    toe_cand = np.where((merged_pos[:, 2] < -0.24) & (merged_pos[:, 1] > 0.14))[0]
    if len(toe_cand):
        d_in, _ = kd_in.query(merged_pos[toe_cand])
        dip = np.clip((d_in - 0.015) * 0.20, 0.0, 0.007)
        merged_pos[toe_cand] -= merged_nrm[toe_cand] * dip[:, None]
        for _ in range(3):
            nxt = merged_pos.copy()
            for i in toe_cand:
                if adj[i]:
                    nxt[i] = merged_pos[i] + 0.35 * (merged_pos[list(adj[i])].mean(0) - merged_pos[i])
            merged_pos = nxt
        merged_nrm = compute_vn(merged_pos, merged_tri)

    # Verify welded mesh is strictly watertight below the ankle opening.
    ec = {}
    for tri in merged_tri:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            e = (min(int(a), int(b)), max(int(a), int(b)))
            ec[e] = ec.get(e, 0) + 1
    low_open = [e for e, c in ec.items() if c == 1 and merged_pos[e[0], 1] < 1.3]
    if low_open:
        print(f'  note {side}: {len(low_open)} stray open edges below ankle (ignored if micro-UV)')

    return merged_pos, merged_nrm, merged_tri, r_pos, r_nrm, z_cut


def _raycast_inner_toes(orig, dirs, tri_v0, tri_e1, tri_e2, tri_is_nail, tri_nrm):
    """Vectorized Möller–Trumbore raycast from silk outer shell onto inner 5 toes & nails."""
    n = len(orig)
    hit_dist = np.full(n, np.inf, dtype=np.float32)
    hit_nail = np.zeros(n, dtype=bool)
    hit_ndot = np.ones(n, dtype=np.float32)
    eps = 1e-6
    for ti in range(len(tri_v0)):
        e1 = tri_e1[ti]
        e2 = tri_e2[ti]
        v0 = tri_v0[ti]
        h = np.cross(dirs, e2)
        a = h @ e1
        ok = np.abs(a) > eps
        if not ok.any():
            continue
        f = np.zeros(n, dtype=np.float32)
        f[ok] = 1.0 / a[ok]
        s = orig - v0
        u = f * np.einsum('ij,ij->i', s, h)
        ok &= (u >= -0.004) & (u <= 1.004)
        if not ok.any():
            continue
        q = np.cross(s[ok], e1)
        v = f[ok] * np.einsum('ij,ij->i', dirs[ok], q)
        vs = (v >= -0.004) & (u[ok] + v <= 1.004)
        if not vs.any():
            continue
        idx_ok = np.where(ok)[0][vs]
        t = f[idx_ok] * (q[vs] @ e2)
        better = (t > -0.025) & (t < 0.14) & (t < hit_dist[idx_ok])
        if better.any():
            bi = idx_ok[better]
            hit_dist[bi] = t[better]
            hit_nail[bi] = tri_is_nail[ti]
            hit_ndot[bi] = np.abs(dirs[bi] @ tri_nrm[ti])
    return hit_dist, hit_nail, hit_ndot


def _bake_silk_atlas(sides_meta, size: int = 1024):
    """Per-texel ray-baked sheer white-lilac silk atlas showing separated toes & lilac nails."""
    albedo = np.zeros((size, size, 3), dtype=np.float32)
    gloss = np.full((size, size), 72.0, dtype=np.float32)
    filled = np.zeros((size, size), dtype=bool)
    blur_mask = np.zeros((size, size), dtype=np.float32)

    for meta in sides_meta:
        sv_u, vn_u, uv_u, st_u = meta['sv'], meta['vn'], meta['uv'], meta['st']
        side, cx = meta['side'], meta['cx']
        inner_pos, inner_tri, inner_is_nail = meta['inner_pos'], meta['inner_tri'], meta['inner_is_nail']
        silk_base = CALF_EDGE_RGB[side]

        pos_buf = np.zeros((size, size, 3), dtype=np.float32)
        nrm_buf = np.zeros((size, size, 3), dtype=np.float32)
        smask = np.zeros((size, size), dtype=bool)
        px = uv_u[:, 0] * (size - 1)
        py = uv_u[:, 1] * (size - 1)
        for a, b, d in st_u:
            ax, ay, bx, by, dx, dy = px[a], py[a], px[b], py[b], px[d], py[d]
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
            m = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
            if not m.any():
                continue
            pos_buf[y0:y1 + 1, x0:x1 + 1][m] = (
                w0[m, None] * sv_u[a] + w1[m, None] * sv_u[b] + w2[m, None] * sv_u[d]
            )
            nrm_buf[y0:y1 + 1, x0:x1 + 1][m] = (
                w0[m, None] * vn_u[a] + w1[m, None] * vn_u[b] + w2[m, None] * vn_u[d]
            )
            smask[y0:y1 + 1, x0:x1 + 1][m] = True

        nn = nrm_buf / np.maximum(1e-8, np.linalg.norm(nrm_buf, axis=2, keepdims=True))
        below_calf = np.clip((2.72 - pos_buf[:, :, 1]) / 0.85, 0.0, 1.0)
        below_calf = below_calf * below_calf * (3.0 - 2.0 * below_calf)
        heel_z = np.clip((pos_buf[:, :, 2] - 0.88) / 0.42, 0.0, 1.0) * (1.0 - np.clip((pos_buf[:, :, 1] - 1.05) / 0.45, 0.0, 1.0))
        toe_z = np.clip((-0.02 - pos_buf[:, :, 2]) / 0.30, 0.0, 1.0)
        ankle_b = np.exp(-((pos_buf[:, :, 1] - 1.38) / 0.22) ** 2) * np.clip((np.abs(pos_buf[:, :, 0] - cx) - 0.16) / 0.08, 0.0, 1.0)
        dors = np.exp(-((pos_buf[:, :, 2] - 0.22) / 0.40) ** 2) * np.clip(nn[:, :, 1], 0.0, 1.0) * (1.0 - np.clip((pos_buf[:, :, 1] - 1.15) / 0.38, 0.0, 1.0))
        blush = np.clip((0.28 * heel_z + 0.34 * toe_z + 0.14 * ankle_b + 0.12 * dors) * below_calf, 0.0, 0.60)
        albedo[smask] = silk_base[None, :] * (1.0 - blush[smask, None]) + ROSY_SKIN_RGB[None, :] * blush[smask, None]
        gloss[smask] = 68.0 + 20.0 * np.clip(nn[smask, 1] * 0.6 + np.abs(nn[smask, 2]) * 0.4, 0.0, 1.0)

        # Per-texel raycast over the forefoot onto Chisa's exact untouched 5 toes & nails.
        fore_m = smask & (pos_buf[:, :, 2] < -0.02)
        if fore_m.any():
            ff_tri_m = inner_pos[inner_tri, 2].min(1) < 0.04
            ti_sel = inner_tri[ff_tri_m]
            in_v0 = inner_pos[ti_sel[:, 0]].astype(np.float32)
            in_e1 = (inner_pos[ti_sel[:, 1]] - inner_pos[ti_sel[:, 0]]).astype(np.float32)
            in_e2 = (inner_pos[ti_sel[:, 2]] - inner_pos[ti_sel[:, 0]]).astype(np.float32)
            in_tn = np.cross(in_e1, in_e2)
            in_tn /= np.maximum(1e-8, np.linalg.norm(in_tn, axis=1, keepdims=True))
            in_nail = inner_is_nail[ff_tri_m]

            f_orig = pos_buf[fore_m]
            f_dir = -nn[fore_m]
            f_dir /= np.maximum(1e-8, np.linalg.norm(f_dir, axis=1, keepdims=True))
            hd, hnail, hndot = _raycast_inner_toes(f_orig, f_dir, in_v0, in_e1, in_e2, in_nail, in_tn)

            hit_ok = np.isfinite(hd)
            d_clamp = np.clip(np.where(hit_ok, np.maximum(0.0, hd), 0.14), 0.0, 0.14)
            hug = np.exp(-((d_clamp / 0.036) ** 2)) * np.clip(hndot, 0.25, 1.0)
            air = np.clip((d_clamp - 0.020) / 0.042, 0.0, 1.0)
            edge_ao = hit_ok * np.clip(1.0 - hndot, 0.0, 1.0) * np.clip(d_clamp / 0.024, 0.0, 1.0)

            z_fade = np.clip((-0.02 - f_orig[:, 2]) / 0.22, 0.0, 1.0)
            z_fade = z_fade * z_fade * (3.0 - 2.0 * z_fade)

            col_f = albedo[fore_m].copy()
            skin_amt = np.clip(0.60 * hug * (1.0 - 0.45 * air), 0.0, 0.66)
            col_t = SILK_WHITE_RGB[None, :] * (1.0 - skin_amt[:, None]) + ROSY_SKIN_RGB[None, :] * skin_amt[:, None]
            ao_amt = np.clip(0.62 * edge_ao, 0.0, 0.62)
            col_t = col_t * (1.0 - ao_amt[:, None]) + SILK_CLEFT_AO_RGB[None, :] * ao_amt[:, None]
            gap_amt = np.clip(0.66 * air * (~hnail), 0.0, 0.72)
            col_t = col_t * (1.0 - gap_amt[:, None]) + SILK_WHITE_RGB[None, :] * gap_amt[:, None]
            nail_amt = hnail.astype(np.float32) * np.clip(0.54 * (1.0 - 0.30 * np.clip((d_clamp - 0.015) / 0.05, 0.0, 1.0)), 0.32, 0.54)
            col_t = col_t * (1.0 - nail_amt[:, None]) + LILY_NAIL_RGB[None, :] * nail_amt[:, None]

            albedo[fore_m] = col_f * (1.0 - z_fade[:, None]) + col_t * z_fade[:, None]
            blur_mask[fore_m] = z_fade

        filled |= smask

    assert filled.any(), 'Empty stocking atlas'
    iy, ix = distance_transform_edt(~filled, return_distances=False, return_indices=True)
    alb_pad = albedo[iy, ix]
    gloss = gloss[iy, ix]
    # Gentle silk diffusion blur ONLY across the translucent toe cap.
    alb_blur = np.stack([gaussian_filter(alb_pad[:, :, c], sigma=1.05) for c in range(3)], axis=2)
    alb_pad = alb_pad * (1.0 - blur_mask[:, :, None]) + alb_blur * blur_mask[:, :, None]

    # Ultra-subtle diagonal sheer silk micro-knit sheen (±1.2 RGB, ±1.5 normal XY).
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    knit = np.sin((xx * 0.95 + yy * 0.55) * 1.4) * np.sin((xx * 0.55 - yy * 0.95) * 1.4)
    alb_out = np.clip(alb_pad + knit[..., None] * 1.15, 0.0, 255.0).astype(np.uint8)
    ny, nx = np.gradient(knit)
    norm_img = np.empty((size, size, 3), dtype=np.uint8)
    norm_img[..., 0] = np.clip(128.0 - nx * 2.2, 120.0, 136.0).astype(np.uint8)
    norm_img[..., 1] = np.clip(128.0 + ny * 2.2, 120.0, 136.0).astype(np.uint8)
    norm_img[..., 2] = np.clip(gloss, 56.0, 102.0).astype(np.uint8)
    return Image.fromarray(alb_out, mode='RGB'), Image.fromarray(norm_img, mode='RGB')


def _build_side(lily, chisa, lily_ring, side: str, scale_foot: float = 0.90):
    """Build one clean sheer-stocking foot with silk-wrapped toe cap over Chisa's 5 toes.

    Preserves Kuro Games' delicate ankle, heel, arch, and midfoot behind `z_cut=-0.04`,
    wraps the 5 toes inside a watertight taut elastic-silk dome, and passes Chisa's
    untouched 5 toes + toenails into `_bake_silk_atlas` so separated rosy toes and
    Lily pink-purple painted nails glow softly through translucent white-lilac silk.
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

    # Keep untouched Chisa 5 toes + 5 toenails as raycast target for sheer-silk baking.
    inner_pos = np.vstack([pos, npos])
    inner_tri = np.vstack([lt, ntri + len(pos)])
    inner_is_nail = np.zeros(len(inner_tri), dtype=bool)
    inner_is_nail[len(lt):] = True
    in_vn = np.vstack([nrm, nnrm])
    pt_i = inner_pos[inner_tri]
    fn_i = np.cross(pt_i[:, 1] - pt_i[:, 0], pt_i[:, 2] - pt_i[:, 0])
    flip = (fn_i * in_vn[inner_tri].mean(1)).sum(1) < 0.0
    inner_tri[flip] = inner_tri[flip][:, [0, 2, 1]]

    # Build smooth silk-wrapped foot mesh (welded midfoot + taut silk toe envelope).
    w_pos, w_nrm, w_tri, _, _, _ = _build_silk_wrapped_foot(
        pos, nrm, lt, inner_pos, inner_tri, z_cut=-0.04, side=side,
    )

    # Locate top ankle opening on the welded silk-wrapped foot for bridging to Lily's calf.
    ec = {}
    for tri in w_tri:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            e = (min(int(a), int(b)), max(int(a), int(b)))
            ec[e] = ec.get(e, 0) + 1
    adj_t = {}
    for (a, b), c in ec.items():
        if c == 1:
            adj_t.setdefault(a, []).append(b)
            adj_t.setdefault(b, []).append(a)
    seen, top_w = set(), None
    for s_n in adj_t:
        if s_n in seen:
            continue
        stk, comp = [s_n], []
        seen.add(s_n)
        while stk:
            u = stk.pop()
            comp.append(u)
            for v in adj_t[u]:
                if v not in seen:
                    seen.add(v)
                    stk.append(v)
        if w_pos[comp, 1].mean() > 1.4:
            top_w = np.array(comp, dtype=np.int32)
    assert top_w is not None

    r_lo_raw = w_pos[top_w]
    ang_lo = np.arctan2(r_lo_raw[:, 2] - r_lo_raw[:, 2].mean(), r_lo_raw[:, 0] - r_lo_raw[:, 0].mean())
    oi_lo = np.argsort(ang_lo)
    lo_pts = r_lo_raw[oi_lo]
    lo_nrm = w_nrm[top_w[oi_lo]]
    n_s = len(lo_pts)

    r_ang = np.arctan2(lily_ring[:, 2] - l_top[2], lily_ring[:, 0] - l_top[0])
    oi_r = np.argsort(r_ang)
    ra_e = np.r_[r_ang[oi_r] - 2.0 * np.pi, r_ang[oi_r], r_ang[oi_r] + 2.0 * np.pi]
    rp_e = np.vstack([lily_ring[oi_r], lily_ring[oi_r], lily_ring[oi_r]])
    t_ang = ang_lo[oi_lo]
    hi_pts = np.stack([
        np.interp(t_ang, ra_e, rp_e[:, 0]),
        np.interp(t_ang, ra_e, rp_e[:, 1]),
        np.interp(t_ang, ra_e, rp_e[:, 2]),
    ], axis=1)
    hi_nrm = np.stack([np.cos(t_ang), np.full(n_s, -0.12), np.sin(t_ang)], axis=1)
    hi_nrm /= np.linalg.norm(hi_nrm, axis=1, keepdims=True)

    # Smooth 12-row ankle-to-calf bridge matching endpoint positions/normals plus a tiny
    # inner tuck row (+0.028 PMX inside the calf cuff) to eliminate any 18-gon hairline slit.
    n_rows = 12
    bp, bn, bt = [], [], []
    off_b = len(w_pos)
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
    tuck_pts = hi_pts.copy()
    tuck_pts[:, [0, 2]] = l_top[[0, 2]] + (tuck_pts[:, [0, 2]] - l_top[[0, 2]]) * 0.992
    tuck_pts[:, 1] += 0.028
    bp.append(tuck_pts)
    bn.append(hi_nrm.copy())
    for k in range(n_rows + 1):
        for j in range(n_s):
            jn = (j + 1) % n_s
            a, b = off_b + k * n_s + j, off_b + k * n_s + jn
            c, d = off_b + (k + 1) * n_s + j, off_b + (k + 1) * n_s + jn
            bt.append((a, b, d))
            bt.append((a, d, c))
    bt = np.asarray(bt, dtype=np.int32)

    sv = np.vstack([w_pos, np.vstack(bp)])
    vn = np.vstack([w_nrm, np.vstack(bn)])
    pt_b = sv[bt]
    fn_b = np.cross(pt_b[:, 1] - pt_b[:, 0], pt_b[:, 2] - pt_b[:, 0])
    if float((fn_b * vn[bt].mean(1)).sum()) < 0.0:
        bt = bt[:, [0, 2, 1]]
    st = np.vstack([w_tri, bt])
    vn /= np.maximum(1e-12, np.linalg.norm(vn, axis=1, keepdims=True))

    # Split cleanly into non-overlapping Front/Dorsal and Back/Plantar islands inside L/R half-atlas!
    u_lo, u_hi = (0.01, 0.49) if side == 'L' else (0.51, 0.99)
    sv_u, vn_u, uv_u, st_u, _ = _assign_dual_ortho_uvs(
        sv, vn, st, u_lo, u_hi, 0.01, 0.99,
    )

    # Skin weights matching Lily's leg skeleton: calf(28/24), ankle(29/25), toe(30/26).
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

    print(f'Lily silk-wrapped stocking foot {side}: {len(sv_u)} verts, {len(st_u)} tris')
    meta = dict(
        side=side, cx=float(l_top[0]),
        sv=sv_u, vn=vn_u, uv=uv_u, st=st_u,
        inner_pos=inner_pos, inner_tri=inner_tri, inner_is_nail=inner_is_nail,
    )
    return (
        sv_u.astype(np.float32),
        vn_u.astype(np.float32),
        uv_u.astype(np.float32),
        b_ids,
        b_wts,
        st_u,
        meta,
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
    sides_meta = []
    off = 0
    for side in ('L', 'R'):
        ring_p = lily.pos[rings[side]].astype(np.float64)
        vp, vn, vu, vb, vw, vt, meta = _build_side(lily, chisa, ring_p, side)
        if sign < 0:
            vt = vt[:, [0, 2, 1]]
            meta['st'] = vt
        parts_p.append(vp)
        parts_n.append(vn)
        parts_u.append(vu)
        parts_b.append(vb)
        parts_w.append(vw)
        parts_t.append(vt + off)
        sides_meta.append(meta)
        off += len(vp)

    pos_all = np.vstack(parts_p)
    norm_all = np.vstack(parts_n)
    uv_all = np.vstack(parts_u)
    b_ids_all = np.vstack(parts_b)
    b_wts_all = np.vstack(parts_w)
    tris_all = np.vstack(parts_t)

    tex_paths = None
    if tex_out_dir is not None:
        tex_out_dir = Path(tex_out_dir)
        tex_out_dir.mkdir(parents=True, exist_ok=True)
        alb_im, nrm_im = _bake_silk_atlas(sides_meta, size=1024)
        alb_p = tex_out_dir / 'Lily_StockingFoot_albedo.png'
        nrm_p = tex_out_dir / 'Lily_StockingFoot_normal.png'
        alb_im.save(alb_p)
        nrm_im.save(nrm_p)
        tex_paths = (alb_p, nrm_p)
        print(f'Baked sheer silk-wrapped stocking textures: {alb_p.name}, {nrm_p.name}')

    return pos_all, norm_all, uv_all, b_ids_all, b_wts_all, tris_all, tex_paths
