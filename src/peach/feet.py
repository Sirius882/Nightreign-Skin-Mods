"""Peach Ice (千咲) shoe/barefoot split and watertight ankle bridge helpers."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

SHOE_Y_MAX = 3.0
BODY_Y_MIN = 5.0


def split_material_tris(model, mat_index: int):
    """Split a PMX material's triangles into (body_tris, shoe_tris) by component height."""
    mat = model.materials[mat_index]
    tris = model.tri[mat.start:mat.start + mat.count]
    if mat_index == 34:  # Down_Shoe
        return np.empty((0, 3), dtype=tris.dtype), tris
    if mat_index not in (29, 31):  # Down_Belt, Down_Flower
        return tris, np.empty((0, 3), dtype=tris.dtype)

    vs, inv = np.unique(tris.ravel(), return_inverse=True)
    _, wk = np.unique(np.round(model.pos[vs], 3), axis=0, return_inverse=True)
    wt = wk[inv.reshape(-1, 3)]
    n = int(wk.max()) + 1
    rows = np.concatenate([wt[:, 0], wt[:, 1], wt[:, 2], wt[:, 1], wt[:, 2], wt[:, 0]])
    cols = np.concatenate([wt[:, 1], wt[:, 2], wt[:, 0], wt[:, 0], wt[:, 1], wt[:, 2]])
    _, labels = connected_components(csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n, n)), directed=False)
    t_lab = labels[wt[:, 0]]
    shoe_mask = np.zeros(len(tris), dtype=bool)
    for c in range(int(t_lab.max()) + 1):
        m = t_lab == c
        if not m.any():
            continue
        fv = np.unique(tris[m])
        ymin, ymax = float(model.pos[fv, 1].min()), float(model.pos[fv, 1].max())
        if ymax < SHOE_Y_MAX:
            shoe_mask |= m
        elif ymin < BODY_Y_MIN:
            raise ValueError(f'Ambiguous component in Peach mat {mat_index}: y=[{ymin:.3f}, {ymax:.3f}]')
    return tris[~shoe_mask], tris[shoe_mask]


def _order_loop(positions, loop_verts):
    """Order an ankle boundary loop counter-clockwise around +Y (seen from above)."""
    p = positions[loop_verts]
    cx, cz = float(p[:, 0].mean()), float(p[:, 2].mean())
    ang = np.arctan2(p[:, 2] - cz, p[:, 0] - cx)
    order = np.argsort(ang)
    return [int(loop_verts[i]) for i in order]


def _find_ankle_loops(model, tris):
    """Find ordered ankle boundary loops in Down_Skin (y in [1.55, 2.40])."""
    vs, inv = np.unique(tris.ravel(), return_inverse=True)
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
    loops = []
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
        if 1.55 <= ym <= 2.40:
            loops.append((xm, ym, _order_loop(model.pos, oids)))
    return loops


def _resample_ring(pos, norm, uv, bone_ids, weights, ring_ids, samples=32):
    """Resample a closed vertex loop uniformly by angle around its centroid."""
    p = pos[ring_ids].astype(np.float64)
    n = norm[ring_ids].astype(np.float64)
    u = uv[ring_ids].astype(np.float64)
    center = p.mean(axis=0)
    ang = np.arctan2(p[:, 2] - center[2], p[:, 0] - center[0])
    # Sort and unwrap angle around [-pi, pi].
    ord_i = np.argsort(ang)
    ang = ang[ord_i]
    p, n, u = p[ord_i], n[ord_i], u[ord_i]
    rids = np.array([ring_ids[i] for i in ord_i], dtype=np.int32)
    ang_ext = np.r_[ang, ang[0] + 2.0 * np.pi]
    p_ext = np.vstack([p, p[:1]])
    n_ext = np.vstack([n, n[:1]])
    u_ext = np.vstack([u, u[:1]])

    # Interpolate position/normal/UV linearly along the closed loop.
    target = np.linspace(-np.pi, np.pi, samples, endpoint=False)
    # Shift into [ang[0], ang[0] + 2pi)
    t_wrapped = np.where(target < ang_ext[0], target + 2.0 * np.pi, target)
    seg = np.clip(np.searchsorted(ang_ext, t_wrapped, side='right') - 1, 0, len(ang) - 1)
    frac = (t_wrapped - ang_ext[seg]) / np.maximum(1e-9, ang_ext[seg + 1] - ang_ext[seg])
    rp = p_ext[seg] * (1.0 - frac[:, None]) + p_ext[seg + 1] * frac[:, None]
    rn = n_ext[seg] * (1.0 - frac[:, None]) + n_ext[seg + 1] * frac[:, None]
    rn /= np.maximum(1e-9, np.linalg.norm(rn, axis=1, keepdims=True))
    ru = u_ext[seg] * (1.0 - frac[:, None]) + u_ext[seg + 1] * frac[:, None]
    # Use nearest vertex skin weights (or blend along edge) — store full sparse dict.
    rw = []
    for s_i, f_i in zip(seg, frac):
        i0, i1 = int(rids[s_i]), int(rids[(s_i + 1) % len(rids)])
        acc = {}
        for j, w in zip(bone_ids[i0], weights[i0]):
            if w > 0:
                acc[int(j)] = acc.get(int(j), 0.0) + float(w) * (1.0 - float(f_i))
        for j, w in zip(bone_ids[i1], weights[i1]):
            if w > 0:
                acc[int(j)] = acc.get(int(j), 0.0) + float(w) * float(f_i)
        rw.append(acc)
    return rp, rn, ru, rw


def _pack_weights(acc: dict[int, float]):
    items = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
    total = sum(v for _, v in items)
    bi = np.zeros(4, dtype=np.int32)
    bw = np.zeros(4, dtype=np.float32)
    for k, (b, v) in enumerate(items):
        bi[k] = b
        bw[k] = v / max(1e-9, total)
    return bi, bw


def _bridge_pair(pos, norm, uv, bone_ids, weights, lo_ring, hi_ring, base_idx, *,
                 samples=32, rows=6, uv_band=(0.355, 0.495, 0.835, 0.865), hi_uv_band=None):
    """Loft a smooth outward-wound ankle cylinder bridging lo_ring -> hi_ring."""
    lp, ln, _, lw = _resample_ring(pos, norm, uv, bone_ids, weights, lo_ring, samples)
    hp, hn, _, hw = _resample_ring(pos, norm, uv, bone_ids, weights, hi_ring, samples)
    new_p, new_n, new_u, new_b, new_w = [], [], [], [], []
    u0, u1, v0, v1 = uv_band
    for r in range(rows + 1):
        t = r / rows
        waist = -0.012 * np.sin(np.pi * t) if rows >= 4 else 0.0
        rp = lp * (1.0 - t) + hp * t
        c_xz = rp[:, [0, 2]].mean(axis=0)
        rad = rp[:, [0, 2]] - c_xz
        rlen = np.maximum(1e-6, np.linalg.norm(rad, axis=1, keepdims=True))
        rp[:, [0, 2]] += rad / rlen * waist
        rn = rad / rlen
        rn3 = np.zeros_like(rp)
        rn3[:, 0] = rn[:, 0]
        rn3[:, 2] = rn[:, 1]
        ring_n = ln * (1.0 - t) + hn * t
        rn3 = 0.55 * rn3 + 0.45 * ring_n
        rn3 /= np.maximum(1e-9, np.linalg.norm(rn3, axis=1, keepdims=True))
        ru = np.empty((samples, 2), dtype=np.float32)
        if hi_uv_band is not None:
            hu0, hu1, hv0, hv1 = hi_uv_band
            lu_v = u0 + (u1 - u0) * (0.5 + 0.45 * np.sin(np.linspace(-np.pi, np.pi, samples, endpoint=False)))
            hu_v = hu0 + (hu1 - hu0) * (0.5 + 0.45 * np.sin(np.linspace(-np.pi, np.pi, samples, endpoint=False)))
            ru[:, 0] = lu_v * (1.0 - t) + hu_v * t
            ru[:, 1] = v0 + (hv1 - v0) * t
        else:
            ru[:, 0] = u0 + (u1 - u0) * (0.5 + 0.45 * np.sin(np.linspace(-np.pi, np.pi, samples, endpoint=False)))
            ru[:, 1] = v0 + (v1 - v0) * t
        new_p.append(rp)
        new_n.append(rn3)
        new_u.append(ru)
        for j in range(samples):
            acc = {}
            for b, w in lw[j].items():
                acc[b] = acc.get(b, 0.0) + w * (1.0 - t)
            for b, w in hw[j].items():
                acc[b] = acc.get(b, 0.0) + w * t
            bi, bw = _pack_weights(acc)
            new_b.append(bi)
            new_w.append(bw)

    verts_p = np.vstack(new_p).astype(np.float32)
    verts_n = np.vstack(new_n).astype(np.float32)
    verts_u = np.vstack(new_u).astype(np.float32)
    verts_b = np.vstack(new_b).astype(np.int32)
    verts_w = np.vstack(new_w).astype(np.float32)

    # Emit outward-facing triangles using PMX winding (cross(b-a, c-a) points inward in PMX!).
    # Verify winding directly against vertex normals!
    tris = []
    for r in range(rows):
        for j in range(samples):
            jn = (j + 1) % samples
            a = r * samples + j
            b = r * samples + jn
            c = (r + 1) * samples + j
            d = (r + 1) * samples + jn
            for tri in ((a, d, b), (a, c, d)):
                p0, p1, p2 = verts_p[tri[0]], verts_p[tri[1]], verts_p[tri[2]]
                fn = np.cross(p1 - p0, p2 - p0)
                avg_n = verts_n[tri[0]] + verts_n[tri[1]] + verts_n[tri[2]]
                # Match existing PMX Down_Skin winding: cross(p1-p0, p2-p0) aligns with outward normal.
                if float(fn @ avg_n) < 0:
                    tri = (tri[0], tri[2], tri[1])
                tris.append((base_idx + tri[0], base_idx + tri[1], base_idx + tri[2]))
    return verts_p, verts_n, verts_u, verts_b, verts_w, np.asarray(tris, dtype=np.int32)


def patch_ankles(model):
    """Return extra (pos, norm, uv, bone_ids, weights, tris) sealing Peach's ankle gaps.

    Original Down_Skin leaves a 4.2 cm hole on the left ankle under the white sandal
    cuff and two 7 mm slits on the right ankle around the ribbon wrap. Also records
    the upper-cuff boundary verts (y≈2.25) whose UV sits inside a dark AO shadow row
    (v≈0.990) so callers can shift them slightly up to the clean calf tone (v≈0.974).
    """
    m35 = model.materials[35]
    t35 = model.tri[m35.start:m35.start + m35.count]
    loops = _find_ankle_loops(model, t35)
    left = sorted([(ym, lp) for xm, ym, lp in loops if xm > 0], key=lambda x: x[0])
    right = sorted([(ym, lp) for xm, ym, lp in loops if xm < 0], key=lambda x: x[0])
    assert len(left) == 2, f'Expected 2 left ankle loops, got {len(left)}'
    assert len(right) == 4, f'Expected 4 right ankle loops, got {len(right)}'

    parts_p, parts_n, parts_u, parts_b, parts_w, parts_t = [], [], [], [], [], []
    base = 0
    for lo_ring, hi_ring, rows, uv_band in (
        (left[0][1], left[1][1], 6, (0.04, 0.24, 0.955, 0.974)),
        (right[0][1], right[1][1], 2, (0.355, 0.495, 0.830, 0.838)),
        (right[2][1], right[3][1], 2, (0.04, 0.24, 0.955, 0.974)),
    ):
        vp, vn, vu, vb, vw, vt = _bridge_pair(
            model.pos, model.norm, model.uv, model.bone_ids, model.weights,
            lo_ring, hi_ring, base, samples=32, rows=rows,
            uv_band=uv_band,
        )
        # Keep right-ankle mid slit and left bridge seamlessly toned to clean calf skin!
        parts_p.append(vp)
        parts_n.append(vn)
        parts_u.append(vu)
        parts_b.append(vb)
        parts_w.append(vw)
        parts_t.append(vt)
        base += len(vp)

    return (
        np.vstack(parts_p),
        np.vstack(parts_n),
        np.vstack(parts_u),
        np.vstack(parts_b),
        np.vstack(parts_w),
        np.vstack(parts_t),
    )


def soften_ankle_uv(model, uv_array):
    """Shift Peach's hidden cuff-seam AO row (y≈2.25, v≈0.990) up to clean calf skin."""
    out = uv_array.copy()
    m35 = model.materials[35]
    vs = np.unique(model.tri[m35.start:m35.start + m35.count])
    seam = vs[(model.pos[vs, 1] >= 2.24) & (model.pos[vs, 1] <= 2.27) & (out[vs, 1] > 0.980)]
    out[seam, 1] = 0.974
    return out


def winding_sign(model, mat_index=35):
    """Check whether PMX Down_Skin uses +normal or -normal triangle cross product."""
    m = model.materials[mat_index]
    t = model.tri[m.start:m.start + m.count]
    p = model.pos[t]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    vn = model.norm[t].mean(1)
    dots = (fn * vn).sum(1)
    return float(np.median(np.sign(dots[np.abs(dots) > 1e-8])))
