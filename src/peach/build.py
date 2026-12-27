"""Build the complete Peach Ice (蜜桃冰 / 千咲) skin mod and offline verification assets."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from pmx import read_pmx
from pmx_extra import read_extra
from cutout import cutout
from secondary import write_json, chain_axes
import struct
import rig as lily_rig
import outline as lily_outline
from dataclasses import replace
from peach import config, rig, maps, lighting, secondary, skirt, morphbin, face, feet

os.environ['NUMBA_CACHE_DIR'] = str(config.TEMP / 'numba')


def unpack_custom(folder: Path, geo: Path, prefix: str = 'Peach_'):
    """Convert .decoded FLVER dumps into .npz caches and verify byte-for-byte against .mesh."""
    vertex_dt = np.dtype([('v', '<f4', 8), ('b', 'u1', 4), ('w', 'u1', 4)])
    total = 0
    for path in sorted(Path(folder).glob('*.decoded')):
        with path.open('rb') as f:
            count, = struct.unpack('<i', f.read(4))
            parts, tris, labels = [], [], []
            base = 0
            for _ in range(count):
                ln, = f.read(1)
                name = f.read(ln).decode('ascii')
                nv, nf = struct.unpack('<2i', f.read(8))
                data = np.fromfile(f, vertex_dt, nv)
                idx = np.fromfile(f, '<i4', nf * 3).reshape(nf, 3)
                atlas = name.removeprefix(prefix).removesuffix('_D')
                with (Path(geo) / f'{atlas}.mesh').open('rb') as src:
                    sv, sf = np.fromfile(src, '<i4', 2)
                    streams = np.fromfile(src, '<f4', sv * 12).reshape(sv, 12)
                    bones = np.fromfile(src, 'u1', sv * 4).reshape(sv, 4)
                    weights = np.fromfile(src, 'u1', sv * 4).reshape(sv, 4)
                    expected = np.fromfile(src, '<i4', sf * 3).reshape(sf, 3)
                assert (sv, sf) == (nv, nf), (name, sv, nv, sf, nf)
                assert np.array_equal(data['v'][:, :3], streams[:, :3]), name
                assert np.max(np.abs(data['v'][:, 3:6] - streams[:, 3:6])) < 0.009, name
                assert np.max(np.abs(data['v'][:, 6:8] - streams[:, 6:8])) < 0.00025, name
                assert np.array_equal(data['b'], bones) and np.array_equal(data['w'], weights), name
                assert np.array_equal(idx, expected), name
                parts.append(data)
                tris.append(idx + base)
                labels.append(np.full(nf, name, dtype=object))
                base += nv
            assert not f.read(1), path
        joined = np.concatenate(parts)
        faces = np.concatenate(tris)
        total += len(faces)
        np.savez_compressed(
            path.with_suffix('.npz'),
            pos=joined['v'][:, :3], norm=joined['v'][:, 3:6], uv=joined['v'][:, 6:],
            bones=joined['b'], weights=joined['w'], tri=faces,
            mat=np.concatenate(labels).astype('U32'),
        )
    return total


def run(*params):
    if params[0] == 'build' and (config.SMITH / 'Andre.SoulsFormats.dll').is_file():
        params = (*params, '-p:SmithRoot=' + str(config.SMITH))
    subprocess.run([str(config.SDK), *map(str, params)], check=True)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cutout_rgba_path(atlas: str) -> Path:
    src = config.TEX_DIR / config.CUTOUT_ATLASES[atlas]
    im = Image.open(src)
    if im.mode == 'RGBA':
        return src
    # Convert LA (5xing.png) into RGBA in temp/peach/ so cutout.py reads clean alpha.
    arr = np.asarray(im)
    rgba = np.zeros((*arr.shape[:2], 4), dtype=np.uint8)
    rgba[..., :3] = arr[..., 0:1]
    rgba[..., 3] = arr[..., 1]
    tmp = config.WORK / f'{atlas}_rgba.png'
    tmp.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode='RGBA').save(tmp)
    return tmp


def build_geometry(model, extra, slot: int):
    src = json.loads((config.POSE / 'Daniya-7840.json').read_text('utf-8-sig'))['source']
    assert len(src) == 150
    base_ref = json.loads((config.TEMP / 'dynamic/ref/base.json').read_text('utf-8-sig'))
    base, target, floor_shift = rig.fit_body(model, base_ref, src)
    _, _, _, markers = secondary.fitted_markers(model, base, floor_shift=floor_shift)
    phy = secondary.PeachPhysics(src, model, extra, base, markers, target)

    # Seal Peach's missing ankle skin gaps (left ankle cuff & two right ankle slits)
    # and soften the hidden cuff-seam AO row without mutating the source PMX vertex table.
    n_orig = len(model.pos)
    ap_p, ap_n, ap_u, ap_b, ap_w, ap_t = feet.patch_ankles(model)
    soft_uv = feet.soften_ankle_uv(model, model.uv)
    aug_model = replace(
        model,
        pos=np.vstack((model.pos, ap_p)),
        norm=np.vstack((model.norm, ap_n)),
        uv=np.vstack((soft_uv, ap_u)),
        bone_ids=np.vstack((model.bone_ids, ap_b)),
        weights=np.vstack((model.weights, ap_w)),
    )
    points, norm, basew = rig.bind(aug_model, base, floor_shift=floor_shift)
    uv_all = aug_model.uv

    def faces_of(part, atlas, indices):
        chunks = []
        for idx in indices:
            if atlas == 'Down':
                chunks.append(feet.split_material_tris(model, idx)[0])
            elif atlas == 'Shoes':
                chunks.append(feet.split_material_tris(model, idx)[1])
            else:
                m = model.materials[idx]
                chunks.append(model.tri[m.start:m.start + m.count])
        if atlas == 'Down':
            chunks.append(ap_t + n_orig)
        return np.concatenate([c for c in chunks if len(c)])

    orders = {}
    sections = []
    for part in ('bd', 'hd', 'am', 'lg'):
        verts_part = np.unique(np.concatenate([
            faces_of(key, atlas, ms).ravel()
            for key, atlas, ms in config.GROUPS if key == part
        ]))
        orig_verts_part = verts_part[verts_part < n_orig]
        used_pmx = np.unique(model.bone_ids[orig_verts_part][model.weights[orig_verts_part] > 0])
        order, size = phy.order(used_pmx)
        # Append Nightreign corrective limb twist helpers in free byte slots.
        roll = []
        if part in ('bd', 'hd', 'lg'):
            import limb_weights
            if part == 'bd':
                want = limb_weights.HELPERS
            elif part == 'hd':
                want = tuple(n for n in limb_weights.HELPERS if 'Arm' in n)
            else:
                want = tuple(n for n in limb_weights.HELPERS if 'Thigh' in n or 'Calf' in n)
            roll = [name for name in want if name not in order[:size]]
            order = order[:size] + roll + [name for name in order[size:] if name not in roll]
            assert size + len(roll) <= 256 and len(set(order)) == len(phy.N)
        orders[part] = order
        print(f'Part {part}: palette {size}+{len(roll)}={size + len(roll)} / {len(order)}')

        for key, atlas, ms in config.GROUPS:
            if key != part:
                continue
            f = faces_of(key, atlas, ms)
            verts, inv = np.unique(f.ravel(), return_inverse=True)
            is_orig = verts < n_orig
            w = np.zeros((len(verts), size), dtype=np.float32)
            if is_orig.any():
                w[is_orig] = phy.weights(verts[is_orig], basew[:n_orig], order, size)
            if (~is_orig).any():
                w[~is_orig, :56] = basew[verts[~is_orig]]
            if atlas in config.CUTOUT_ATLASES:
                uv_in = uv_all.copy()
                if atlas == 'Star':
                    # Star UV V goes slightly past 1.0 (1.0363); clamp cleanly to [0, 1].
                    uv_in = np.clip(uv_in, 0.0, 1.0)
                tex_path = _cutout_rgba_path(atlas)
                ids, bary, tri = cutout(uv_in, f, tex_path)
                def sample(v):
                    return np.einsum('ijk,ij->ik', v, bary)
                p = sample(points[ids])
                n = rig.unit(sample(norm[ids]))
                uv = sample(uv_in[ids])
                w = sample(w[np.searchsorted(verts, ids)])
                if atlas == 'EyeHi':
                    np.savez_compressed(config.GEO / 'EyeHi.cutout.npz', sources=ids, bary=bary)
            else:
                tri = inv.reshape(-1, 3)
                p, n, uv = points[verts], norm[verts], uv_all[verts]
            tangents = lily_rig.tangent_space(p, n, uv, tri)
            bones, weights = lily_rig.quantize(w)
            if (part, atlas) in (('bd', 'Up'), ('bd', 'Down'), ('hd', 'Cloth'), ('lg', 'Shoes')):
                pad = np.zeros((len(w), 256), dtype=np.float32)
                np.add.at(pad, (np.arange(len(w))[:, None], bones), weights / 255.0)
                painted = rig.apply_limb_roll(part, atlas, p, pad, order, phy.world)
                changed = np.flatnonzero((painted != pad).any(1))
                bones[changed], weights[changed] = lily_rig.quantize(painted[changed])
                print(f'  {part}/{atlas}: limb roll on {len(changed)} verts')
            assert len(p) < 65535 and tri.min() >= 0 and tri.max() < len(p)
            streams = np.c_[p, n, uv, tangents].astype('<f4')
            assert np.isfinite(streams).all() and int(bones.max()) < size + len(roll)
            with (config.GEO / f'{atlas}.mesh').open('wb') as out:
                np.array([len(p), len(tri)], '<i4').tofile(out)
                streams.tofile(out)
                bones.tofile(out)
                weights.tofile(out)
                tri.astype('<i4').tofile(out)
            sections.append(dict(
                Part=part, Atlas=atlas,
                Material=sum(s['Part'] == part for s in sections),
                Vertices=len(p), Faces=len(tri),
            ))

    # Append tinted outlines (generated from PMX winding), then flip base mesh winding to FLVER order.
    orig_widths = dict(lily_outline.WIDTH_MM)
    lily_outline.WIDTH_MM.clear()
    lily_outline.WIDTH_MM.update(config.INK_WIDTH_MM)
    try:
        ink_sections = lily_outline.append(config.GEO, sections)
    finally:
        lily_outline.WIDTH_MM.clear()
        lily_outline.WIDTH_MM.update(orig_widths)

    for s in sections:
        with (config.GEO / f'{s["Atlas"]}.mesh').open('r+b') as fh:
            size_b = 12 * s['Faces']
            fh.seek(-size_b, 2)
            idx = np.frombuffer(fh.read(size_b), '<i4').reshape(-1, 3)
            fh.seek(-size_b, 2)
            fh.write(idx[:, [0, 2, 1]].tobytes())

    sections = ink_sections
    write_json(config.GEO / 'mesh.json', sections)
    write_json(config.GEO / 'skeleton.json', phy.N)
    write_json(config.GEO / 'orders.json', orders)
    profile = phy.profile(orders, slot)
    existing_pf = config.DEST / 'pose-retarget' / f'Peach-{slot}.json'
    if existing_pf.is_file():
        old_p = json.loads(existing_pf.read_text('utf8'))
        if old_p.get('target') == profile['target'] and old_p.get('source') == profile['source']:
            profile['secondaryMotion'] = old_p['secondaryMotion']
            cloth_info = json.loads((config.DEST / 'build.json').read_text('utf8'))['cloth']
            print(f'Preserved existing secondaryMotion verbatim from {existing_pf.name}')
        else:
            cloth_info = skirt.attach(profile, phy.dress_grid)
            for chain in profile['secondaryMotion']['chains']:
                if chain['limitType'] == 1:
                    for node in chain['nodes']:
                        node['limitAxisX'], node['limitAxisY'] = chain_axes(node['vector'])
    else:
        cloth_info = skirt.attach(profile, phy.dress_grid)
        for chain in profile['secondaryMotion']['chains']:
            if chain['limitType'] == 1:
                for node in chain['nodes']:
                    node['limitAxisX'], node['limitAxisY'] = chain_axes(node['vector'])
    write_json(config.WORK / 'profile.json', profile)
    return profile, orders, sections, cloth_info


def render_preview(decoded_dir: Path, output: Path, height=1400, ss=2):
    """Render orthographic portrait + front + back contact sheet using Peach's albedo maps."""
    import preview
    light_info = json.loads((decoded_dir / 'peach-lighting.json').read_text('utf8'))
    diffuse = light_info['linearDiffuse']
    parts, textures = [], {}
    for path in sorted(decoded_dir.glob(f'*_{config.SOURCE_ID}.npz')):
        with np.load(path, allow_pickle=False) as data:
            tri = data['tri'].astype(np.int32)
            if not tri.size:
                continue
            mat = data['mat'].astype(str)
            pos, norm, uv = (data[k].astype(np.float32) for k in ('pos', 'norm', 'uv'))
            groups = {}
            for key in np.unique(mat):
                if key not in textures:
                    with Image.open(decoded_dir / (key + '.dds')) as im:
                        textures[key] = np.asarray(im.convert('RGB'))
                    atlas = key.removeprefix('Peach_').removesuffix('_D')
                    if atlas in diffuse:
                        lut = lighting.srgb(lighting.linear(np.arange(256)) / diffuse[atlas])
                        textures[key] = lut[textures[key]]
                groups[key] = tri[mat == key]
            parts.append((pos, norm, uv, groups))

    # Render using preview.render with Peach_Ink culling detection patched cleanly.
    import math
    def render_view(size, angle, portrait=False):
        w, h = (n * ss for n in size)
        s, c = math.sin(math.radians(angle)), math.cos(math.radians(angle))
        rot = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], dtype=np.float32)
        positions = np.concatenate([p[0] for p in parts]) @ rot
        lo, hi = positions.min(0), positions.max(0)
        center = (lo + hi) * 0.5
        scale = min(h * 0.90 / (hi[1] - lo[1]), w * 0.96 / (hi[0] - lo[0]))
        if portrait:
            scale = h * 3.8 / (hi[1] - lo[1])
            center[1] = hi[1] - h * 0.48 / scale
            center[0] = np.median(positions[positions[:, 1] > hi[1] - h * 0.55 / scale, 0])
        depth = np.full((h, w), np.inf, np.float32)
        color = preview.backdrop(w, h, portrait)
        for pos, norm, uv, groups in parts:
            proj = (pos @ rot - center) * scale
            proj[:, 0] += w * 0.5
            proj[:, 1] = h * 0.5 - proj[:, 1]
            normals = norm @ rot
            key_l = normals @ np.array([-0.45, 0.63, -0.63], np.float32)
            edge = (1.0 - np.minimum(1.0, np.abs(normals[:, 2]))) ** 3
            light = (0.93 + np.clip(key_l, -0.5, 1.0) * 0.13)[:, None] + edge[:, None] * np.array([0.07, 0.08, 0.11], np.float32)
            for name, tris in groups.items():
                preview.raster(proj, light, uv, tris, textures[name], color, depth, name.startswith('Peach_Ink'))
        preview.contact_shade(color, depth, h * (0.024 if portrait else 0.007))
        return Image.fromarray(np.clip(color, 0, 255).astype(np.uint8)).resize(size, Image.Resampling.LANCZOS)

    pos_all = np.concatenate([p[0] for p in parts])
    span = np.ptp(pos_all, axis=0)
    full = round(height * max(0.62, 0.96 * span[0] / span[1]))
    head = round(height * 0.75)
    width = head + full * 2
    canvas = Image.new('RGB', (width, height + round(height * 0.098)), '#191a2a')
    for x, w, angle in ((0, head, 12), (head, full, 0), (head + full, full, 180)):
        canvas.paste(render_view((w, height), angle, portrait=(x == 0)), (x, 0))
    draw = ImageDraw.Draw(canvas)
    y = (height + canvas.height) // 2
    left = round(height * 0.04)
    draw.text((left, y), 'Peach Ice', '#ffd8e4', ImageFont.truetype('georgiai.ttf', round(height * 0.046)), anchor='lm')
    draw.text((left + height * 0.24, y), '蜜桃冰 · 千咲', '#fff5f7', ImageFont.truetype('msyh.ttc', round(height * 0.029)), anchor='lm')
    draw.text((width - left, y), f'NIGHTREIGN  /  模型 {config.CREDIT}  /  绑定预览', '#d6d4ea',
              ImageFont.truetype('msyh.ttc', round(height * 0.021)), anchor='rm')
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    print(f'Rendered preview: {output} ({canvas.width}x{canvas.height})')


def render_faces(decoded_dir: Path, geo_dir: Path, model, extra, output: Path, tile=320):
    """Render all 15 baked NRMORPH2 expressions from Peach's face/eye/bangs meshes."""
    import math, preview
    light_info = json.loads((decoded_dir / 'peach-lighting.json').read_text('utf8'))
    diffuse = light_info['linearDiffuse']
    data = np.load(decoded_dir / f'bd_m_{config.SOURCE_ID}.npz', allow_pickle=False)
    pos0, norm0, uv, tri, mat = data['pos'], data['norm'], data['uv'], data['tri'], data['mat'].astype(str)
    # Collect meshes matching Face, Eye, EyeHi, Bangs, Hair, Hat (from decoded FLVER vertex offsets).
    bd_groups = [g for g in config.GROUPS if g[0] == 'bd']
    tables, base_v, mappings, _ = morphbin._geometry(model, decoded_dir, geo_dir)
    # Compute vertex start offset inside concatenated bd npz.
    textures = {}
    for key in np.unique(mat):
        if key not in textures:
            with Image.open(decoded_dir / (key + '.dds')) as im:
                textures[key] = np.asarray(im.convert('RGB'))
            atlas = key.removeprefix('Peach_').removesuffix('_D')
            if atlas in diffuse:
                lut = lighting.srgb(lighting.linear(np.arange(256)) / diffuse[atlas])
                textures[key] = lut[textures[key]]
    keep = np.isin(mat, ['Peach_Face_D', 'Peach_Eye_D', 'Peach_EyeHi_D', 'Peach_Bangs_D', 'Peach_Hair_D', 'Peach_InkFace_D'])
    raw_clips = face.clips(extra)
    labels = list(raw_clips.keys())
    head_mask = pos0[:, 1] > 1.44
    cx = float(np.median(pos0[head_mask, 0]))
    cy = float(np.median(pos0[head_mask & (pos0[:, 1] > 1.50), 1])) + 0.055
    scale = tile * 3.1
    cols, rows = 5, 3
    sheet = Image.new('RGB', (cols * tile, rows * (tile + 34)), '#1d1c28')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('msyh.ttc', 18)

    # Locate exact Face/Eye/EyeHi vertex slices inside bd npz.
    slices = []
    cur = 0
    with (decoded_dir / f'bd_m_{config.SOURCE_ID}.decoded').open('rb') as fh:
        import struct
        cnt = struct.unpack('<I', fh.read(4))[0]
        for i in range(cnt):
            nm = fh.read(fh.read(1)[0]).decode('ascii')
            nv, nf = struct.unpack('<II', fh.read(8))
            fh.seek(nv * 40 + nf * 12, 1)
            if nm in ('Peach_Face_D', 'Peach_Eye_D', 'Peach_EyeHi_D'):
                slices.append((cur, cur + nv))
            cur += nv

    for idx, label in enumerate(labels):
        p = pos0.copy()
        disp = morphbin._sample_delta(raw_clips[label], mappings)
        off = 0
        for a, b in slices:
            p[a:b] += disp[off:off + (b - a)]
            off += b - a
        ang = math.radians(6)
        s, c = math.sin(ang), math.cos(ang)
        rot = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], dtype=np.float32)
        proj = (p @ rot - np.array([cx, cy, 0.0], np.float32)) * scale
        proj[:, 0] += tile * 0.5
        proj[:, 1] = tile * 0.5 - proj[:, 1]
        normals = norm0 @ rot
        light = (0.94 + np.clip(normals @ np.array([-0.3, 0.5, -0.7], np.float32), -0.4, 1.0) * 0.12)[:, None]
        light = np.repeat(light, 3, axis=1)
        color = preview.backdrop(tile, tile, True)
        depth = np.full((tile, tile), np.inf, np.float32)
        for key in np.unique(mat[keep]):
            sel = keep & (mat == key)
            preview.raster(proj, light, uv, tri[sel], textures[key], color, depth, key.startswith('Peach_Ink'))
        img = Image.fromarray(np.clip(color, 0, 255).astype(np.uint8))
        r, col = divmod(idx, cols)
        sheet.paste(img, (col * tile, r * (tile + 34)))
        draw.text((col * tile + tile // 2, r * (tile + 34) + tile + 17), label, '#fff0f5', font, anchor='mm')
    sheet.save(output)
    print(f'Rendered faces: {output} ({sheet.width}x{sheet.height})')


def runtime_assets(profile, model, extra, slot: int):
    out = config.DEST / 'pose-retarget'
    (out / 'expressions').mkdir(parents=True, exist_ok=True)
    profile['skinIds'] = [1720001 + slot - 7900 + i * 100 for i in range(10)]
    profile['name'] = f'Peach-{slot}'
    pf = out / f'{profile["name"]}.json'
    write_json(pf, profile)
    morph_stats = morphbin.write_morph(out / 'expressions/peach-morph.bin', model, extra, config.CHECK, config.GEO, profile['skinIds'])
    rows = []
    for line in (config.POSE / 'expressions/faces.tsv').read_text('utf-8-sig').splitlines():
        fields = line.split('\t')
        if 'daniya-white' in fields[0].split(','):
            rows.append(config.FACE_TAG + '\t' + '\t'.join(fields[1:]))
    assert len(rows) == 27 and len(set(x.split('\t')[1] for x in rows)) == 27
    (out / 'expressions/peach-faces.tsv').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    (out / 'peach-profile.toml').write_text(f'[[profiles]]\nfile = "{pf.name}"\nsha256 = "{digest(pf)}"\n', encoding='utf8')
    return morph_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--slot', type=int, default=config.SLOT, choices=range(7900, 7910))
    parser.add_argument('--reuse-maps', action='store_true')
    parser.add_argument('--runtime-only', action='store_true')
    parser.add_argument('--skip-preview', action='store_true')
    args = parser.parse_args()

    config.GEO.mkdir(parents=True, exist_ok=True)
    config.DEST.mkdir(parents=True, exist_ok=True)
    model = read_pmx(config.MODEL)
    extra = read_extra(config.MODEL)
    spec_path = config.WORK / 'spec.json'
    spec_path.write_text(json.dumps(lighting.spec_json(config.SOURCE_ID), indent=2), encoding='utf8')

    if not args.runtime_only:
        for proj in ('Parts', 'Havok'):
            run('build', ROOT / 'src' / proj, '--artifacts-path', config.ART, '-v:q')
        run(config.PARTS, 'rig', config.BASE, config.TEMP / 'dynamic/ref')
        profile, orders, sections, cloth_info = build_geometry(model, extra, args.slot)
        run(config.HAVOK, config.GEO / 'skeleton.json', config.GEO / 'hkx', 'PeachRegistration', 'PeachHead')

        maps_dir = config.WORK / 'maps'
        if not args.reuse_maps or not (maps_dir / 'Peach_Face_D.dds').exists():
            maps.build_maps(model, maps_dir)
        out = config.WORK / 'export'
        mat_dir = config.SKIN_DIR / 'material'
        lighting.write_materials(mat_dir)
        run(config.PARTS, 'custom-pack', spec_path, config.BASE, config.GEO, maps_dir, out, mat_dir)
        run(config.PARTS, 'custom-verify', spec_path, out, config.CHECK, config.SOURCE_ID)
        lighting.verify_materials(config.CHECK, config.SOURCE_ID, lighting.settings())
        total = unpack_custom(config.CHECK, config.GEO, config.PREFIX + '_')
        assert total == sum(s['Faces'] for s in sections), (total, sum(s['Faces'] for s in sections))
        for part, order in orders.items():
            assert json.loads((config.CHECK / f'{part}_m_{config.SOURCE_ID}.order.json').read_text()) == order
        config.EXPORT.mkdir(parents=True, exist_ok=True)
        for f in out.glob(f'*_{config.SOURCE_ID}.partsbnd.dcx'):
            shutil.copy2(f, config.EXPORT / f.name)
        (config.SKIN_DIR / 'skin.json').write_text(json.dumps(config.SKIN_META, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    else:
        profile = json.loads((config.WORK / 'profile.json').read_text('utf8'))
        sections = json.loads((config.GEO / 'mesh.json').read_text('utf8'))
        base_ref = json.loads((config.TEMP / 'dynamic/ref/base.json').read_text('utf-8-sig'))
        base, target, floor_shift = rig.fit_body(model, base_ref, profile['source'])
        markers = secondary.fitted_markers(model, base, floor_shift=floor_shift)[-1]
        phy = secondary.PeachPhysics(profile['source'], model, extra, base, markers, target)
        assert phy.N == profile['target'], 'Skeleton changed; run full build'
        profile['secondaryMotion']['chains'] = phy.chains
        profile['secondaryMotion']['colliders'] = phy.colliders
        profile['secondaryMotion']['slackLinks'] = phy.slack_links
        cloth_info = skirt.attach(profile, phy.dress_grid)
        for chain in profile['secondaryMotion']['chains']:
            if chain['limitType'] == 1:
                for node in chain['nodes']:
                    node['limitAxisX'], node['limitAxisY'] = chain_axes(node['vector'])
        write_json(config.WORK / 'profile.json', profile)

    morph_stats = runtime_assets(profile, model, extra, args.slot)
    report = dict(
        skin=profile['name'], model=args.slot, heroSkinIds=profile['skinIds'],
        source=config.SOURCE_ID, credit=config.CREDIT,
        meshes=sections, triangles=sum(s['Faces'] for s in sections),
        nodes=len(profile['target']),
        chains=len(profile['secondaryMotion']['chains']),
        chainNodes=sum(len(c['nodes']) for c in profile['secondaryMotion']['chains']),
        colliders=len(profile['secondaryMotion']['colliders']),
        cloth=cloth_info, expressions=morph_stats,
        sha256={f.name: digest(f) for f in sorted(config.EXPORT.glob(f'*_{config.SOURCE_ID}.partsbnd.dcx'))},
        materials={f.name: digest(f) for f in sorted((config.SKIN_DIR / 'material').glob('*.matbin'))},
        skinJson=digest(config.SKIN_DIR / 'skin.json'),
        lighting=lighting.settings(),
    )
    (config.DEST / 'build.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print('BUILD SUMMARY:', json.dumps({k: report[k] for k in ('skin', 'model', 'triangles', 'nodes', 'chains', 'chainNodes', 'colliders', 'cloth', 'expressions')}, ensure_ascii=False))
    if not args.skip_preview:
        render_preview(config.CHECK, config.DEST / 'Peach-preview.png', height=1400, ss=2)
        render_faces(config.CHECK, config.GEO, model, extra, config.DEST / 'Peach-faces.png', tile=300)


if __name__ == '__main__':
    main()
