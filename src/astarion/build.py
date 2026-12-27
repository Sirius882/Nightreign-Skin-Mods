"""Build the complete Astarion (阿斯代伦 / BG3) Nightreign skin mod & offline verification renders."""
import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

os.environ['NUMBA_CACHE_DIR'] = str(ROOT / 'temp/numba')
from numba import njit

import limb_weights
import preview as base_preview
import rig as lily_rig
from secondary import world_matrices, write_json, quat
from astarion import config, glb, rig, maps, lighting, face, morphbin


def run(*params):
    if params[0] == 'build' and (config.SMITH / 'Andre.SoulsFormats.dll').is_file():
        params = (*params, '-p:SmithRoot=' + str(config.SMITH))
    subprocess.run([str(config.SDK), *map(str, params)], check=True)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unpack_custom(folder: Path, geo: Path, prefix: str = 'Astarion_'):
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


def _add_leaf(nodes: list[dict], world: dict[str, np.ndarray], index: dict[str, int], name: str, parent: str):
    a = world[parent]
    pos = a[:3, 3]
    local = a[:3, :3].T @ (pos - a[:3, 3])
    index[name] = len(nodes)
    nodes.append(dict(
        name=name, parent=index[parent],
        translation=local.tolist(),
        rotation=quat(a[:3, :3].T),
        scale=[1.0, 1.0, 1.0],
    ))
    mat = np.eye(4)
    mat[:3, 3] = pos
    world[name] = mat


def _load_group_meshes(items):
    gms = []
    for fn, mname in items:
        gm = glb.load_mesh(config.GLB_DIR / fn, mname)
        if mname == 'HUM_M_NKD_Body_A_Mesh':
            gm = rig.trim_body_under_armor(gm)
        gms.append(gm)
    return gms


def build_geometry(slot: int):
    src = json.loads((config.POSE / 'Daniya-7840.json').read_text('utf-8-sig'))['source']
    assert len(src) == 150
    base_ref = json.loads((config.ROOT / 'temp/dynamic/ref/base.json').read_text('utf-8-sig'))
    boots = glb.load_mesh(config.GLB_DIR / 'HUM_M_ARM_Footwear_Cloth_A.glb', 'HUM_M_ARM_Footwear_Cloth_A_Mesh')
    floor_shift = rig.compute_floor_shift(boots.pos[:, 1])
    base, target, arm_xform = rig.fit_body(base_ref, src, floor_shift)
    base_names = [row['Name'] for row in base]

    # Build shared skeleton: 150 aligned bones (including 16 corrective limb twist helpers) + 2 leaf nodes.
    nodes = [dict(b, scale=[1.0, 1.0, 1.0]) for b in target]
    index = {n['name']: i for i, n in enumerate(nodes)}
    world = world_matrices(nodes)
    _add_leaf(nodes, world, index, config.CARRIER, 'Master')
    _add_leaf(nodes, world, index, 'AstarionRegistration', 'Spine2')

    # Single shared palette order: 56 base humanoid bones first, then limb twist helpers, then the rest.
    twist = list(limb_weights.HELPERS)
    shared_order = base_names + [n for n in twist if n not in base_names]
    shared_order += [b['name'] for b in nodes if b['name'] not in shared_order]
    assert len(shared_order) == len(set(shared_order)) == len(nodes)
    assert len(base_names) + len(twist) <= 255
    orders = {part: list(shared_order) for part in ('bd', 'hd', 'am', 'lg')}

    sections = []
    for part, atlas, items in config.GROUPS:
        gms = _load_group_meshes(items)
        p_l, n_l, uv_l, w_l, t_l = [], [], [], [], []
        vbase = 0
        for gm in gms:
            p, n, w56 = rig.bind_mesh(gm, base_names, arm_xform, floor_shift)
            p_l.append(p)
            n_l.append(n)
            uv_l.append(gm.uv.astype(np.float32))
            w_l.append(w56)
            t_l.append(gm.tri + vbase)
            vbase += len(p)
        p = np.concatenate(p_l, axis=0)
        n = rig.unit(np.concatenate(n_l, axis=0))
        uv = np.concatenate(uv_l, axis=0)
        w56 = np.concatenate(w_l, axis=0)
        tri = np.concatenate(t_l, axis=0).astype(np.int32)

        # Flip glTF CCW winding to Nightreign CW winding (consistent with FLVER convention).
        tri = tri[:, [0, 2, 1]]
        tangents = lily_rig.tangent_space(p, n, uv, tri)
        bones, weights = lily_rig.quantize(w56)

        if (part, atlas) in (('bd', 'Body'), ('hd', 'Shirt'), ('am', 'Lace'), ('lg', 'Pants'), ('lg', 'Boots')):
            pad = np.zeros((len(w56), len(shared_order)), dtype=np.float32)
            np.add.at(pad, (np.arange(len(w56))[:, None], bones), weights / 255.0)
            painted = rig.apply_limb_roll(part, atlas, p, pad, shared_order, world)
            changed = np.flatnonzero((painted != pad).any(1))
            bones[changed], weights[changed] = lily_rig.quantize(painted[changed])
            print(f'  {part}/{atlas}: limb roll on {len(changed)} verts')

        assert len(p) < 65535 and tri.min() >= 0 and tri.max() < len(p), (atlas, len(p))
        streams = np.c_[p, n, uv, tangents].astype('<f4')
        assert np.isfinite(streams).all(), f'Non-finite streams on {atlas}'
        assert int(bones.max()) < len(base_names) + len(twist), f'Bone index overflow on {atlas}'
        with (config.GEO / f'{atlas}.mesh').open('wb') as out:
            np.array([len(p), len(tri)], '<i4').tofile(out)
            streams.tofile(out)
            bones.tofile(out)
            weights.tofile(out)
            tri.astype('<i4').tofile(out)
        print(f'  {part}/{atlas}: {len(p):,} verts, {len(tri):,} tris')
        sections.append(dict(
            Part=part, Atlas=atlas,
            Material=sum(s['Part'] == part for s in sections),
            Vertices=len(p), Faces=len(tri),
        ))

    write_json(config.GEO / 'mesh.json', sections)
    write_json(config.GEO / 'skeleton.json', nodes)
    write_json(config.GEO / 'orders.json', orders)

    unique = [orders['bd']]
    idx_map = {n['name']: i for i, n in enumerate(nodes)}
    order_map = {idx_map[name]: j for j, name in enumerate(unique[0])}
    parents = [[order_map.get(nodes[idx_map[name]]['parent'], -1) for name in unique[0]]]
    assert all(-1 <= j < i for i, j in enumerate(parents[0]))

    profile = dict(
        schema='EldenNR.PoseRetarget.Profile.v1',
        name=f'{config.PREFIX}-{slot}',
        source=src,
        target=nodes,
        skinIds=[1720001 + slot - 7900 + 100 * i for i in range(10)],
        partBoneOrders=unique,
        partBoneParents=parents,
        skinBlendDrivers=[],
        secondaryMotion=dict(
            engine='native-physbone-v1',
            schema='EldenNR.NativePhysBone.v1',
            sourceScale=1.0,
            originJumpContinuity=10.0,
            chains=[],
            colliders=[],
            constraints=[],
            cloth=[],
            slackLinks=[],
        ),
        nativeAxesOutput=True,
        facial=dict(
            enabled=True,
            profileAsset='expressions/astarion-morph.bin',
            eventAsset='expressions/events.tsv',
            hotkey='Ctrl+Shift+F4',
        ),
        bodyShape=dict(shoulder=0.0, arm=0.0),
        secondaryInputPartOrder=0,
    )
    write_json(config.WORK / 'profile.json', profile)
    return profile, orders, sections, floor_shift


@njit(cache=True)
def _raster_rgba(points, lighting_v, uv, triangles, tex, color, depth, alpha_ref):
    """Orthographic rasterizer with alpha-cutout support for hair cards, lace & eyelashes."""
    th, tw = tex.shape[:2]
    h, w = depth.shape
    for a, b, c in triangles:
        ax, ay, az = points[a]
        bx, by, bz = points[b]
        cx, cy, cz = points[c]
        left = max(0, math.ceil(min(ax, bx, cx)))
        right = min(w - 1, math.floor(max(ax, bx, cx)))
        top = max(0, math.ceil(min(ay, by, cy)))
        bottom = min(h - 1, math.floor(max(ay, by, cy)))
        det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if left > right or top > bottom or abs(det) < 1e-7:
            continue
        for y in range(top, bottom + 1):
            for x in range(left, right + 1):
                q = ((x - ax) * (cy - ay) - (y - ay) * (cx - ax)) / det
                r = ((y - ay) * (bx - ax) - (x - ax) * (by - ay)) / det
                p = 1.0 - q - r
                if min(p, q, r) < -1e-6:
                    continue
                z = p * az + q * bz + r * cz
                if z >= depth[y, x]:
                    continue
                u = (p * uv[a, 0] + q * uv[b, 0] + r * uv[c, 0]) * tw - 0.5
                v = (p * uv[a, 1] + q * uv[b, 1] + r * uv[c, 1]) * th - 0.5
                i, j = math.floor(u), math.floor(v)
                f, g = u - i, v - j
                i0, i1, j0, j1 = i % tw, (i + 1) % tw, j % th, (j + 1) % th
                if alpha_ref > 0:
                    al = (1.0 - g) * ((1.0 - f) * tex[j0, i0, 3] + f * tex[j0, i1, 3])
                    al += g * ((1.0 - f) * tex[j1, i0, 3] + f * tex[j1, i1, 3])
                    if al < alpha_ref:
                        continue
                depth[y, x] = z
                for k in range(3):
                    s = (1.0 - g) * ((1.0 - f) * tex[j0, i0, k] + f * tex[j0, i1, k])
                    s += g * ((1.0 - f) * tex[j1, i0, k] + f * tex[j1, i1, k])
                    s *= p * lighting_v[a, k] + q * lighting_v[b, k] + r * lighting_v[c, k]
                    color[y, x, k] = s


def _load_preview_textures(decoded_dir: Path, diffuse: dict):
    textures = {}
    alpha_refs = {
        'Astarion_Hair_D': lighting.HAIR_ALPHA_REF[0],
        'Astarion_Lace_D': lighting.CUTOUT_ALPHA_REF[0],
        'Astarion_Eyelashes_D': lighting.CUTOUT_ALPHA_REF[0],
    }
    for path in sorted(decoded_dir.glob(f'*_{config.SOURCE_ID}.npz')):
        with np.load(path, allow_pickle=False) as data:
            for key in np.unique(data['mat'].astype(str)):
                if key in textures:
                    continue
                with Image.open(decoded_dir / (key + '.dds')) as im:
                    arr = np.asarray(im.convert('RGBA')).copy()
                atlas = key.removeprefix('Astarion_').removesuffix('_D')
                if atlas in diffuse:
                    lut = lighting.srgb(lighting.linear(np.arange(256)) / diffuse[atlas])
                    arr[..., :3] = lut[arr[..., :3]]
                textures[key] = (arr, alpha_refs.get(key, 0))
    return textures


def render_preview(decoded_dir: Path, output: Path, height: int = 1400, ss: int = 2):
    light_info = json.loads((decoded_dir / 'astarion-lighting.json').read_text('utf8'))
    diffuse = light_info['linearDiffuse']
    textures = _load_preview_textures(decoded_dir, diffuse)
    parts = []
    for path in sorted(decoded_dir.glob(f'*_{config.SOURCE_ID}.npz')):
        with np.load(path, allow_pickle=False) as data:
            tri = data['tri'].astype(np.int32)
            if not tri.size:
                continue
            mat = data['mat'].astype(str)
            pos, norm, uv = (data[k].astype(np.float32) for k in ('pos', 'norm', 'uv'))
            groups = {k: tri[mat == k] for k in np.unique(mat)}
            parts.append((pos, norm, uv, groups))

    def render_view(size, angle, portrait=False):
        w, h = (n * ss for n in size)
        s, c = math.sin(math.radians(angle)), math.cos(math.radians(angle))
        rot = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], dtype=np.float32)
        positions = np.concatenate([p[0] for p in parts]) @ rot
        lo, hi = positions.min(0), positions.max(0)
        center = (lo + hi) * 0.5
        scale = min(h * 0.90 / (hi[1] - lo[1]), w * 0.96 / (hi[0] - lo[0]))
        if portrait:
            scale = h * 4.4 / (hi[1] - lo[1])
            center[1] = hi[1] - h * 0.49 / scale
            center[0] = np.median(positions[positions[:, 1] > hi[1] - h * 0.56 / scale, 0])
        depth = np.full((h, w), np.inf, np.float32)
        color = base_preview.backdrop(w, h, portrait)
        for pos, norm, uv, groups in parts:
            proj = (pos @ rot - center) * scale
            proj[:, 0] += w * 0.5
            proj[:, 1] = h * 0.5 - proj[:, 1]
            normals = norm @ rot
            key_l = normals @ np.array([-0.45, 0.58, -0.68], np.float32)
            edge = (1.0 - np.minimum(1.0, np.abs(normals[:, 2]))) ** 3
            light = (0.86 + np.clip(key_l, -0.6, 1.0) * 0.24)[:, None] + edge[:, None] * np.array([0.06, 0.06, 0.09], np.float32)
            for name, tris in groups.items():
                tex, aref = textures[name]
                _raster_rgba(proj, light, uv, tris, tex, color, depth, aref)
        base_preview.contact_shade(color, depth, h * (0.024 if portrait else 0.007))
        return Image.fromarray(np.clip(color, 0, 255).astype(np.uint8)).resize(size, Image.Resampling.LANCZOS)

    pos_all = np.concatenate([p[0] for p in parts])
    span = np.ptp(pos_all, axis=0)
    full = round(height * max(0.62, 0.96 * span[0] / span[1]))
    head = round(height * 0.78)
    width = head + full * 2
    canvas = Image.new('RGB', (width, height + round(height * 0.098)), '#191a2a')
    for x, w, angle in ((0, head, 14), (head, full, 0), (head + full, full, 180)):
        canvas.paste(render_view((w, height), angle, portrait=(x == 0)), (x, 0))
    draw = ImageDraw.Draw(canvas)
    y = (height + canvas.height) // 2
    left = round(height * 0.04)
    draw.text((left, y), 'Astarion', '#f2d4cf', ImageFont.truetype('georgiai.ttf', round(height * 0.046)), anchor='lm')
    draw.text((left + height * 0.22, y), '阿斯代伦', '#fff5f7', ImageFont.truetype('msyh.ttc', round(height * 0.029)), anchor='lm')
    draw.text((width - left, y), f'NIGHTREIGN  /  {config.CREDIT}  /  绑定预览（无轮廓线）', '#d6d4ea',
              ImageFont.truetype('msyh.ttc', round(height * 0.021)), anchor='rm')
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    print(f'Rendered preview: {output} ({canvas.width}x{canvas.height})')


def render_faces(decoded_dir: Path, output: Path, tile: int = 320, ss: int = 2):
    light_info = json.loads((decoded_dir / 'astarion-lighting.json').read_text('utf8'))
    diffuse = light_info['linearDiffuse']
    textures = _load_preview_textures(decoded_dir, diffuse)
    data = np.load(decoded_dir / f'bd_m_{config.SOURCE_ID}.npz', allow_pickle=False)
    pos0, norm0, uv, tri, mat = data['pos'], data['norm'], data['uv'], data['tri'], data['mat'].astype(str)
    keep = np.isin(mat, ['Astarion_Face_D', 'Astarion_Eyes_D', 'Astarion_Mouth_D', 'Astarion_Eyelashes_D', 'Astarion_Hair_D'])

    _, _, mappings, _ = morphbin._geometry(decoded_dir)
    slices = []
    cur = 0
    with (decoded_dir / f'bd_m_{config.SOURCE_ID}.decoded').open('rb') as fh:
        cnt = struct.unpack('<I', fh.read(4))[0]
        for _ in range(cnt):
            nm = fh.read(fh.read(1)[0]).decode('ascii')
            nv, nf = struct.unpack('<II', fh.read(8))
            fh.seek(nv * 40 + nf * 12, 1)
            if nm in ('Astarion_Face_D', 'Astarion_Eyes_D', 'Astarion_Mouth_D', 'Astarion_Eyelashes_D'):
                slices.append((cur, cur + nv))
            cur += nv

    face_verts = pos0[:slices[0][1]]
    cx = float(np.median(face_verts[:, 0]))
    eyes_v = pos0[slices[1][0]:slices[1][1]]
    cy = float(np.mean(eyes_v[:, 1])) - 0.018
    tw = tile * ss
    scale = tw * 3.45
    cols, rows = 5, 3
    sheet = Image.new('RGB', (cols * tile, rows * (tile + 34)), '#1d1c28')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('msyh.ttc', 18)

    ang = math.radians(6)
    s, c = math.sin(ang), math.cos(ang)
    rot = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], dtype=np.float32)

    for idx, (label, spec) in enumerate(face.EXPRESSIONS.items()):
        p = pos0.copy()
        disp = morphbin._sample_clip(spec, mappings)
        off = 0
        for a, b in slices:
            p[a:b] += disp[off:off + (b - a)]
            off += b - a
        proj = (p @ rot - np.array([cx, cy, 0.0], np.float32)) * scale
        proj[:, 0] += tw * 0.5
        proj[:, 1] = tw * 0.5 - proj[:, 1]
        normals = norm0 @ rot
        light = (0.86 + np.clip(normals @ np.array([-0.3, 0.45, -0.75], np.float32), -0.5, 1.0) * 0.24)[:, None]
        light = np.repeat(light, 3, axis=1)
        color = base_preview.backdrop(tw, tw, True)
        depth = np.full((tw, tw), np.inf, np.float32)
        for key in ('Astarion_Mouth_D', 'Astarion_Eyes_D', 'Astarion_Face_D', 'Astarion_Eyelashes_D', 'Astarion_Hair_D'):
            sel = keep & (mat == key)
            if sel.any():
                tex, aref = textures[key]
                _raster_rgba(proj, light, uv, tri[sel], tex, color, depth, aref)
        img = Image.fromarray(np.clip(color, 0, 255).astype(np.uint8)).resize((tile, tile), Image.Resampling.LANCZOS)
        r, col = divmod(idx, cols)
        sheet.paste(img, (col * tile, r * (tile + 34)))
        draw.text((col * tile + tile // 2, r * (tile + 34) + tile + 17), label, '#fff0f0', font, anchor='mm')
    sheet.save(output)
    print(f'Rendered faces: {output} ({sheet.width}x{sheet.height})')


def runtime_assets(profile: dict, slot: int):
    out = config.DEST / 'pose-retarget'
    (out / 'expressions').mkdir(parents=True, exist_ok=True)
    profile['skinIds'] = [1720001 + slot - 7900 + i * 100 for i in range(10)]
    profile['name'] = f'{config.PREFIX}-{slot}'
    pf = out / f'{profile["name"]}.json'
    write_json(pf, profile)
    morph_stats = morphbin.write_morph(out / 'expressions/astarion-morph.bin', config.CHECK, profile['skinIds'])
    rows = []
    for line in (config.POSE / 'expressions/faces.tsv').read_text('utf-8-sig').splitlines():
        fields = line.split('\t')
        if 'daniya-white' in fields[0].split(','):
            rows.append(config.FACE_TAG + '\t' + '\t'.join(fields[1:]))
    assert len(rows) == 27 and len(set(x.split('\t')[1] for x in rows)) == 27
    (out / 'expressions/astarion-faces.tsv').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    (out / 'astarion-profile.toml').write_text(f'[[profiles]]\nfile = "{pf.name}"\nsha256 = "{digest(pf)}"\n', encoding='utf8')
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
    spec_path = config.WORK / 'spec.json'
    spec_path.write_text(json.dumps(lighting.spec_json(config.SOURCE_ID), indent=2), encoding='utf8')

    if not args.runtime_only:
        for proj in ('Parts', 'Havok'):
            run('build', ROOT / 'src' / proj, '--artifacts-path', config.ART, '-v:q')
        run(config.PARTS, 'rig', config.BASE, ROOT / 'temp/dynamic/ref')
        profile, orders, sections, floor_shift = build_geometry(args.slot)
        run(config.HAVOK, config.GEO / 'skeleton.json', config.GEO / 'hkx', 'AstarionRegistration')

        maps_dir = config.WORK / 'maps'
        if not args.reuse_maps or not (maps_dir / 'Astarion_Face_D.dds').exists():
            maps.build_maps(maps_dir)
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

    morph_stats = runtime_assets(profile, args.slot)
    report = dict(
        skin=profile['name'], model=args.slot, heroSkinIds=profile['skinIds'],
        source=config.SOURCE_ID, credit=config.CREDIT,
        meshes=sections, triangles=sum(s['Faces'] for s in sections),
        nodes=len(profile['target']),
        chains=len(profile['secondaryMotion']['chains']),
        colliders=len(profile['secondaryMotion']['colliders']),
        expressions=morph_stats,
        sha256={f.name: digest(f) for f in sorted(config.EXPORT.glob(f'*_{config.SOURCE_ID}.partsbnd.dcx'))},
        materials={f.name: digest(f) for f in sorted((config.SKIN_DIR / 'material').glob('*.matbin'))},
        skinJson=digest(config.SKIN_DIR / 'skin.json'),
        lighting=lighting.settings(),
    )
    (config.DEST / 'build.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print('BUILD SUMMARY:', json.dumps({k: report[k] for k in ('skin', 'model', 'triangles', 'nodes', 'chains', 'expressions')}, ensure_ascii=False))
    if not args.skip_preview:
        render_preview(config.CHECK, config.DEST / 'Astarion-preview.png', height=1400, ss=2)
        render_faces(config.CHECK, config.DEST / 'Astarion-faces.png', tile=300)


if __name__ == '__main__':
    main()
