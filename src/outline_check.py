"""Measure skinned contour meshes in decoded Lily FLVERs and render a comparison.

python -B src/outline_check.py temp/dynamic/decoded --model 5050
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

if __package__:
    from . import preview, face_preview, outline
else:
    import preview, face_preview, outline


def _measure(data, atlas):
    # Recheck that a new vertex is attached to a nearby original vertex
    # carrying the very same four local bone IDs, weights and quantized UV.
    faces, mats = data['tri'], data['mat']
    ink = faces[mats == 'Lily_Ink'+atlas+'_D']
    base = np.unique(faces[mats == 'Lily_'+atlas+'_D'])
    ids = np.unique(ink)
    pos, norm = data['pos'], data['norm']
    if not len(ids) or not len(base) or ids.min() <= base.max():
        raise ValueError('Missing or reordered outline for '+atlas)
    limit = outline.WIDTH_MM[atlas]
    uv = data['uv']
    attrs = np.c_[data['bones'], data['weights'], np.rint(uv*4096)]
    # Index a modest candidate neighbourhood in position space first.
    # Sub-mm seams and thin double-walled shells often share a location.
    nearby = cKDTree(pos[base]).query_ball_point(pos[ids], (limit+.003)*.001)
    counts = np.array(list(map(len, nearby)))
    src = base[np.concatenate(nearby).astype(int)]
    idx = np.repeat(np.arange(len(ids)), counts)
    match = np.all(attrs[src] == attrs[ids[idx]], axis=1)
    dist = np.linalg.norm(pos[src]-pos[ids[idx]], axis=1)*1000
    minimum = np.full(len(ids), np.inf)
    np.minimum.at(minimum, idx[match], dist[match])
    if not np.isfinite(minimum).all():
        raise ValueError(f'{atlas}: {np.isinf(minimum).sum()} vertices have no matching skin/UV')
    a, b, c = pos[ink].transpose(1, 0, 2)
    cross = np.cross(b-a, c-a)
    facing = (cross*norm[ink].mean(1)).sum(1)
    fraction = float((facing < 0).mean())
    if atlas == 'Veil':
        half = len(ink)//2
        if not np.array_equal(ink[:half], ink[half:, ::-1]):
            raise ValueError('Veil strips must cover both windings')
    elif fraction < .95:
        raise ValueError('Unexpected outline face direction on '+atlas)
    return dict(vertices=len(ids), triangles=len(ink), max_mm=round(float(minimum.max()), 4),
                matchedSkinAndUV=True, negativeCrossDotRatio=round(fraction, 5))


def _coverage(parts, angle, height=1600):
    """Orthographic ID pass. Report thickness of largest visible ink patch."""
    r = math.radians(angle)
    rot = np.array([[math.cos(r), 0, -math.sin(r)], [0, 1, 0],
                    [math.sin(r), 0, math.cos(r)]], 'f')
    p = np.concatenate([part[0] for part in parts]) @ rot
    spans = np.ptp(p, axis=0)
    scale = (height-12)/spans[1]
    width = math.ceil(spans[0]*scale+12)
    image = np.zeros((height, width, 3), np.float32)
    depth = np.full((height, width), np.inf, np.float32)
    center = (p.max(axis=0)+p.min(axis=0))*.5
    light = np.ones((max(len(part[0]) for part in parts), 3), np.float32)
    maps = [np.full((1, 1, 3), v, np.uint8) for v in (1, 2)]
    for points, _, uv, groups in parts:
        projected = (points @ rot-center)*scale
        projected[:, 0] += width/2
        projected[:, 1] = height/2-projected[:, 1]
        for label, triangles in groups.items():
            ink = label.startswith('Lily_Ink')
            preview.raster(projected, light, uv, triangles, maps[int(ink)], image, depth, ink)
    mask = (image[:, :, 0] > 1.5).astype(np.uint8)
    fraction = float(mask.sum()/np.isfinite(depth).sum())
    radius = float(cv2.distanceTransform(mask, cv2.DIST_L2, 5).max())
    if not .001 < fraction < .24 or radius > 12:
        raise ValueError(f'Unexpected ink occupancy at {angle}°: {fraction:.2%}, radius {radius}px')
    return dict(angle=angle, visibleInkRatio=round(fraction, 5), largestInkRadiusPx=round(radius, 3))


def _comparison(parts, textures, sheet):
    # Keep the same bounds for both rows by skipping only the ink triangles.
    plain = [(p,n,u,{k:v for k,v in groups.items() if not k.startswith('Lily_Ink')})
             for p,n,u,groups in parts]
    panels = [(0,580,True),(36,580,True),(0,830,False),(156,780,False)]
    h = 934
    canvas = Image.new('RGB', (sum(w for _,w,_ in panels), 2*h+180), '#1b1929')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('msyh.ttc', 34)
    small = ImageFont.truetype('msyh.ttc', 26)
    for i,(label,meshes) in enumerate([('原网格',plain), ('追加描边',parts)]):
        top = i*(h+90)
        draw.text((30, top+19), label, font=font, fill='#ffe9f2')
        draw.text((canvas.width-32, top+45),
                  '莉莉   /   鸣潮 · 1010浣     |     同一套贴图与离线灯光     |     绑定姿态',
                  font=small, fill='#cccce2', anchor='rm')
        left = 0
        for angle, w, portrait in panels:
            canvas.paste(preview.render(meshes, textures, (w,h), angle, 2, portrait),
                         (left,top+90))
            left += w
    sheet.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(sheet)


def check(folder, model=5050, sheet=None, asset=face_preview.ASSET):
    pattern = f'*_m_{model}.npz'
    parts, textures = preview.load(folder, pattern)
    info = {}
    for path in sorted(folder.glob(pattern)):
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        for name in np.unique(data['mat']):
            if name.startswith('Lily_Ink'):
                atlas = str(name)[8:-2]
                info[atlas] = _measure(data, atlas)
    if info.keys() != outline.WIDTH_MM.keys():
        raise ValueError('Missing contour layer')
    expressions = [name for name,*_ in face_preview.expressions(asset, parts[1], model)]
    views = [_coverage(parts,a) for a in range(0,360,30)]
    if sheet:
        _comparison(parts, textures, sheet)
    return dict(scope='Orthographic bind-pose checks, not in-game rendering',
                model=model, meshes=info, morphReadback=expressions, imageHeight=1600, views=views)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--model', default=5050, type=int)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--sheet', type=Path)
    parser.add_argument('--asset', type=Path, default=face_preview.ASSET)
    args = parser.parse_args()
    result = check(args.folder, args.model, args.sheet, args.asset)
    encoded = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(encoded, 'utf8')
    print(encoded)
