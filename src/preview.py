"""Orthographic contact sheet of the decoded FLVER meshes and albedo DDS files.

Usage: python -B src/preview.py temp/verify temp/Lily.png --pattern "*_5050.npz"

This CPU preview uses its own lighting. The albedo alpha channel is a shader
mask, so only RGB is displayed. This tool does not evaluate
game shaders, clothing physics, skeleton animation or part visibility rules.
"""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
os.environ["NUMBA_CACHE_DIR"] = str(ROOT / "temp/numba")
from numba import njit


def load(folder, pattern):
    """Read each part independently. All face indices refer to the same part."""
    parts, textures = [], {}
    info = folder / 'lily-lighting.json'
    diffuse = json.loads(info.read_text('utf8')).get('linearDiffuse', {}) if info.is_file() else {}
    for path in sorted(folder.glob(pattern)):
        with np.load(path, allow_pickle=False) as data:
            tri = data["tri"].astype(np.int32)
            if not tri.size:
                continue
            mat = data["mat"].astype(str)
            pos, norm, uv = (data[key].astype(np.float32) for key in ("pos", "norm", "uv"))
            if (pos.shape != (len(pos), 3) or norm.shape != pos.shape
                    or uv.shape != (len(pos), 2) or tri.shape != (len(tri), 3)
                    or mat.shape != (len(tri),) or tri.min() < 0 or tri.max() >= len(pos)
                    or not all(np.isfinite(a).all() for a in (pos, norm, uv))):
                raise ValueError(f"Invalid mesh arrays in {path}")
            groups = {}
            for key in np.unique(mat):
                if not key or Path(key).name != key:
                    raise ValueError(f"Invalid albedo name {key!r} in {path}")
                if key not in textures:
                    with Image.open(folder / (key + ".dds")) as image:
                        textures[key] = np.asarray(image.convert("RGB"))
                    atlas = key.removeprefix('Lily_').removesuffix('_D')
                    if atlas in diffuse:
                        if __package__:
                            from .lighting import srgb, linear
                        else:
                            from lighting import srgb, linear
                        lut = srgb(linear(np.arange(256)) / diffuse[atlas])
                        textures[key] = lut[textures[key]]
                groups[key] = tri[mat == key]
            parts.append((pos, norm, uv, groups))
    if not parts:
        raise ValueError(f"No geometry matching {pattern} in {folder}")
    return parts, textures


@njit(cache=True)
def raster(points, lighting, uv, triangles, tex, color, depth, cull=False):
    """Interpolate barycentric UVs in screen space for an orthographic camera."""
    th, tw = tex.shape[:2]
    h, w = depth.shape
    for a, b, c in triangles:
        ax, ay, az = points[a]
        bx, by, bz = points[b]
        cx, cy, cz = points[c]
        left = max(0, math.ceil(min(ax, bx, cx)))
        right = min(w-1, math.floor(max(ax, bx, cx)))
        top = max(0, math.ceil(min(ay, by, cy)))
        bottom = min(h-1, math.floor(max(ay, by, cy)))
        det = (bx-ax)*(cy-ay) - (cx-ax)*(by-ay)
        # Screen Y is flipped and the camera looks down +Z. Single-sided
        # FLVER faces in front of this camera have negative projected area.
        if left > right or top > bottom or abs(det) < 1e-7 or (cull and det >= 0):
            continue
        for y in range(top, bottom + 1):
            for x in range(left, right + 1):
                q = ((x-ax)*(cy-ay) - (y-ay)*(cx-ax)) / det
                r = ((y-ay)*(bx-ax) - (x-ax)*(by-ay)) / det
                p = 1 - q - r
                if min(p, q, r) < -1e-6:
                    continue
                z = p*az + q*bz + r*cz
                if z >= depth[y, x]:
                    continue
                u = (p*uv[a, 0] + q*uv[b, 0] + r*uv[c, 0]) * tw - 0.5
                v = (p*uv[a, 1] + q*uv[b, 1] + r*uv[c, 1]) * th - 0.5
                i, j = math.floor(u), math.floor(v)
                f, g = u-i, v-j
                i0, i1, j0, j1 = i % tw, (i+1) % tw, j % th, (j+1) % th
                depth[y, x] = z
                for k in range(3):
                    s = (1-g)*((1-f)*tex[j0, i0, k] + f*tex[j0, i1, k])
                    s += g*((1-f)*tex[j1, i0, k] + f*tex[j1, i1, k])
                    s *= p*lighting[a, k] + q*lighting[b, k] + r*lighting[c, k]
                    color[y, x, k] = s


@njit(cache=True)
def contact_shade(color, depth, radius):
    """A light depth-based shadow under adjacent layers of cloth and hair."""
    h, w = depth.shape
    for y in range(h):
        for x in range(w):
            z = depth[y, x]
            if z == np.inf:
                continue
            occlusion = 0.
            for i in range(16):
                a = i * 2.39996
                r = (i + 1) / 16 * radius
                px, py = x + round(math.cos(a)*r), y + round(math.sin(a)*r)
                if 0 <= px < w and 0 <= py < h:
                    dz = z - depth[py, px]
                    if dz > r*0.6:
                        occlusion += min((dz-r*0.6)/r, 1) * max(0., 1-dz/(radius*6))
            for k in range(3):
                color[y, x, k] *= 1 - occlusion*0.017


def backdrop(w, h, portrait):
    y, x = np.ogrid[0:h, 0:w]
    y = y.astype(np.float32)/h
    x = (x.astype(np.float32)-w/2)/h
    glow = np.exp(-3.0*(x*x + (y-0.46)**2))
    base = np.array((24, 26, 42), np.float32)
    tint = np.array((87, 77, 99) if portrait else (83, 88, 111), np.float32)
    color = base + glow[:, :, None] * tint
    if not portrait:
        shadow = np.exp(-45*x*x - 7500*(y-0.95)**2)
        color *= 1 - shadow[:, :, None]*0.55
    return color


def render(parts, textures, size, angle, ss, portrait=False):
    w, h = (n * ss for n in size)
    s, c = math.sin(math.radians(angle)), math.cos(math.radians(angle))
    rotation = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], dtype=np.float32)
    positions = np.concatenate([part[0] for part in parts]) @ rotation
    lo, hi = positions.min(axis=0), positions.max(axis=0)
    center = (lo + hi) / 2
    scale = min(h*0.90/(hi[1]-lo[1]), w*0.96/(hi[0]-lo[0]))
    if portrait:
        # Crop around the head. Preserve the bind-pose proportions.
        scale = h * 4.0 / (hi[1]-lo[1])
        center[1] = hi[1] - h * 0.46 / scale
        center[0] = np.median(positions[positions[:, 1] > hi[1] - h*.53/scale, 0])
    depth = np.full((h, w), np.inf, np.float32)
    color = backdrop(w, h, portrait)
    for pos, norm, uv, groups in parts:
        projected = (pos @ rotation - center) * scale
        projected[:, 0] += w/2
        projected[:, 1] = h/2 - projected[:, 1]
        normals = norm @ rotation
        key = normals @ np.array([-0.45, 0.63, -0.63], np.float32)
        edge = (1 - np.minimum(1, np.abs(normals[:, 2])))**3
        light = (0.92 + np.clip(key, -0.5, 1) * 0.13)[:, None]
        light = light + edge[:, None] * np.array([.07, .08, .12], np.float32)
        for name, tris in groups.items():
            raster(projected, light, uv, tris, textures[name], color, depth,
                   name.startswith("Lily_Ink"))
    contact_shade(color, depth, h*(.027 if portrait else .007))
    return Image.fromarray(np.clip(color, 0, 255).astype(np.uint8)).resize(
        size, Image.Resampling.LANCZOS)


def sheet(folder, output, pattern=None, height=1400, ss=2):
    if pattern is None:
        pattern = "*_5050.npz" if any(folder.glob("*_5050.npz")) else "*.npz"
    parts, textures = load(folder, pattern)
    pos = np.concatenate([part[0] for part in parts])
    span = np.ptp(pos, axis=0)
    full = round(height * max(.62, .96*span[0]/span[1]))
    head = round(height*.75)
    width = head + full*2
    canvas = Image.new("RGB", (width, height + round(height*.098)), "#191a2a")
    for x, w, angle in ((0, head, 12), (head, full, 0), (head+full, full, 180)):
        image = render(parts, textures, (w, height), angle, ss, portrait=x==0)
        canvas.paste(image, (x, 0))
    draw = ImageDraw.Draw(canvas)
    y = (height + canvas.height) // 2
    left = round(height*.04)
    def font(face, scale):
        return ImageFont.truetype(face, round(height * scale))

    draw.text((left, y), "Lily", "#f4dbe4", font("georgiai.ttf", .052), anchor="lm")
    draw.text((left+height*.12, y), "莉莉", "#fff5f7", font("simsun.ttc", .033), anchor="lm")
    draw.text((left+height*.23, y), "模型   鸣潮 / 1010浣", "#bbb7d2", font("msyh.ttc", .021), anchor="lm")
    draw.text((width-left, y), "NIGHTREIGN      /    绑定姿态 · 离线预览", "#d6d4ea",
              font("msyh.ttc", .021), anchor="rm")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    print(f"{output}  {canvas.width} x {canvas.height}  {len(parts)} parts  {len(textures)} textures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pattern")
    parser.add_argument("--height", type=int, default=1400)
    parser.add_argument("--ss", type=int, default=2, choices=(1, 2, 3, 4))
    sheet(**vars(parser.parse_args()))
