"""Render the finished NRMORPH2 asset against extracted FLVER buffers and DDS.

python -B src/face_preview.py
python -B src/face_preview.py --folder temp/dynamic/installed --model 7901

No PMX files, build-time morph definitions or original texture sources are used.
"""
import argparse
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from . import preview
else:
    import preview


ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist/dynamic"
ASSET = DIST / "pose-retarget/expressions/lily-morph.bin"
DECODED = ROOT / "temp/dynamic/decoded"
OUTPUT = DIST / "Lily-faces.png"


def expressions(path, body, model):
    """Reconstruct each static expression, validating body stream offsets."""
    raw = Path(path).read_bytes()
    h = struct.unpack_from("<8s15i6f5i32s", raw)
    magic, version, nk, nc, nm, nv, nd, nctrl, blink = h[:9]
    if (magic, version, nc, nm, h[23], h[24], h[-1].rstrip(b"\0")) != (
            b"NRMORPH2", 2, 15, 2, 3, 10, b"lily"):
        raise ValueError("Expected a body expression asset for Lily")
    offset = 144

    def read(dtype, count):
        nonlocal offset
        data = np.frombuffer(raw, dtype=dtype, count=count, offset=offset)
        offset += data.nbytes
        return data

    skins = read("<i4", h[24])
    if model != 5050 and not np.array_equal(skins, 1720001 + model - 7900 + 100*np.arange(10)):
        raise ValueError(f"Expression IDs do not match slot {model}")
    mesh = read(("<i4", 5), nm)
    weights = read("<f4", nk)
    keys = read([("name", "S128"), ("start", "<u4"), ("count", "<u4")], nk)
    clips = read([("name", "S32"), ("start", "<u4"), ("count", "<u4"), ("pad", "V8")], nc)
    controls = read([("key", "<u4"), ("count", "<u4"), ("points", "<f4", 8)], nctrl)
    basis = read([("p", "<f4", 3), ("n", "<f4", 3), ("rest", "<f4", 3), ("pack", "V4")], nv)
    changes = read([("idx", "<u4"), ("p", "<f4", 3), ("n", "<f4", 3)], nd)
    if (offset != len(raw) or keys[blink]["name"] != b"E_Close"
            or np.any(changes["idx"] >= nv) or np.any(controls["key"] >= nk)
            or np.any(controls["count"] != 1) or np.any(weights)):
        raise ValueError("Invalid expression ranges or non-static controls")

    pos, norm, _, groups = body
    order = sorted(groups, key=lambda name: groups[name].min())
    indices = []
    for (stream, count, start, width, _), name in zip(mesh, ("Lily_Face_D", "Lily_Eye_D")):
        ids = np.unique(groups[name])
        if (stream != width * order.index(name) or len(ids) != count
                or start != sum(map(len, indices))):
            raise ValueError(f"FLVER / morph stream mismatch for {name}")
        indices.append(ids)
    ids = np.concatenate(indices)
    if not (np.array_equal(pos[ids], basis["p"]) and np.array_equal(norm[ids], basis["n"])):
        raise ValueError("Morph basis differs from the supplied FLVER")
    for clip in clips:
        p, n = pos.copy(), norm.copy()
        first = int(clip["start"])
        for ctrl in controls[first:first + int(clip["count"])]:
            key = keys[ctrl["key"]]
            start = int(key["start"])
            delta = changes[start:start + int(key["count"])]
            idx = ids[delta["idx"]]
            p[idx] += ctrl["points"][1] * delta["p"]
            n[idx] += ctrl["points"][1] * delta["n"]
        yield clip["name"].decode(), p, n


def portrait(parts, textures, size, ss):
    """Frame Lily's eyes at the same height for all expressions."""
    side = size * ss
    depth = np.full((side, side), np.inf, np.float32)
    color = preview.backdrop(side, side, True)
    for pos, norm, uv, groups in parts:
        points = (pos - np.array([0., 1.613, 0.], np.float32)) * (side/.217)
        points[:, 0] += side/2
        points[:, 1] = side/2 - points[:, 1]
        key = norm @ np.array([-.45, .63, -.63], np.float32)
        edge = (1 - np.minimum(1, np.abs(norm[:, 2])))**3
        light = (.92 + np.clip(key, -.5, 1)*.13)[:, None]
        light += edge[:, None] * np.array([.07], np.float32)
        light = np.repeat(light, 3, axis=1)
        light[:, 2] += .05 * edge
        for name, tris in groups.items():
            preview.raster(points, light, uv, tris, textures[name], color, depth,
                           name.startswith("Lily_Ink"))
    preview.contact_shade(color, depth, side*.035)
    return Image.fromarray(color.clip(0, 255).astype("u1")).resize(
        (size, size), Image.Resampling.LANCZOS)


def sheet(folder=DECODED, asset=ASSET, output=OUTPUT, model=5050, size=384, ss=2):
    folder, output = Path(folder), Path(output)
    paths = sorted(folder.glob(f"*_m_{model}.npz"))
    if [p.name[:2] for p in paths] != ["am", "bd", "hd", "lg"]:
        raise ValueError("Expected four extracted parts from a single Lily model")
    parts, textures = preview.load(folder, f"*_m_{model}.npz")
    body = parts[1]
    margin, gap, caption, top = [round(size*r) for r in (.09, .026, .145, .31)]
    width = 2*margin + 5*size + 4*gap
    height = top + 3*(size+caption) + 2*gap + margin
    canvas = Image.new("RGB", (width, height), "#191a2a")
    draw = ImageDraw.Draw(canvas)

    def font(file, factor):
        return ImageFont.truetype(file, round(size*factor))

    draw.text((margin, top*.46), "Lily", "#f4dbe4", font("georgiai.ttf", .16), anchor="lm")
    draw.text((margin+size*.39, top*.46), "莉莉   /   表情预览", "#fff5f7",
              font("msyh.ttc", .083), anchor="lm")
    draw.text((width-margin, top*.46), "鸣潮  /  1010浣       ·       NIGHTREIGN   离线渲染",
              "#cac5e2", font("msyh.ttc", .059), anchor="rm")
    caption_font = font("msyh.ttc", .066)
    labels = []
    for i, (label, p, n) in enumerate(expressions(asset, body, model)):
        parts[1] = (p, n, *body[2:])
        x = margin + (i % 5)*(size+gap)
        y = top + (i // 5)*(size+caption+gap)
        canvas.paste(portrait(parts, textures, size, ss), (x, y))
        draw.text((x+size/2, y+size+caption*.48), label,
                  "#f8e7ef", caption_font, anchor="mm")
        labels.append(label)
    if len(set(labels)) != 15:
        raise ValueError("Expected 15 distinct clip labels")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    print(f"{output}  {width} x {height}  {len(labels)} clips from {asset}")
    return output


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=DECODED)
    ap.add_argument("--asset", type=Path, default=ASSET)
    ap.add_argument("--output", type=Path, default=OUTPUT)
    ap.add_argument("--model", type=int, default=5050)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--ss", type=int, default=2, choices=(1, 2, 3, 4))
    sheet(**vars(ap.parse_args()))
