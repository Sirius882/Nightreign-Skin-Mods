"""Lily 1.05 texture packing for the Nightreign skin material templates."""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

if __package__:
    from .textures import convert, lily_albedo
else:
    from textures import convert, lily_albedo


# Map each exported material to its PMX base atlas.
MATERIALS = {
    "Eye": 1, "Face": 9, "Braid": 10, "Cloth": 11, "Down": 15, "Shoes": 15, "Star": 16,
    "Up": 17, "Bangs": 21, "Hair": 23, "Gold": 25, "Liquid": 26, "Veil": 29,
}


def _mask(folder, suffix):
    path, = folder.glob("*Md10011" + suffix + ".png")
    with Image.open(path) as im:
        return im.convert("L")


def _blur(channel, sigma):
    return cv2.GaussianBlur(channel, (0, 0), sigma)


def _rgb(*channels):
    pixels = np.stack(channels, axis=-1).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(pixels)


def _extend(pixels, empty):
    """For each texel outside a UV island, use its closest solid texel."""
    if empty.all():
        raise ValueError("Texture has no solid texels")
    y, x = distance_transform_edt(empty, return_distances=False, return_indices=True)
    return pixels[y, x]


def hair_maps(image, highlight):
    """Add some of the missing PMX reflection to the painted highlight bands."""
    hi = np.asarray(highlight, np.float32) / 255
    light = np.minimum(hi * 0.38 + _blur(hi, 4) * 0.18, 0.5)
    pixels = np.asarray(image.convert("RGB"), np.float32)
    color = pixels + (255 - pixels) * light[:, :, None]
    albedo = Image.fromarray(color.round().astype(np.uint8))
    # Preserve soft PMX shading with only a shallow relief along the hair.
    y = np.asarray(image.convert("L"), np.float32)
    dy, dx = np.gradient(_blur(y, 3))
    gloss = 133 + _blur(hi, 3) * 53 + np.clip((_blur(y, 1) - _blur(y, 12)), -12, 24)
    normal = _rgb(128 - np.clip(2*dx, -13, 13), 128 + np.clip(2*dy, -13, 13), gloss)
    return albedo, normal


def detail_normal(image, name):
    """Estimate tangent XY at two detail scales, using the template's packed B.

    The donor Normal textures use a separate material control channel in B.
    Most surfaces are 71, with accents around 170–199. Keep this convention
    instead of inserting a tangent-space Z component.
    """
    flat = {"Eye": 199, "Face": 56, "Star": 56, "Liquid": 184}
    if name in flat:
        return Image.new("RGB", (16, 16), (128, 128, flat[name]))
    y = np.asarray(image.convert("L"), np.float32)
    # Keep the coarser folds and moderate steep albedo transitions at UV seams.
    height = 0.35 * _blur(y, 1.4) + 1.9 * _blur(y, 5)
    dy, dx = np.gradient(height)
    scale = {"Up": 2.3, "Braid": 1.2, "Gold": 2.1}.get(name, 3.3)
    response = scale / np.sqrt(1 + (dx*dx + dy*dy) * (scale / 85)**2)
    r, g = 128 - dx * response, 128 + dy * response
    lum = _blur(y, 2)
    if name == "Gold":
        b = 157 + 0.14 * lum
    elif name == "Braid":
        b = 80 + 0.08 * lum
    elif name == "Up":
        red, green, blue = np.asarray(image.convert("RGB"), np.float32).transpose(2, 0, 1)
        # Lily's Up atlas contains gold fasteners and white flowers.
        accent = (red - blue > 27) & (green - blue > 10)
        b = np.where(accent, 188, 71)
    elif name in ("Down", "Shoes"):
        b = np.where(lum < 200, 188, 71)
    else:
        b = np.select([lum > 200, lum > 105], [199, 170], default=71)
    return _rgb(r, g, _blur(b.astype(np.float32), 1.3))


def build_maps(model, output_dir, *, dynamic=False, veil_only=False, stocking_dir=None):
    """Keep the original three-map material for the standard skin."""
    if dynamic:
        if __package__:
            from .lighting import fill_map, diffuse_map, fabric_response, FILL
        else:
            from lighting import fill_map, diffuse_map, fabric_response, FILL
    out = Path(output_dir)
    extra = model.materials[1].texture.parent.parent / "AONMPB"
    paths = []

    def write(name, image, color=False):
        fmt = "BC7_UNORM_SRGB" if color else "BC7_UNORM"
        dest = out / f"Lily_{name}.dds"
        paths.append(convert(image, dest, fmt, alpha="opaque", dx10=True))

    # A moderate metallic response keeps the painted bottle fittings legible.
    if not veil_only:
        write("Metal", Image.new("RGB", (16, 16), (0, 0, 0)))
        write("Gold_M", Image.new("RGB", (16, 16), (164, 0, 0)))
    for name, index in MATERIALS.items():
        if veil_only and name != "Veil":
            continue
        image = lily_albedo(model, index)
        # Mesh silhouettes carry the cutouts. Remove the white matte around
        # each edge to avoid halos during bilinear filtering and mip generation.
        if name == "Star":
            image = Image.new("RGB", (16, 16), (0, 0, 0))
        elif name == "Veil":
            pixels = np.asarray(image)
            image = Image.fromarray(_extend(pixels, pixels[:, :, 3] < 235))
        if name in ("Bangs", "Hair"):
            image, normal = hair_maps(image, _mask(extra, name + "_Hi"))
        else:
            normal = detail_normal(image, name)
        if dynamic and name in FILL:
            normal = fabric_response(name, image, normal)
            if name == "Veil":
                if __package__:
                    from .veil_fabric import dress
                else:
                    from veil_fabric import dress
                image, normal = dress(model, image, normal)
            write(name + "_E", fill_map(name, image), color=True)
            image = diffuse_map(name, image)
        write(name + "_D", image, color=True)
        write(name + "_N", normal)
    if dynamic and not veil_only and stocking_dir is not None:
        if __package__:
            from .lighting import FEET_INK
        else:
            from lighting import FEET_INK
        sd = Path(stocking_dir)
        sf_img = Image.open(sd / "Lily_StockingFoot_albedo.png").convert("RGB")
        sf_nrm = Image.open(sd / "Lily_StockingFoot_normal.png").convert("RGB")
        sf_nrm = fabric_response("StockingFoot", sf_img, sf_nrm)
        write("StockingFoot_E", fill_map("StockingFoot", sf_img), color=True)
        write("StockingFoot_D", diffuse_map("StockingFoot", sf_img), color=True)
        write("StockingFoot_N", sf_nrm)
        for name, rgb in FEET_INK.items():
            image = Image.new("RGB", (16, 16), rgb)
            write(name + "_D", diffuse_map(name, image), color=True)
            write(name + "_E", fill_map(name, image), color=True)
            write(name + "_N", Image.new("RGB", (16, 16), (128, 128, 5)))
    if dynamic and not veil_only:
        if __package__:
            from .lighting import INK
        else:
            from lighting import INK
        for name, rgb in INK.items():
            image = Image.new("RGB", (16,16), rgb)
            write(name + "_D", diffuse_map(name,image), color=True)
            write(name + "_E", fill_map(name,image), color=True)
            write(name + "_N", Image.new("RGB", (16,16), (128,128,5)))
    return paths
