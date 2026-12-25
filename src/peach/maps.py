"""Build BC7 DDS texture sets for Peach Ice (蜜桃冰 / 千咲)."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from textures import convert
from .config import GROUPS, TEX_ALIAS, CUTOUT_ATLASES, TEX_DIR
from .lighting import FILL, INK, fill_map, diffuse_map, fabric_response


def _blur(channel, sigma):
    return cv2.GaussianBlur(channel, (0, 0), sigma)


def _rgb(*channels):
    return Image.fromarray(np.stack(channels, axis=-1).round().clip(0, 255).astype(np.uint8))


def _extend(pixels, empty):
    if empty.all():
        raise ValueError('Texture has no solid texels')
    y, x = distance_transform_edt(empty, return_distances=False, return_indices=True)
    return pixels[y, x]


def resolve_tex(path: Path | None) -> Path:
    if path is None:
        raise ValueError('Material has no texture')
    if path.exists():
        return path
    if path.name in TEX_ALIAS and TEX_ALIAS[path.name].exists():
        return TEX_ALIAS[path.name]
    raise FileNotFoundError(f'Missing texture: {path}')


def load_albedo(model, atlas: str, mat_indices: list[int]) -> Image.Image:
    if atlas in CUTOUT_ATLASES:
        src = TEX_DIR / CUTOUT_ATLASES[atlas]
        im = Image.open(src)
        if im.mode == 'LA':
            # 5xing.png is grayscale luminance + alpha: keep pure black RGB + alpha.
            arr = np.asarray(im)
            rgba = np.zeros((*arr.shape[:2], 4), dtype=np.uint8)
            rgba[..., :3] = arr[..., 0:1]
            rgba[..., 3] = arr[..., 1]
            im = Image.fromarray(rgba, mode='RGBA')
        else:
            im = im.convert('RGBA')
        arr = np.asarray(im)
        if atlas == 'Star':
            return Image.new('RGB', (16, 16), (0, 0, 0))
        if atlas == 'EyeHi':
            return Image.new('RGB', (16, 16), (255, 255, 255))
        # Extend solid color into transparent margin so mipmaps never bleed white/red borders.
        return Image.fromarray(_extend(arr[..., :3].copy(), arr[..., 3] < 200))
    tex = resolve_tex(model.materials[mat_indices[0]].texture)
    im = Image.open(tex)
    if im.mode == 'RGBA':
        arr = np.asarray(im)
        if (arr[..., 3] < 250).any():
            return Image.fromarray(_extend(arr[..., :3].copy(), arr[..., 3] < 200))
    return im.convert('RGB')


def hair_normal(image: Image.Image) -> Image.Image:
    y = np.asarray(image.convert('L'), np.float32)
    dy, dx = np.gradient(_blur(y, 2.5))
    # Gentle directional strand relief + soft gloss band.
    hi = np.clip((_blur(y, 1.2) - _blur(y, 10.0)) * 1.4, -18.0, 32.0)
    gloss = np.clip(118.0 + hi, 80.0, 160.0)
    return _rgb(128.0 - np.clip(2.0 * dx, -12.0, 12.0),
                128.0 + np.clip(2.0 * dy, -12.0, 12.0),
                gloss)


def detail_normal(image: Image.Image, name: str) -> Image.Image:
    flat = {'Eye': 195, 'EyeHi': 220, 'Face': 48, 'Star': 56}
    if name in flat:
        return Image.new('RGB', (16, 16), (128, 128, flat[name]))
    if name in ('Bangs', 'Hair'):
        return hair_normal(image)
    y = np.asarray(image.convert('L'), np.float32)
    height = 0.30 * _blur(y, 1.3) + 1.6 * _blur(y, 4.5)
    dy, dx = np.gradient(height)
    scale = {'UpMetal': 2.2, 'DownMetal': 2.2, 'Cloth': 1.8, 'SkirtBow': 1.9, 'Hat': 1.8}.get(name, 2.1)
    resp = scale / np.sqrt(1.0 + (dx * dx + dy * dy) * (scale / 75.0) ** 2)
    r, g = 128.0 - dx * resp, 128.0 + dy * resp
    lum = _blur(y, 2.0)
    if name in ('UpMetal', 'DownMetal'):
        b = 165.0 + 0.14 * lum
    elif name in ('Cloth',):
        b = 34.0 + 0.08 * lum
    else:
        b = 48.0 + 0.10 * lum
    return _rgb(r, g, _blur(b.astype(np.float32), 1.2))


def build_maps(model, output_dir: Path) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []

    def write(name: str, image: Image.Image, color: bool = False):
        fmt = 'BC7_UNORM_SRGB' if color else 'BC7_UNORM'
        dest = out / f'Peach_{name}.dds'
        paths.append(convert(image, dest, fmt, alpha='opaque', dx10=True))

    # Non-metal baseline and crisp metal map for hair ornaments & buckles.
    write('Metal', Image.new('RGB', (16, 16), (0, 0, 0)))
    write('Gold_M', Image.new('RGB', (16, 16), (172, 0, 0)))

    for _, atlas, mat_indices in GROUPS:
        image = load_albedo(model, atlas, mat_indices)
        normal = detail_normal(image, atlas)
        if atlas in FILL:
            normal = fabric_response(atlas, image, normal)
            write(atlas + '_E', fill_map(atlas, image), color=True)
            image = diffuse_map(atlas, image)
        write(atlas + '_D', image, color=True)
        write(atlas + '_N', normal)

    for name, rgb in INK.items():
        image = Image.new('RGB', (16, 16), rgb)
        write(name + '_D', diffuse_map(name, image), color=True)
        write(name + '_E', fill_map(name, image), color=True)
        write(name + '_N', Image.new('RGB', (16, 16), (128, 128, 5)))
    return paths
