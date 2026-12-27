"""Build BC7 DDS texture sets for Astarion using BG3 PBR albedo, PM, and OpenGL normals."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from textures import convert
from .config import TEX_DIR
from .lighting import FILL, fill_map, diffuse_map


def _extend_rgb(rgba: np.ndarray, empty: np.ndarray) -> np.ndarray:
    """Fill transparent pixels with nearest opaque RGB so mipmaps never bleed dark/white halos."""
    out = rgba.copy()
    if empty.all() or not empty.any():
        return out
    y, x = distance_transform_edt(empty, return_distances=False, return_indices=True)
    out[..., :3] = out[y, x, :3]
    return out


def _normal_with_gloss(nm_path: Path | None, pm_path: Path | None, atlas: str, size: tuple[int, int]) -> Image.Image:
    """Combine BG3 OpenGL tangent XY normals with Nightreign-calibrated glossiness in B."""
    if nm_path is None:
        return Image.new('RGB', (16, 16), (128, 128, {'Lace': 36, 'Eyelashes': 32, 'Hair': 98}.get(atlas, 52)))
    nm = np.asarray(Image.open(nm_path).convert('RGB'), dtype=np.float32)
    h, w = nm.shape[:2]

    if pm_path is not None:
        pm_im = Image.open(pm_path).convert('RGB')
        if pm_im.size != (w, h):
            pm_im = pm_im.resize((w, h), Image.Resampling.BILINEAR)
        pm = np.asarray(pm_im, dtype=np.float32) / 255.0
        metal = pm[..., 0]
        rough = pm[..., 1]
        # Nightreign's C[AMSN] normal.B gloss curve is non-linear:
        # matte cloth/leather sits around 34..84, satin/velvet 56..96, metallic gold 156..204.
        smooth = np.clip(1.0 - rough, 0.0, 1.0)
        gloss_dielectric = 30.0 + 54.0 * smooth
        gloss_metal = 148.0 + 58.0 * smooth
        gloss = np.where(metal > 0.45, gloss_metal, gloss_dielectric)
        if atlas == 'Boots':
            gloss = 38.0 + 48.0 * smooth
        elif atlas == 'Mouth':
            gloss = 115.0 + 68.0 * smooth
    else:
        default_b = {
            'Face': 52.0,
            'Body': 50.0,
            'Eyes': 224.0,
            'Pants': 48.0,
        }.get(atlas, 52.0)
        gloss = np.full((h, w), default_b, dtype=np.float32)

    # textures_blender/*_OGL_NM.png are OpenGL (+Y up); Nightreign C[AMSN] and
    # rig.tangent_space expect DirectX (-Y down), so flip the green channel back.
    strength = {'Face': 0.85, 'Body': 0.92, 'Eyes': 0.35}.get(atlas, 1.0)
    out = np.empty((h, w, 3), dtype=np.uint8)
    out[..., 0] = np.clip(128.0 + (nm[..., 0] - 128.0) * strength, 0, 255).round().astype(np.uint8)
    out[..., 1] = np.clip(128.0 - (nm[..., 1] - 128.0) * strength, 0, 255).round().astype(np.uint8)
    out[..., 2] = np.clip(gloss, 0, 255).round().astype(np.uint8)
    return Image.fromarray(out, mode='RGB')


def _hair_albedo_and_normal() -> tuple[Image.Image, Image.Image]:
    """Preserve real strand alpha on Hair_Astarion_Color.png with clean edge RGB bleed."""
    rgba = np.asarray(Image.open(TEX_DIR / 'Hair_Astarion_Color.png').convert('RGBA')).copy()
    # Slightly strengthen fine silver strands so mipmaps keep lush curly volume.
    rgba[..., 3] = np.clip(rgba[..., 3].astype(np.float32) * 1.18, 0, 255).round().astype(np.uint8)
    rgba = _extend_rgb(rgba, rgba[..., 3] < 96)
    albedo = Image.fromarray(rgba, mode='RGBA')

    # Soft directional gloss from Hair_Astarion_Color luminance (silver sheen, non-plastic).
    lum = np.asarray(albedo.convert('L'), dtype=np.float32) / 255.0
    gloss = np.clip(78.0 + 44.0 * lum, 68.0, 128.0).round().astype(np.uint8)
    n_arr = np.empty((*lum.shape, 3), dtype=np.uint8)
    n_arr[..., 0] = 128
    n_arr[..., 1] = 128
    n_arr[..., 2] = gloss
    return albedo, Image.fromarray(n_arr, mode='RGB')


def _lace_albedo() -> Image.Image:
    rgba = np.asarray(Image.open(TEX_DIR / 'Armor_Shirt_Lace_BM.png').convert('RGBA')).copy()
    rgba = _extend_rgb(rgba, rgba[..., 3] < 120)
    return Image.fromarray(rgba, mode='RGBA')


def _eyelashes_albedo() -> Image.Image:
    """Tint BG3's white eyelash mask texture to dark espresso charcoal, preserving crisp lash alpha."""
    mask = np.asarray(Image.open(TEX_DIR / 'EYES_LashShadow_MSKskin.png').convert('RGBA'))
    out = np.empty_like(mask)
    out[..., 0] = 20
    out[..., 1] = 15
    out[..., 2] = 15
    out[..., 3] = np.clip(mask[..., 3].astype(np.float32) * 1.45, 0, 255).round().astype(np.uint8)
    return Image.fromarray(out, mode='RGBA')


def _metal_from_pm(pm_path: Path, gain: float = 1.0) -> Image.Image:
    pm = np.asarray(Image.open(pm_path).convert('RGB'), dtype=np.float32)
    out = np.zeros((*pm.shape[:2], 3), dtype=np.uint8)
    out[..., 0] = np.clip(pm[..., 0] * gain, 0, 255).round().astype(np.uint8)
    return Image.fromarray(out, mode='RGB')


def build_maps(output_dir: Path) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    def write(name: str, image: Image.Image, *, color: bool = False, alpha: str = 'opaque', coverage: float | None = None):
        fmt = 'BC7_UNORM_SRGB' if color else 'BC7_UNORM'
        dest = out / f'Astarion_{name}.dds'
        paths.append(convert(image, dest, fmt, alpha=alpha, dx10=True, coverage=coverage))

    write('Metal', Image.new('RGB', (16, 16), (0, 0, 0)))
    write('Gold_M', Image.new('RGB', (16, 16), (225, 0, 0)))

    # Per-texel metallic map for Starter Armor Shirt so ornate gold embroidery glints metallically
    # while red velvet & indigo fabric stay matte dielectric!
    write('Shirt_M', _metal_from_pm(TEX_DIR / 'Armor_Shirt_PM.png', gain=0.95))

    solid_specs = {
        'Face':  ('Head_Skin_Color.png',   'Head_OGL_NM.png',      None),
        'Eyes':  ('Eyes_Astarion_Color.png','Eyes_Iris_OGL_NM.png', None),
        'Mouth': ('Mouth_Interior_BM.png', 'Mouth_Interior_OGL_NM.png', 'Mouth_Interior_PM.png'),
        'Body':  ('Body_Skin_Color.png',   'Body_OGL_NM.png',      None),
        'Shirt': ('Armor_Shirt_Color.png', 'Armor_Shirt_OGL_NM.png', 'Armor_Shirt_PM.png'),
        'Pants': ('Armor_Pants_Color.png', 'Armor_Pants_OGL_NM.png', None),
        'Boots': ('Boots_Leather_Color.png','Boots_Leather_OGL_NM.png', 'Boots_Leather_PM.png'),
    }

    for atlas, (c_fn, n_fn, pm_fn) in solid_specs.items():
        albedo = Image.open(TEX_DIR / c_fn).convert('RGB')
        normal = _normal_with_gloss(
            TEX_DIR / n_fn,
            (TEX_DIR / pm_fn) if pm_fn else None,
            atlas,
            albedo.size,
        )
        assert atlas in FILL
        write(atlas + '_E', fill_map(atlas, albedo), color=True)
        write(atlas + '_D', diffuse_map(atlas, albedo), color=True)
        write(atlas + '_N', normal)

    # Alpha-cutout textures (Hair cards, Lace collar/cuffs, Eyelashes) preserve RGBA & mip coverage
    # calibrated to each material's g_AlphaRef[0] / 255 so distant mips do not bloat or thin out.
    hair_alb, hair_nrm = _hair_albedo_and_normal()
    write('Hair_E', fill_map('Hair', hair_alb), color=True, alpha='opaque')
    write('Hair_D', diffuse_map('Hair', hair_alb), color=True, alpha='keep', coverage=0.20)
    write('Hair_N', hair_nrm)

    lace_alb = _lace_albedo()
    lace_nrm = _normal_with_gloss(None, None, 'Lace', lace_alb.size)
    write('Lace_E', fill_map('Lace', lace_alb), color=True, alpha='opaque')
    write('Lace_D', diffuse_map('Lace', lace_alb), color=True, alpha='keep', coverage=0.29)
    write('Lace_N', lace_nrm)

    lash_alb = _eyelashes_albedo()
    lash_nrm = _normal_with_gloss(None, None, 'Eyelashes', lash_alb.size)
    write('Eyelashes_E', fill_map('Eyelashes', lash_alb), color=True, alpha='opaque')
    write('Eyelashes_D', diffuse_map('Eyelashes', lash_alb), color=True, alpha='keep', coverage=0.28)
    write('Eyelashes_N', lash_nrm)

    return paths
