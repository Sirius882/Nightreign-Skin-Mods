"""Standalone realistic C[AMSN]_Glow.spx materials & lighting coefficients for Astarion."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

from matbin import glow_matbin

# Three standalone C[AMSN]_Glow.spx materials:
# 1) Fill: opaque PBR surfaces (skin, eyes, mouth, velvet/leather armor, pants, boots).
# 2) Hair: alpha-cutout curly silver hair cards (g_AlphaRef = [48, 84]).
# 3) Cutout: alpha-cutout intricate lace collar/cuffs & delicate eyelashes (g_AlphaRef = [72, 96]).
MATERIAL = 'Astarion_Fill_Glow.matxml'
FILL_FLOAT_1 = 0.8
FILL_GLOW_SCALE = (1.0, 1.0, 1.0, 0.02)
GAIN = np.full(3, 15.0 * FILL_FLOAT_1, np.float32)

HAIR = ('Hair',)
HAIR_MATERIAL = 'Astarion_Hair_Glow.matxml'
HAIR_FLOAT_1 = 0.14
HAIR_GLOW_SCALE = (1.0, 1.0, 1.0, 0.04)
HAIR_ALPHA_REF = (48, 84)
HAIR_GAIN = np.full(3, 15.0 * HAIR_FLOAT_1, np.float32)

CUTOUT = ('Lace', 'Eyelashes')
CUTOUT_MATERIAL = 'Astarion_Cutout_Glow.matxml'
CUTOUT_FLOAT_1 = 0.8
CUTOUT_GLOW_SCALE = (1.0, 1.0, 1.0, 0.02)
CUTOUT_ALPHA_REF = (72, 96)
CUTOUT_GAIN = np.full(3, 15.0 * CUTOUT_FLOAT_1, np.float32)

UNCHANGED: list[str] = []
METAL_ATLASES: list[str] = []

# Realistic PBR calibration: keep ~65-85% true Nightreign directional lighting, shadows &
# specular glints, with only a subtle ambient shadow lift so dark indigo leather and pale
# vampire skin remain readable inside Roundtable Hold & Limveld night.
DIFFUSE = {
    'Face':      0.72,
    'Eyes':      0.56,
    'Mouth':     0.72,
    'Eyelashes': 0.82,
    'Hair':      0.68,
    'Body':      0.72,
    'Shirt':     0.80,
    'Lace':      0.74,
    'Pants':     0.78,
    'Boots':     0.80,
}

FILL = {
    'Face':      0.24,
    'Eyes':      0.42,   # subtle ruby-crimson vampire iris catchlight in shadow
    'Mouth':     0.18,
    'Eyelashes': 0.06,
    'Hair':      0.26,
    'Body':      0.24,
    'Shirt':     0.16,   # low fill keeps antique gold embroidery metallic & deep burgundy rich
    'Lace':      0.22,
    'Pants':     0.16,
    'Boots':     0.14,
}


def linear(codes):
    s = np.asarray(codes, np.float32) / 255.0
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def srgb(rgb):
    v = np.clip(rgb, 0.0, 1.0)
    return np.rint(255.0 * np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1.0 / 2.4) - 0.055)).astype(np.uint8)


def fill_map(name: str, image: Image.Image) -> Image.Image:
    rgb = linear(image.convert('RGB'))
    gain = HAIR_GAIN if name in HAIR else (CUTOUT_GAIN if name in CUTOUT else GAIN)
    rgb *= FILL[name] / gain
    rgb /= np.maximum(1.0, rgb.max(axis=2, keepdims=True))
    return Image.fromarray(srgb(rgb))


def diffuse_map(name: str, image: Image.Image) -> Image.Image:
    rgba = image.convert('RGBA')
    arr = np.asarray(rgba)
    rgb = srgb(linear(arr[..., :3]) * DIFFUSE[name])
    out = np.concatenate([rgb, arr[..., 3:4]], axis=-1)
    return Image.fromarray(out, mode='RGBA')


def write_materials(output_dir: Path) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = (
        (Path(MATERIAL).stem, FILL_FLOAT_1, FILL_GLOW_SCALE, (0, 0), 1.0),
        (Path(HAIR_MATERIAL).stem, HAIR_FLOAT_1, HAIR_GLOW_SCALE, HAIR_ALPHA_REF, 0.45),
        (Path(CUTOUT_MATERIAL).stem, CUTOUT_FLOAT_1, CUTOUT_GLOW_SCALE, CUTOUT_ALPHA_REF, 0.35),
    )
    paths = []
    for stem, strength, halo, aref, blood in specs:
        target = out / f'{stem}.matbin'
        target.write_bytes(glow_matbin(
            stem,
            color=(1.0, 1.0, 1.0),
            strength=strength,
            halo=halo,
            alpha_ref=aref,
            blood_amount=blood,
        ))
        paths.append(target)
    return paths


def settings() -> dict:
    overrides = {k: HAIR_MATERIAL for k in HAIR}
    overrides.update({k: CUTOUT_MATERIAL for k in CUTOUT})
    return dict(
        material=MATERIAL,
        shader='C[AMSN]_Glow.spx',
        revision=1,
        linearFill=FILL,
        linearDiffuse=DIFFUSE,
        samplerGain=GAIN.tolist(),
        hairSamplerGain=HAIR_GAIN.tolist(),
        cutoutSamplerGain=CUTOUT_GAIN.tolist(),
        unchanged=UNCHANGED,
        metalAtlases=METAL_ATLASES,
        overrides=overrides,
        customMaterials=[
            MATERIAL.replace('.matxml', '.matbin'),
            HAIR_MATERIAL.replace('.matxml', '.matbin'),
            CUTOUT_MATERIAL.replace('.matxml', '.matbin'),
        ],
        fillGlowScale=list(FILL_GLOW_SCALE),
        hairGlowScale=list(HAIR_GLOW_SCALE),
        cutoutGlowScale=list(CUTOUT_GLOW_SCALE),
        hairAlphaRef=list(HAIR_ALPHA_REF),
        cutoutAlphaRef=list(CUTOUT_ALPHA_REF),
    )


def spec_json(model_id: int | str) -> dict:
    return dict(
        prefix='Astarion',
        carrier='AstarionMeshCarrier',
        model=str(model_id),
        fillMaterial=MATERIAL,
        hairMaterial=HAIR_MATERIAL,
        fillStrength=FILL_FLOAT_1,
        fillHalo=list(FILL_GLOW_SCALE),
        hairStrength=HAIR_FLOAT_1,
        hairHalo=list(HAIR_GLOW_SCALE),
        hairAtlases=list(HAIR),
        unchangedAtlases=list(UNCHANGED),
        metalAtlases=list(METAL_ATLASES),
        clothParts=['bd'],
        cutoutMaterial=CUTOUT_MATERIAL,
        cutoutStrength=CUTOUT_FLOAT_1,
        cutoutHalo=list(CUTOUT_GLOW_SCALE),
        cutoutAtlases=list(CUTOUT),
        hairAlphaRef=list(HAIR_ALPHA_REF),
        cutoutAlphaRef=list(CUTOUT_ALPHA_REF),
    )


def verify_materials(folder: Path, model_id, expected: dict, mtd_map=None) -> int:
    rows = [
        entry
        for part in ('bd', 'am', 'hd', 'lg')
        for entry in json.loads((folder / f'{part}_m_{model_id}.materials.json').read_text('utf8'))
    ]
    names = set(expected['linearFill'])
    expected_names = sorted('Astarion_' + n for n in names.union(expected['unchanged']))
    got_names = sorted(e['Name'] for e in rows)
    if got_names != expected_names:
        raise ValueError(f'Unexpected Astarion material set: {got_names} vs {expected_names}')
    remap = {k.lower(): v for k, v in (mtd_map or {}).items()}
    for entry in rows:
        nm = entry['Name']
        short = nm[len('Astarion_'):]
        shader = expected.get('overrides', {}).get(short, expected['material'])
        shader = remap.get(shader.lower(), shader)
        if entry['MTD'].lower() != shader.lower():
            raise ValueError(f'Unexpected material on {nm}: {entry["MTD"]} != {shader}')
        if entry['maps'].get('C_AMSN__Glow_snp_Texture2D_1_EmissiveMap') != nm + '_E':
            raise ValueError(f'Missing fill map on {nm}')
    (folder / 'astarion-lighting.json').write_text(json.dumps(expected, indent=2), encoding='utf8')
    return len(names)
