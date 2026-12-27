"""Standalone C[AMSN]_Glow.spx materials & lighting coefficients for Peach Ice."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

from matbin import glow_matbin

MATERIAL = 'Peach_Fill_Glow.matxml'
FILL_FLOAT_1 = 0.8
FILL_GLOW_SCALE = (1.0, 1.0, 1.0, 0.05)
GAIN = np.full(3, 15.0 * FILL_FLOAT_1, np.float32)

HAIR = ('Bangs', 'Hair')
HAIR_MATERIAL = 'Peach_Hair_Glow.matxml'
HAIR_FLOAT_1 = 0.10
HAIR_GLOW_SCALE = (1.0, 1.0, 1.0, 0.50)
HAIR_GAIN = np.full(3, 15.0 * HAIR_FLOAT_1, np.float32)

# Unchanged stock shader only for pure-black Star decal.
UNCHANGED = ['Star']
METAL_ATLASES = ['UpMetal', 'DownMetal']

# Calibrated from Lily's Roundtable measurements:
# keep anime peach-skin warm & luminous, sheer pink-white pleats bright without blowing out,
# charcoal-brown hair lifted gently with pink tips sparkling cleanly.
FILL = {
    'Face':      1.02,
    'Eye':       1.28,
    'EyeHi':     1.55,
    'Bangs':     1.34,
    'Hair':      1.34,
    'Up':        1.04,
    'UpMetal':   0.92,
    'Cloth':     1.02,
    'SkirtBow':  1.04,
    'Hat':       1.00,
    'ArmRing':   1.02,
    'Down':      1.04,
    'DownMetal': 0.92,
    'LegRing':   1.02,
    'Shoes':     1.04,
}
# Retain subtle sun/lamp directionality and shadows.
DIFFUSE = {
    'Face':      0.16,
    'Eye':       0.12,
    'EyeHi':     0.10,
    'Bangs':     0.20,
    'Hair':      0.21,
    'Up':        0.22,
    'UpMetal':   0.46,
    'Cloth':     0.24,
    'SkirtBow':  0.22,
    'Hat':       0.24,
    'ArmRing':   0.25,
    'Down':      0.19,
    'DownMetal': 0.46,
    'LegRing':   0.25,
    'Shoes':     0.19,
}
# Gently warm skin highlights (not white fabric/pink gingham).
SKIN_TINT = np.array([1.08, 0.94, 0.91], np.float32)
# Soft lift for dark charcoal hair folds so strands stay legible in Roundtable shadow.
SHADOW_LIFT = {
    'Bangs': 0.72,
    'Hair':  0.80,
    'Up':    0.20,
    'Down':  0.20,
    'Shoes': 0.20,
    'Cloth': 0.15,
}

# Tinted anime contours harmonized with charcoal-brown hair & peach-pink outfit.
INK = {
    'InkFace':     (122, 74, 78),
    'InkBangs':    (46, 36, 44),
    'InkHair':     (44, 34, 42),
    'InkUp':       (86, 52, 62),
    'InkCloth':    (112, 68, 82),
    'InkSkirtBow': (98, 44, 58),
    'InkHat':      (94, 62, 72),
    'InkDown':     (100, 56, 68),
    'InkShoes':    (100, 56, 68),
}
FILL.update({k: 1.02 for k in INK})
DIFFUSE.update({k: 0.15 for k in INK})


def linear(codes):
    s = np.asarray(codes, np.float32) / 255.0
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def srgb(rgb):
    v = np.clip(rgb, 0.0, 1.0)
    return np.rint(255.0 * np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1.0 / 2.4) - 0.055)).astype(np.uint8)


def fill_map(name, image):
    rgb = linear(image.convert('RGB'))
    if name in ('Face', 'Up', 'Down', 'Shoes'):
        # Apply skin tint selectively to peach-skin hues, protecting white/grey/pink gingham cloth.
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        sat = r - b
        warm_skin = np.clip((sat - 0.025) / 0.09, 0.0, 1.0) * np.clip((g - 0.30) / 0.35, 0.0, 1.0)
        # Exclude saturated magenta/pink ribbons where R is much larger than G.
        not_pink = 1.0 - np.clip((r - g - 0.12) / 0.15, 0.0, 1.0)
        mask = (warm_skin * not_pink)[..., None]
        rgb *= 1.0 + mask * (SKIN_TINT - 1.0)
    if name in SHADOW_LIFT:
        peak = rgb.max(axis=2, keepdims=True)
        rgb *= 1.0 + SHADOW_LIFT[name] / (1.0 + (peak / 0.075) ** 1.7)
    if name in HAIR:
        rgb *= FILL[name] / HAIR_GAIN
        rgb /= np.maximum(1.0, rgb.max(axis=2, keepdims=True))
        return Image.fromarray(srgb(rgb))
    if name == 'EyeHi':
        # Pure bright catchlight without blooming the whole face.
        return Image.fromarray(srgb(np.clip(rgb * (FILL[name] / GAIN), 0.0, 1.0)))
    return Image.fromarray(srgb(rgb * (FILL[name] / GAIN)))


def diffuse_map(name, image):
    rgb = linear(image.convert('RGB'))
    return Image.fromarray(srgb(rgb * DIFFUSE[name]))


def fabric_response(name, image, normal):
    n = np.asarray(normal, np.float32).copy()
    luma = np.asarray(image.convert('L'), np.float32) / 255.0
    if name in ('Bangs', 'Hair'):
        n[..., 2] = np.clip(92 + (n[..., 2] - 120) * 0.50, 72, 128)
    elif name == 'Cloth':
        # Soft matte-silky pleated chiffon — avoid plastic specular lines!
        n[..., :2] = 128 + (n[..., :2] - 128) * 0.48
        n[..., 2] = np.clip(28 + 20 * luma, 22, 52)
    elif name in ('SkirtBow', 'Hat', 'Up', 'Down', 'Shoes', 'ArmRing', 'LegRing'):
        n[..., :2] = 128 + (n[..., :2] - 128) * 0.55
        n[..., 2] = np.clip(44 + 26 * luma, 34, 78)
    elif name in ('UpMetal', 'DownMetal'):
        n[..., 2] = np.clip(165 + 32 * luma, 150, 204)
    return Image.fromarray(n.round().clip(0, 255).astype(np.uint8))


def write_materials(output_dir: Path) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = (
        (Path(MATERIAL).stem, FILL_FLOAT_1, FILL_GLOW_SCALE),
        (Path(HAIR_MATERIAL).stem, HAIR_FLOAT_1, HAIR_GLOW_SCALE),
    )
    paths = []
    for stem, strength, halo in specs:
        target = out / f'{stem}.matbin'
        target.write_bytes(glow_matbin(stem, color=(1.0, 1.0, 1.0), strength=strength, halo=halo))
        paths.append(target)
    return paths


def settings():
    return dict(
        material=MATERIAL,
        shader='C[AMSN]_Glow.spx',
        revision=1,
        linearFill=FILL,
        linearDiffuse=DIFFUSE,
        darkFabricLift=SHADOW_LIFT,
        ink=INK,
        samplerGain=GAIN.tolist(),
        unchanged=UNCHANGED,
        metalAtlases=METAL_ATLASES,
        skinTint=SKIN_TINT.tolist(),
        hairSamplerGain=HAIR_GAIN.tolist(),
        overrides={k: HAIR_MATERIAL for k in HAIR},
        customMaterials=[MATERIAL.replace('.matxml', '.matbin'), HAIR_MATERIAL.replace('.matxml', '.matbin')],
        fillGlowScale=list(FILL_GLOW_SCALE),
        hairGlowScale=list(HAIR_GLOW_SCALE),
    )


def spec_json(model_id: str) -> dict:
    return dict(
        prefix='Peach',
        carrier='PeachMeshCarrier',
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
        clothParts=['bd', 'hd'],
    )


def verify_materials(folder: Path, model_id, expected, mtd_map=None):
    rows = [
        entry
        for part in ('bd', 'am', 'hd', 'lg')
        for entry in json.loads((folder / f'{part}_m_{model_id}.materials.json').read_text('utf8'))
    ]
    names = set(expected['linearFill'])
    expected_names = sorted('Peach_' + n for n in names.union(expected['unchanged']))
    got_names = sorted(e['Name'] for e in rows)
    if got_names != expected_names:
        raise ValueError(f'Unexpected Peach material set: {got_names} vs {expected_names}')
    remap = {k.lower(): v for k, v in (mtd_map or {}).items()}
    for entry in rows:
        nm = entry['Name']
        short = nm[6:]
        lit = short in names
        shader = expected['material'] if lit else 'C[AMSN].matxml'
        shader = expected.get('overrides', {}).get(short, shader)
        shader = remap.get(shader.lower(), shader)
        if entry['MTD'].lower() != shader.lower():
            raise ValueError(f'Unexpected material on {nm}: {entry["MTD"]} != {shader}')
        if lit and entry['maps'].get('C_AMSN__Glow_snp_Texture2D_1_EmissiveMap') != nm + '_E':
            raise ValueError(f'Missing fill on {nm}')
    (folder / 'peach-lighting.json').write_text(json.dumps(expected, indent=2), encoding='utf8')
    return len(names)
