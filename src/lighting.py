"""Lily dynamic materials. All lighting coefficients refer to linear RGB."""

from PIL import Image
import json
import numpy as np


# Standalone C[AMSN]_Glow.spx materials shipped in material/ alongside parts/.
# The pixel shader multiplies E by 15 * float_1 * color_1 before exposure.
# Lily_Fill_Glow matches the prior stock C[c4911]_FaceBody_Fever parameters
# (neutral white, float_1=0.8, glow scale W=0.05) without depending on it.
# Lily_Hair_Glow keeps the soft hair halo (W=0.6) while switching color_1 to
# neutral white and float_1=0.10 (GAIN=1.50), eliminating the 11.8%-16.7%
# emissive clipping caused by borrowing C[c4670]_Horn_em's cyan tint.
MATERIAL = "Lily_Fill_Glow.matxml"
FILL_FLOAT_1 = 0.8
FILL_GLOW_SCALE = (1.0, 1.0, 1.0, 0.05)
GAIN = np.full(3, 15 * FILL_FLOAT_1, np.float32)
HAIR = ("Bangs", "Hair", "Braid")
HAIR_MATERIAL = "Lily_Hair_Glow.matxml"
HAIR_FLOAT_1 = 0.10
HAIR_GLOW_SCALE = (1.0, 1.0, 1.0, 0.6)
HAIR_GAIN = np.full(3, 15 * HAIR_FLOAT_1, np.float32)

# Proportion of the painted color to add in shadow, before exposure. No
# additive gray pedestal: true black details (e.g. lashes) must stay black.
# The Star mesh is entirely black and keeps its original three-map shader.
# 18:54 comparison: cheek relative luminance .197 vs .551, leg .110
# vs .520. Down includes exposed skin, white lace and footwear.
FILL = dict(Face=1.04, Eye=1.28, Bangs=1.32, Hair=1.32, Braid=1.28, Up=1.10,
            Cloth=1.04, Veil=1.14, Down=1.07, Shoes=1.07, Gold=.86, Liquid=1.0)
SKIN = np.array([1.12, .925, .875], np.float32)
SHADOW_LIFT = dict(Cloth=1.55, Veil=1.35, Up=.65, Down=.45, Shoes=.45, Gold=.35)
# Leave a little directionality for the sun and lamps. Specular highlights
# and cast shadows remain separate from the painted self-light layer.
DIFFUSE = dict(Face=.16, Eye=.13, Bangs=.19, Hair=.20, Braid=.22, Up=.24,
               Cloth=.25, Veil=.23, Down=.18, Shoes=.18, Gold=.49, Liquid=.33)

# Tinted contours keep the pale skin and lavender hair separate from the
# black fabric. No baked outline on the texture islands or moving eyelids.
INK = dict(InkFace=(114,66,73), InkBangs=(72,49,88), InkHair=(69,46,85),
           InkUp=(66,46,60), InkBraid=(74,51,81), InkCloth=(29,21,36),
           InkDown=(90,54,65), InkShoes=(60,48,62), InkVeil=(38,26,48))
FILL.update({key:1.03 for key in INK})
DIFFUSE.update({key:.15 for key in INK})

# Companion lg-only stocking feet slot (7904) kept out of 7900's material table
# so 7900 strictly verifies without StockingFoot/InkStockingFoot.
FEET_INK = dict(InkStockingFoot=(90, 54, 65))
FEET_FILL = dict(StockingFoot=1.07, InkStockingFoot=1.03)
FEET_SHADOW_LIFT = dict(StockingFoot=.45)
FEET_DIFFUSE = dict(StockingFoot=.18, InkStockingFoot=.15)
_ALL_FILL = {**FILL, **FEET_FILL}
_ALL_SHADOW_LIFT = {**SHADOW_LIFT, **FEET_SHADOW_LIFT}
_ALL_DIFFUSE = {**DIFFUSE, **FEET_DIFFUSE}


def linear(codes):
    s = np.asarray(codes, np.float32) / 255
    return np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)


def srgb(rgb):
    v = np.clip(rgb, 0, 1)
    return np.rint(255 * np.where(v <= .0031308, 12.92*v,
                                  1.055*v**(1/2.4) - .055)).astype(np.uint8)


def fill_map(name, image):
    rgb = linear(image.convert("RGB"))
    if name in ("Face","Down","StockingFoot","Shoes"):
        # Restrict warmth to the skin. White lace and boots share Down.
        mask = np.clip((rgb[...,0]-rgb[...,2])/.078,0,1)[...,None]
        rgb *= 1 + mask*(SKIN-1)
    if name in _ALL_SHADOW_LIFT:
        # Fade the extra lift out before midtones. Use one multiplier per
        # texel so dark violet folds retain the painted hue.
        peak = rgb.max(axis=2, keepdims=True)
        rgb *= 1 + _ALL_SHADOW_LIFT[name] / (1 + (peak / .068)**1.65)
    if name in HAIR:
        rgb *= _ALL_FILL[name] / HAIR_GAIN
        # Preserve the hue of highlights when one channel reaches full scale.
        rgb /= np.maximum(1.,rgb.max(axis=2,keepdims=True))
        return Image.fromarray(srgb(rgb))
    return Image.fromarray(srgb(rgb * (_ALL_FILL[name] / GAIN)))


def diffuse_map(name, image):
    rgb = linear(image.convert("RGB"))
    return Image.fromarray(srgb(rgb * _ALL_DIFFUSE[name]))


def fabric_response(name, image, normal):
    if name not in ("Cloth", "Veil", "Down", "StockingFoot", "Shoes", "Bangs", "Hair"):
        return normal
    n = np.asarray(normal, np.float32).copy()
    # N.xy stores tangent offsets. N.b is smoothness, not normal Z.
    if name in ("Hair", "Bangs"):
        n[..., 2] = np.clip(103 + (n[..., 2] - 133)*.54, 90, 137)
    else:
        n[..., :2] = 128 + (n[..., :2]-128) * {
            "Cloth": .67, "Veil": .50, "Down": .58, "StockingFoot": .58, "Shoes": .58}[name]
        luma = np.asarray(image.convert("L"), np.float32)/255
        if name == "Veil":
            n[..., 2] = 69 + 26*luma
        elif name == "Cloth":
            n[..., 2] = 71 + 24*luma
        else:
            n[..., 2] = 90 - 29*luma
    return Image.fromarray(n.round().clip(0, 255).astype(np.uint8))


def settings():
    if __package__:
        from .veil_fabric import PARAMS
    else:
        from veil_fabric import PARAMS
    return dict(material=MATERIAL, shader="C[AMSN]_Glow.spx",
                revision=5, veilFabric=PARAMS, linearFill=FILL, linearDiffuse=DIFFUSE, darkFabricLift=SHADOW_LIFT, ink=INK,
                samplerGain=GAIN.tolist(), unchanged=["Star"], skinTint=SKIN.tolist(),
                hairSamplerGain=HAIR_GAIN.tolist(), overrides={key:HAIR_MATERIAL for key in HAIR},
                customMaterials=[MATERIAL.replace(".matxml", ".matbin"), HAIR_MATERIAL.replace(".matxml", ".matbin")],
                fillGlowScale=list(FILL_GLOW_SCALE), hairGlowScale=list(HAIR_GLOW_SCALE))


def verify_materials(folder, model, expected, mtd_map=None):
    """Validate the actual four FLVER material tables, including the dark Star."""
    rows = [entry for part in ("bd", "am", "hd", "lg")
            for entry in json.loads((folder / f"{part}_m_{model}.materials.json").read_text("utf8"))]
    names = set(expected["linearFill"])
    if sorted(e["Name"] for e in rows) != sorted("Lily_"+n for n in names.union(expected["unchanged"])):
        raise ValueError("Unexpected Lily material set")
    remap = {k.lower(): v for k, v in (mtd_map or {}).items()}
    for entry in rows:
        name = entry["Name"]
        lit = name[5:] in names
        shader = expected["material"] if lit else "C[AMSN].matxml"
        shader = expected.get("overrides",{}).get(name[5:],shader)
        shader = remap.get(shader.lower(), shader)
        if entry["MTD"].lower() != shader.lower():
            raise ValueError(f"Unexpected material on {name}: {entry['MTD']} != {shader}")
        if lit and entry["maps"].get("C_AMSN__Glow_snp_Texture2D_1_EmissiveMap") != name+"_E":
            raise ValueError(f"Missing fill on {name}")
    # Offline previews reconstruct the source palette from reduced albedo.
    (folder / "lily-lighting.json").write_text(json.dumps(expected, indent=2), encoding="utf8")
    return len(names)
