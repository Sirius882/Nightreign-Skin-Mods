"""Generate Lily's standalone C[AMSN]_Glow .matbin files (workshop/README.md spec)."""

from pathlib import Path
import struct
import zlib


def _key(text: str) -> int:
    return zlib.adler32(text.encode("utf-16-le")) & 0xFFFFFFFF


def _pack_matbin(shader: str, source: str, params, samplers) -> bytes:
    head = 56 + 40 * len(params) + 48 * len(samplers)
    data = bytearray()

    def put(raw: bytes, align: int = 4) -> int:
        while (head + len(data)) % align:
            data.append(0)
        at = head + len(data)
        data.extend(raw)
        return at

    def text(value: str) -> int:
        return put((value + "\0").encode("utf-16-le"), 2)

    header = bytearray(head)
    header[:4] = b"MAB\0"
    source_name = source + ".matxml"
    struct.pack_into(
        "<iqqIii",
        header,
        4,
        2,
        text(shader + ".spx"),
        text(source_name),
        _key(source_name),
        len(params),
        len(samplers),
    )
    fmt = {0: "<?", 4: "<i", 5: "<2i", 8: "<f", 9: "<2f", 10: "<3f", 11: "<4f", 12: "<5f"}
    for i, (name, kind, value) in enumerate(params):
        raw = struct.pack(fmt[kind], *(value if isinstance(value, tuple) else (value,)))
        struct.pack_into("<qqIi", header, 56 + 40 * i, text(name), put(raw), _key(name), kind)
    for i, (name, path) in enumerate(samplers):
        struct.pack_into(
            "<qqIff", header, 56 + 40 * len(params) + 48 * i, text(name), text(path), _key(name), 0.0, 0.0
        )
    return bytes(header + data)


def glow_matbin(
    name: str,
    *,
    color=(1.0, 1.0, 1.0),
    strength: float = 0.8,
    halo=(1.0, 1.0, 1.0, 0.05),
    alpha_ref=(0, 0),
    blood_amount: float = 1.0,
    paint_decal: bool = True,
    cloth: bool = False,
) -> bytes:
    if not 6 <= len(name) <= 96:
        raise ValueError(f"Material name must be 6-96 chars: {name}")
    p = "C_AMSN__Glow_snp_"
    params = [
        ("g_GX_bOverrideCAParam", 0, True),
        ("g_GX_bMeshDecal", 0, False),
        ("g_GX_bEnabledEnvIDWriting", 0, False),
        ("g_GX_PaintDecalSlotNo", 4, 0),
        ("g_GX_bDisableShadowCasting", 0, False),
        ("g_GX_ShadowCullingMode", 4, 0),
        ("g_GX_DisplayableLodLevel", 4, 65535),
        ("g_GX_MaterialID", 4, 0),
        ("g_GX_bDisableDecal", 0, True),
        ("g_GX_bDisableDepthWrite", 0, False),
        ("g_GX_bEnableSSR", 0, False),
        ("g_BlendMode", 4, 0),
        ("g_AlphaRef", 5, tuple(alpha_ref)),
        ("g_DiffuseMapColor", 10, (1.0, 1.0, 1.0)),
        ("g_GlowScale", 11, tuple(halo)),
        ("g_BloodAmount", 8, float(blood_amount)),
        ("GXFT_PaintDecal_Mat", 0, bool(paint_decal)),
        ("GXFT_ValidWet", 0, True),
        ("GXFT_ClothMatching", 0, True),
        ("GXFT_Emissive", 0, True),
        (p + "0_color_0", 12, (1.0, 1.0, 1.0, 1.0, 1.0)),
        (p + "0_color_1", 12, (*map(float, color), 1.0, 1.0)),
        (p + "0_float_0", 8, 0.0),
        (p + "0_float_1", 8, float(strength)),
        ("group_1_CommonUV-UVParam", 9, (1.0, 1.0)),
        ("g_GX_CameraFadeParamId", 4, 0),
    ]
    samplers = [
        (p + channel, f"{name}_{suffix}.tif")
        for channel, suffix in (
            ("Texture2D_2_AlbedoMap_0", "a"),
            ("Texture2D_0_MetallicMap_0", "m"),
            ("Texture2D_7_NormalMap_4", "n"),
            ("Texture2D_1_EmissiveMap", "e"),
        )
    ]
    return _pack_matbin("C[AMSN]_Glow" + ("_cloth" if cloth else ""), name, params, samplers)


def write_lily_materials(output_dir: Path) -> list[Path]:
    """Write Lily's two standalone C[AMSN]_Glow.spx materials."""
    if __package__:
        from .lighting import FILL_FLOAT_1, FILL_GLOW_SCALE, HAIR_FLOAT_1, HAIR_GLOW_SCALE, HAIR_MATERIAL, MATERIAL
    else:
        from lighting import FILL_FLOAT_1, FILL_GLOW_SCALE, HAIR_FLOAT_1, HAIR_GLOW_SCALE, HAIR_MATERIAL, MATERIAL
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = (
        (Path(MATERIAL).stem, FILL_FLOAT_1, FILL_GLOW_SCALE),
        (Path(HAIR_MATERIAL).stem, HAIR_FLOAT_1, HAIR_GLOW_SCALE),
    )
    paths = []
    for stem, strength, halo in specs:
        target = out / f"{stem}.matbin"
        target.write_bytes(glow_matbin(stem, color=(1.0, 1.0, 1.0), strength=strength, halo=halo))
        paths.append(target)
    return paths
