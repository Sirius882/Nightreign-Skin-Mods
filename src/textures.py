"""Encode PMX textures and generated maps as 2D DDS textures using DirectXTex."""

from pathlib import Path
from struct import unpack_from
import subprocess
import tempfile
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TEXCONV = ROOT / "tools/tex/texconv.exe"

# DXGI value, compressed bytes per 4x4 block, optional legacy FourCC
FORMATS = {
    "BC1_UNORM": (71, 8, b"DXT1"),
    "BC1_UNORM_SRGB": (72, 8, None),
    "BC2_UNORM": (74, 16, b"DXT3"),
    "BC2_UNORM_SRGB": (75, 16, None),
    "BC3_UNORM": (77, 16, b"DXT5"),
    "BC3_UNORM_SRGB": (78, 16, None),
    "BC4_UNORM": (80, 8, b"ATI1"),
    "BC5_UNORM": (83, 16, b"ATI2"),
    "BC7_UNORM": (98, 16, None),
    "BC7_UNORM_SRGB": (99, 16, None),
}


def _image(source, mode):
    if isinstance(source, Image.Image):
        return source.convert(mode)
    with Image.open(source) as image:
        return image.convert(mode)


def lily_albedo(model, index):
    """Bake the three coincident highlight layers of Lily 1.05 into their bases.

    Skip the overlapping PMX meshes 2, 22 and 24 during export. Indices 0,
    1 and 3 share the same eye atlas. The eye highlight mask is transparent
    at the UVs of 0 and 3, so these meshes can use the same exported texture.
    """
    if index in (0, 3):
        index = 1
    material = model.materials[index]
    base = _image(material.texture, "RGBA")
    if index in (1, 21, 23):
        overlay = model.materials[index + 1]
        if overlay.count != material.count or overlay.name not in (
            "eye hi2", "MI_Bangs1+", "MI_Hair1+"
        ):
            raise ValueError(f"Lily highlight layers changed at material {index}")
        base.alpha_composite(_image(overlay.texture, "RGBA"))
    return base


def _verify(path, size, fmt, mips):
    """Reject truncated mips, unexpected colour spaces and stale output."""
    with path.open("rb") as f:
        header = f.read(148)
    width, height = size
    dxgi, block, legacy = FORMATS[fmt]
    count = mips or max(width, height).bit_length()
    if (header[:4] != b"DDS " or len(header) < 128
            or unpack_from("<II", header, 12) != (height, width)
            or unpack_from("<I", header, 28)[0] != count):
        raise ValueError(f"Invalid DDS dimensions or mip count for {path}")
    fourcc = header[84:88]
    if fourcc == b"DX10":
        if len(header) < 148 or unpack_from("<II", header, 128) != (dxgi, 3):
            raise ValueError(f"Incorrect DX10 format for {fmt}")
        expected = 148
    elif fourcc == legacy or (dxgi, fourcc) in ((80, b"BC4U"), (83, b"BC5U")):
        expected = 128
    else:
        raise ValueError(f"Unexpected DDS format {fourcc!r} for {fmt}")
    for _ in range(count):
        expected += ((width + 3) // 4) * ((height + 3) // 4) * block
        width, height = max(1, width // 2), max(1, height // 2)
    if path.stat().st_size != expected:
        raise ValueError(f"Incorrect DDS size for {path}, expected {expected} bytes")


def _opaque_bc7(path):
    """Prevent 254-alpha texels in opaque BC7 blocks, including every mip.

    DirectXTex sometimes rounds alpha down in modes 6 and 7 because an
    endpoint's low bit is shared with RGB. Set the corresponding P-bits to 1
    for exact opacity. RGB changes by at most a single quantization step.
    https://learn.microsoft.com/windows/win32/direct3d11/bc7-format-mode-reference
    """
    raw = bytearray(path.read_bytes())
    blocks = np.frombuffer(raw, dtype=np.uint8, offset=148).reshape(-1, 16)
    mode6 = (blocks[:, 0] & 127) == 64
    mode7 = blocks[:, 0] == 128
    # Mode 6 stores its shared bits at 63 and 64. Mode 7 uses 94–97.
    blocks[mode6, 7] |= 128
    blocks[mode6, 8] |= 1
    blocks[mode7, 11] |= 192
    blocks[mode7, 12] |= 3
    path.write_bytes(raw)


def convert(source, dest, fmt="BC7_UNORM_SRGB", *, max_size=None,
            alpha="keep", mips=0, dx10=False, coverage=None, separate_alpha=False):
    """Return the destination path after validating a DDS texture.

    source can be a path or a Pillow image. alpha can be 'keep', 'opaque',
    a grayscale mask path or a Pillow mask. mips=0 creates a complete chain.
    Use coverage=0.5 for cutouts that should survive at lower detail levels.
    """
    fmt = fmt.upper()
    if fmt not in FORMATS:
        raise ValueError(f"Unsupported DDS format {fmt!r}")
    if not TEXCONV.is_file():
        raise FileNotFoundError(f"Missing {TEXCONV} (see tools/tex/README.md)")
    image = _image(source, "RGBA")
    if alpha == "opaque":
        image.putalpha(255)
    elif alpha != "keep":
        mask = _image(alpha, "L")
        if mask.size != image.size:
            raise ValueError(f"Mask size {mask.size} differs from colour map {image.size}")
        image.putalpha(mask)
    if max_size is not None and max_size < 4:
        raise ValueError("max_size must be at least 4")
    factor = min(1.0, max_size / max(image.size)) if max_size else 1.0
    # Direct3D requires block-aligned top levels. Preserve the UV layout.
    size = tuple(max(4, round(n * factor / 4) * 4) for n in image.size)
    if not 0 <= mips <= max(size).bit_length():
        raise ValueError(f"Invalid mip count {mips} for {size}")
    dest = Path(dest)
    if dest.suffix.lower() != ".dds":
        raise ValueError("Destination must be a .dds path")
    scratch = ROOT / "temp/tex"
    scratch.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=scratch) as work:
        tmp = Path(work)
        # Explicit sRGB handling avoids gamma changes from a source PNG profile.
        image.info.clear()
        image.save(tmp / "map.png", compress_level=1)
        args = [str(TEXCONV), "-nologo", "--ignore-srgb", "-f", fmt,
                "-m", str(mips), "-w", str(size[0]), "-h", str(size[1])]
        if fmt.endswith("_SRGB"):
            args.append("-srgb")
        if dx10:
            args.append("-dx10")
        if separate_alpha:
            args.append("-sepalpha")
        if coverage is not None:
            args.extend(["--keep-coverage", str(coverage)])
        run = subprocess.run(args + ["map.png"], cwd=tmp, capture_output=True,
                             text=True, errors="replace", timeout=180)
        dds = tmp / "map.dds"
        if run.returncode or not dds.is_file():
            raise RuntimeError(f"texconv failed for {dest}: {run.stdout} {run.stderr}")
        _verify(dds, size, fmt, mips)
        if alpha == "opaque" and fmt.startswith("BC7_"):
            _opaque_bc7(dds)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dds.replace(dest)
    return dest
