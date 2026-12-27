"""Configuration and constants for the Peach Ice (蜜桃冰 / 千咲) skin mod."""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
TEMP = ROOT / 'temp'
WORK = TEMP / 'peach'
ART = TEMP / 'dynamic/artifacts'
GEO = WORK / 'geo'
CHECK = WORK / 'decoded'
DEST = ROOT / 'dist/peach'
SKIN_DIR = DEST / '蜜桃冰'
EXPORT = SKIN_DIR / 'parts'

NATIVE = Path(r'E:\NRChimi\Launcher\App\Data\Runtime\Native')
POSE = NATIVE / 'SponsorPose/pose-retarget'
USERSKINS = NATIVE.parents[1] / 'Skins/_user'
BASE = Path(r'E:\NRChimi\Launcher\App\Data\Mods\d1874da9dbf5d910c45c906665239c00\payload\mod\parts')
SMITH = Path(r'F:\smithboxCLI\Smithbox\Smithbox.Release\Output')
SDK = next(
    (p for p in (
        Path(r'F:\smithboxCLI\.cache\sdk\dotnet10\dotnet.exe'),
        ROOT / 'tools/dotnet10/dotnet.exe',
        Path(r'D:\Backup\smithboxCLI\.cache\sdk\dotnet10\dotnet.exe'),
    ) if p.is_file()),
    Path(shutil.which('dotnet') or 'dotnet'),
)
PARTS = ART / 'bin/Parts/debug/Parts.dll'
HAVOK = ART / 'bin/Havok/debug/Havok.dll'

MODEL = ROOT / 'model_materials/蜜桃冰/千咲.pmx'
TEX_DIR = MODEL.parent / 'textures'

SOURCE_ID = 5051
SLOT = 7901
PREFIX = 'Peach'
CARRIER = 'PeachMeshCarrier'
FACE_TAG = 'peach'
PROFILE_NAME = f'Peach-{SLOT}'
SKIN_NAME = '蜜桃冰'
CREDIT = '鸣潮 / 白泽'

# Head bone (17.8987) * 0.0870 = 1.5572 m, matching base.json Head (1.5565 m).
# Foot sole (0.0335) * 0.0870 = 0.0029 m (shifted cleanly to floor in rig fit).
SCALE = 0.0870

SKIN_META = {
    'name': SKIN_NAME,
    'parts': {
        'hd': {'name': '樱花纱裙与蝶结', 'removable': False},
        'bd': {'name': '面容长发与身体'},
        'am': {'name': '发饰礼帽与星环', 'removable': False},
        'lg': {'name': '凉鞋', 'removable': True},
    },
}

# Resolve the missing Down_D.png reference to the identical Down_Cloth.png without
# altering user files under model_materials/.
TEX_ALIAS = {
    'Down_D.png': TEX_DIR / 'Down_Cloth.png',
}

# Exported groups: (part, atlas, pmx_material_indices)
# Intentionally excluded:
#   1  Face+   (semi-transparent blush decal, medA=19, incompatible with opaque shader)
#   12 Eye_+   (upper-eyelid multiply shadow layer, opaque grey-beige if unblended)
#   43 Facial  (hidden anime stickers inside the head)
# Note: Face/Eye/EyeHi stay at bd indices 0..2 so peach-morph.bin streams [0, 6, 12]
# remain unchanged. Lower body, bare feet (with bridged ankles), toenails, shorts, and
# the detached ankle ring live in bd; lg contains ONLY the removable sandals (mats 34
# plus low-y components of 29 Down_Belt and 31 Down_Flower).
GROUPS = [
    ('bd', 'Face',      [0, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
    ('bd', 'Eye',       [11]),
    ('bd', 'EyeHi',     [13]),
    ('bd', 'Bangs',     [14]),
    ('bd', 'Hair',      [15]),
    ('bd', 'Up',        [16, 17, 18, 19, 20, 21, 25, 26]),
    ('bd', 'UpMetal',   [24]),
    ('bd', 'Down',      [27, 28, 29, 31, 32, 35, 36]),
    ('bd', 'DownMetal', [33]),
    ('bd', 'LegRing',   [42]),
    ('hd', 'Cloth',     [37, 38, 39, 40]),
    ('hd', 'SkirtBow',  [30]),
    ('am', 'Hat',       [22, 23]),
    ('am', 'ArmRing',   [41]),
    ('am', 'Star',      [44]),
    ('lg', 'Shoes',     [29, 31, 34]),
]

# Cutout atlases (PMX material indices -> texture path override if needed)
CUTOUT_ATLASES = {
    'EyeHi':   'eyehi.png',
    'ArmRing': 'Cloth_D.png',
    'LegRing': 'Cloth_D.png',
    'Star':    '5xing.png',
}

# Outline widths (mm at bind scale). Keep Eye/EyeHi/Star/rings crisp & ink-free.
INK_WIDTH_MM = {
    'Face':     1.22,
    'Bangs':    1.05,
    'Hair':     1.20,
    'Up':       0.92,
    'Down':     1.25,
    'Cloth':    1.28,
    'SkirtBow': 0.95,
    'Hat':      0.95,
    'Shoes':    1.15,
}
