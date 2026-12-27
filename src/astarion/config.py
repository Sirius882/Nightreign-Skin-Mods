"""Configuration and constants for the Astarion (阿斯代伦) Nightreign skin mod."""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
TEMP = ROOT / 'temp'
WORK = TEMP / 'astarion'
ART = TEMP / 'dynamic/artifacts'
GEO = WORK / 'geo'
CHECK = WORK / 'decoded'
DEST = ROOT / 'dist/astarion'
SKIN_DIR = DEST / '阿斯代伦'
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

ASSET_ROOT = ROOT / 'model_materials/阿斯代伦'
GLB_DIR = ASSET_ROOT / 'models_glb'
TEX_DIR = ASSET_ROOT / 'textures_blender'

SOURCE_ID = 5052
SLOT = 7903
PREFIX = 'Astarion'
CARRIER = 'AstarionMeshCarrier'
FACE_TAG = 'astarion'
PROFILE_NAME = f'Astarion-{SLOT}'
SKIN_NAME = '阿斯代伦'
CREDIT = '博德之门3 / Larian Studios'

# Astarion's ELF_M_Base Shoulder_L is at y=1.5458 m; * 0.90 = 1.3912 m (matches NR L_UpperArm y=1.3912 m exactly).
# Head_M y=1.7621 * 0.90 = 1.5859 m; top of silver curls ≈ 1.81 m (natural tall male elf height in Nightreign).
SCALE = 0.90

SKIN_META = {
    'name': SKIN_NAME,
    'parts': {
        'hd': {'name': '初始刺绣外套', 'removable': False},
        'bd': {'name': '面容卷发与颈手', 'removable': False},
        'am': {'name': '领口袖口蕾丝', 'removable': False},
        'lg': {'name': '长裤与皮靴', 'removable': False},
    },
}

# Exported atlas groups across the four Nightreign parts.
# Intentionally excluded:
#   HUM_M_ARM_Astarion_Shirt_Cloth_Mesh (BG3 low-poly cloth simulation proxy causing back coat patch)
#   ELF_M_NKD_Head_Astarion_Tearline_Mesh (14% alpha wet strip; incompatible with opaque/cutout pass)
#   ELF_M_NKD_Head_Astarion_Eyeshadow_Mesh (50% alpha liner; incompatible with opaque/cutout pass)
#   ELF_M_NKD_Head_Astarion_Scalp_Mesh (hidden in BG3 assembly; check visually whether curls need scalp cap)
GROUPS = [
    ('bd', 'Face',      [('ELF_M_NKD_Head_Astarion.glb', 'ELF_M_NKD_Head_Astarion_Mesh'),
                         ('ELF_M_NKD_Head_Astarion.glb', 'ELF_M_NKD_Head_Astarion_Ears_Mesh')]),
    ('bd', 'Eyes',      [('ELF_M_NKD_Head_Astarion.glb', 'ELF_M_NKD_Head_Astarion_Eyes_Mesh')]),
    ('bd', 'Mouth',     [('ELF_M_NKD_Head_Astarion.glb', 'ELF_M_NKD_Head_Astarion_Mouth_Interior_Fangs_Mesh')]),
    ('bd', 'Eyelashes', [('ELF_M_NKD_Head_Astarion.glb', 'ELF_M_NKD_Head_Astarion_Eyelashes_Mesh')]),
    ('bd', 'Hair',      [('HAIR_HUM_M_Astarion.glb', 'HAIR_HUM_M_Astarion_Mesh')]),
    ('bd', 'Body',      [('HUM_M_NKD_Body_A.glb', 'HUM_M_NKD_Body_A_Mesh')]),
    ('hd', 'Shirt',     [('HUM_M_ARM_Astarion_Shirt.glb', 'HUM_M_ARM_Astarion_Shirt_Mesh')]),
    ('am', 'Lace',      [('HUM_M_ARM_Astarion_Shirt_Lace.glb', 'HUM_M_ARM_Astarion_Shirt_Lace_Mesh')]),
    ('lg', 'Pants',     [('HUM_M_ARM_Astarion_Pants.glb', 'HUM_M_ARM_Astarion_Pants_Mesh')]),
    ('lg', 'Boots',     [('HUM_M_ARM_Footwear_Cloth_A.glb', 'HUM_M_ARM_Footwear_Cloth_A_Mesh')]),
]
