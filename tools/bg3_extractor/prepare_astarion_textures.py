"""Prepare ready-to-use PBR textures for Astarion in Blender 5.2 (v2 refined).

Reads raw PNGs exported from BG3 (.DDS / VirtualTextures) in textures_png/
and writes OpenGL normal maps, accurately tinted armor/clothing albedos, and
composited skin/hair/eye textures into textures_blender/.

Run with:
  blender.exe --background --python prepare_astarion_textures.py
"""
import os
import shutil
import numpy as np
import bpy

ROOT = r"E:\NRskin\model_materials\阿斯代伦"
SRC = os.path.join(ROOT, "textures_png")
DST = os.path.join(ROOT, "textures_blender")
os.makedirs(DST, exist_ok=True)


def srgb_to_lin(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def load_rgba(filename, colorspace="Non-Color"):
    path = os.path.join(SRC, filename)
    img = bpy.data.images.load(path)
    img.colorspace_settings.name = colorspace
    w, h = img.size
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    bpy.data.images.remove(img)
    return arr.reshape((h, w, 4)), w, h


def save_rgba(filename, arr_rgba):
    h, w, _ = arr_rgba.shape
    out_path = os.path.join(DST, filename)
    img = bpy.data.images.new(name=filename, width=w, height=h, alpha=True, float_buffer=False)
    img.colorspace_settings.name = "Non-Color"
    data = np.clip(arr_rgba, 0.0, 1.0).astype(np.float32)
    img.pixels.foreach_set(data.ravel())
    img.filepath_raw = out_path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    print(f"SAVED {filename} ({w}x{h})")


def save_srgb_from_linear(filename, rgb_lin, alpha=None):
    h, w, _ = rgb_lin.shape
    if alpha is None:
        alpha = np.ones((h, w, 1), dtype=np.float32)
    elif alpha.ndim == 2:
        alpha = alpha[:, :, None]
    srgb = lin_to_srgb(rgb_lin)
    out = np.concatenate([srgb, np.clip(alpha, 0.0, 1.0)], axis=2)
    save_rgba(filename, out)


def resize_nearest(arr, target_h, target_w):
    h, w = arr.shape[:2]
    if h == target_h and w == target_w:
        return arr
    yi = np.minimum((np.arange(target_h) * h // target_h), h - 1)
    xi = np.minimum((np.arange(target_w) * w // target_w), w - 1)
    return arr[np.ix_(yi, xi)]


def convert_bg3_nm(src_name, dst_name):
    """BG3 _NM layout: R=0, G=DX_Y, B=Z, A=DX_X -> OpenGL: R=X, G=1-Y, B=Z, A=1."""
    arr, w, h = load_rgba(src_name, "Non-Color")
    nx = arr[:, :, 3] * 2.0 - 1.0
    ny = -(arr[:, :, 1] * 2.0 - 1.0)
    nz = np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny))
    length = np.maximum(1e-6, np.sqrt(nx * nx + ny * ny + nz * nz))
    nx, ny, nz = nx / length, ny / length, nz / length
    out = np.empty((h, w, 4), dtype=np.float32)
    out[:, :, 0] = nx * 0.5 + 0.5
    out[:, :, 1] = ny * 0.5 + 0.5
    out[:, :, 2] = nz * 0.5 + 0.5
    out[:, :, 3] = 1.0
    save_rgba(dst_name, out)


MSK_KEYS = {
    "Cloth_Primary":     np.array([1.0, 0.5, 0.0], dtype=np.float32),
    "Cloth_Secondary":   np.array([1.0, 0.0, 0.0], dtype=np.float32),
    "Cloth_Tertiary":    np.array([1.0, 0.5, 0.5], dtype=np.float32),
    "Leather_Primary":   np.array([0.5, 0.0, 1.0], dtype=np.float32),
    "Leather_Secondary": np.array([0.0, 0.0, 1.0], dtype=np.float32),
    "Leather_Tertiary":  np.array([0.5, 0.5, 1.0], dtype=np.float32),
    "Metal_Primary":     np.array([0.0, 1.0, 0.5], dtype=np.float32),
    "Metal_Secondary":   np.array([0.0, 1.0, 0.0], dtype=np.float32),
    "Metal_Tertiary":    np.array([0.5, 1.0, 0.5], dtype=np.float32),
    "Accent_Color":      np.array([1.0, 0.0, 0.5], dtype=np.float32),
    "Custom_1":          np.array([0.0, 0.5, 1.0], dtype=np.float32),
    "Custom_2":          np.array([0.5, 1.0, 0.0], dtype=np.float32),
}

# MaterialPresetBank: Astarion_Outfit (b9e18b37-9aa6-61d6-62ae-d51bf9da33b5), linear RGB
ASTARION_OUTFIT = {
    "Accent_Color":      [0.14799802, 0.080219254, 0.0891935],
    "Cloth_Primary":     [0.06972708, 0.06972708, 0.06972708],
    "Cloth_Secondary":   [0.42745098, 0.16078432, 0.23529412],
    "Cloth_Tertiary":    [0.20628594, 0.18688715, 0.2779212],
    "Custom_1":          [1.0, 1.0, 1.0],
    "Custom_2":          [1.0, 1.0, 1.0],
    "Leather_Primary":   [0.2631747, 0.18354899, 0.13609855],
    "Leather_Secondary": [0.073827766, 0.06381486, 0.07592612],
    "Leather_Tertiary":  [0.12198571, 0.060031604, 0.051122047],
    "Metal_Primary":     [0.91575015, 0.8045591, 0.44232294],
    "Metal_Secondary":   [0.9406007, 0.7742273, 0.32972902],
    "Metal_Tertiary":    [0.6054843, 0.6054843, 0.6054843],
}

# UNI_Astarion_StarterArmor overrides (deep rich indigo + wine crimson!)
STARTER_ARMOR_PALETTE = dict(ASTARION_OUTFIT)
STARTER_ARMOR_PALETTE.update({
    "Cloth_Primary":   [0.092237025, 0.0923511, 0.13667136],
    "Cloth_Secondary": [0.38, 0.085, 0.115],  # exact deep burgundy from in-game portrait
    "Cloth_Tertiary":  [0.15, 0.145, 0.17],
    "Leather_Primary": [0.16, 0.105, 0.078],
    "Leather_Secondary": [0.06, 0.052, 0.065],
    "Metal_Primary":   [0.88, 0.68, 0.30],    # rich antique gold embroidery
})

# ARM_Camp_Body_Astarion overrides
CAMP_BODY_PALETTE = dict(ASTARION_OUTFIT)
CAMP_BODY_PALETTE.update({
    "Cloth_Primary":     [0.6821879, 0.6821879, 0.6821879],
    "Accent_Color":      [0.14799802, 0.080219254, 0.0891935],
    "Cloth_Secondary":   [0.28766257, 0.08835421, 0.13747774],
    "Cloth_Tertiary":    [0.20628594, 0.18688715, 0.2779212],
    "Custom_1":          [1.0, 1.0, 1.0],
    "Custom_2":          [1.0, 1.0, 1.0],
    "Leather_Primary":   [0.16589546, 0.16399682, 0.16286537],
    "Leather_Secondary": [0.10988259, 0.07632504, 0.059707284],
    "Leather_Tertiary":  [0.4240417, 0.10339256, 0.10339256],
    "Metal_Primary":     [0.95, 0.72, 0.36],
    "Metal_Secondary":   [0.95, 0.76, 0.34],
    "Metal_Tertiary":    [0.6054843, 0.6054843, 0.6054843],
})

# ARM_Camp_Shoes_Astarion overrides
CAMP_SHOES_PALETTE = dict(ASTARION_OUTFIT)
CAMP_SHOES_PALETTE.update({
    "Cloth_Primary":   [0.1853782, 0.1853782, 0.1853782],
    "Cloth_Secondary": [0.42647702, 0.3150191, 0.39456177],
    "Leather_Primary": [0.14799802, 0.13880712, 0.13340078],
    "Metal_Primary":   [0.31445134, 0.31445134, 0.31445134],
    "Accent_Color":    [1.0, 1.0, 1.0],
    "Custom_1":        [1.0, 0.5079845, 0.20973164],
    "Custom_2":        [1.0, 1.0, 1.0],
})

# ARM_Boots_Leather dark worn brown/espresso leather
BOOTS_PALETTE = dict(ASTARION_OUTFIT)
BOOTS_PALETTE.update({
    "Leather_Primary": [0.095, 0.062, 0.045],
    "Cloth_Tertiary":  [0.055, 0.040, 0.036],
})


def bake_tinted_garment(bm_name, msk_name, palette, out_name, cloth_gain=1.18, metal_gain=1.35, metal_pm_name=None, always_snap=False):
    bm_arr, w, h = load_rgba(bm_name, "Non-Color")
    msk_arr, _, _ = load_rgba(msk_name, "Non-Color")
    msk_arr = resize_nearest(msk_arr, h, w)
    msk_rgb = msk_arr[:, :, :3]

    names = list(MSK_KEYS.keys())
    key_mat = np.stack([MSK_KEYS[k] for k in names], axis=0)
    pal_mat = np.stack([np.array(palette[k], dtype=np.float32) for k in names], axis=0)

    flat_msk = msk_rgb.reshape(-1, 3)
    dists = np.sum((flat_msk[:, None, :] - key_mat[None, :, :]) ** 2, axis=2)
    best_idx = np.argmin(dists, axis=1)
    min_dist = dists[np.arange(dists.shape[0]), best_idx]
    tint = pal_mat[best_idx].reshape(h, w, 3)
    if not always_snap:
        unmatched = min_dist.reshape(h, w) > 0.25
        tint[unmatched] = 1.0

    # Pure linear PBR multiplication (no double-lift turning burgundy pastel pink!)
    bm_lin = srgb_to_lin(bm_arr[:, :, :3])
    is_metal = np.zeros((h, w), dtype=bool)
    for mname in ("Metal_Primary", "Metal_Secondary", "Metal_Tertiary"):
        is_metal |= (best_idx.reshape(h, w) == names.index(mname))

    pm = None
    if metal_pm_name is not None:
        pm, _, _ = load_rgba(metal_pm_name, "Non-Color")
        pm = resize_nearest(pm, h, w)
        is_metal |= (pm[:, :, 0] > 0.5)

    out_lin = np.where(
        is_metal[:, :, None],
        np.clip(bm_lin * tint * metal_gain, 0.0, 1.0),
        np.clip(bm_lin * tint * cloth_gain, 0.0, 1.0),
    )
    if pm is not None:
        ao = np.clip(pm[:, :, 2], 0.30, 1.0)[:, :, None]
        out_lin = out_lin * (0.40 + 0.60 * ao)

    save_srgb_from_linear(out_name, out_lin, bm_arr[:, :, 3])


def bake_skin(hmvy_name, clea_name, out_name, is_head=True):
    """Fair alabaster vampire skin with warm rosy undertones, defined brows/lips & ritual scar."""
    hmvy, w, h = load_rgba(hmvy_name, "Non-Color")
    clea, _, _ = load_rgba(clea_name, "Non-Color")
    clea = resize_nearest(clea, h, w)

    # SKIN_ORIGIN_Astarion_New (linear RGB)
    hemo_col = np.array([0.6523701, 0.045, 0.040], dtype=np.float32)
    mel_col = np.array([0.085, 0.055, 0.048], dtype=np.float32)
    vein_col = np.array([0.06, 0.25, 0.54], dtype=np.float32)
    yel_col = np.array([0.95, 0.72, 0.30], dtype=np.float32)

    # Fair warm-ivory elf/vampire base (prevents cold chalky gray under AgX!)
    base = np.array([0.56, 0.42, 0.37], dtype=np.float32)[None, None, :]

    H = hmvy[:, :, 0:1]
    M = hmvy[:, :, 1:2]
    V = hmvy[:, :, 2:3]
    Y = hmvy[:, :, 3:4]

    col = base.repeat(h, axis=0).repeat(w, axis=1)
    # Melanin variation / soft contour
    m_w = np.clip((M - 0.58) / 0.36, 0.0, 1.0) * 0.22
    col = col * (1.0 - m_w) + (col * (0.45 + 0.55 * mel_col)) * m_w
    # Hemoglobin rosy flush (cheeks, nose tip, ears, joints, back ritual scar!)
    h_w = np.clip((H - 0.22) * 1.65, 0.0, 1.0) * 0.48
    col = col * (1.0 - h_w) + (col * 0.55 + 0.45 * hemo_col * 0.75) * h_w
    # Subtle cool veins under eyes & temples
    v_w = np.clip((V - 0.22) * 1.15, 0.0, 1.0) * 0.14
    col = col * (1.0 - v_w) + (col * 0.65 + 0.35 * vein_col * 0.55) * v_w
    # Faint warm ivory undertone
    y_w = np.clip((Y - 0.12) * 1.0, 0.0, 1.0) * 0.14
    col = col * (1.0 - y_w) + (col * 0.78 + 0.22 * yel_col * 0.75) * y_w

    if is_head:
        brows = clea[:, :, 1:2]
        lips = clea[:, :, 2:3]
        ao = clea[:, :, 3:4]
        # Defined warm-ash brows & rosy natural lips matching official portrait
        eyebrow_col = np.array([0.16, 0.135, 0.13], dtype=np.float32)
        lip_col = np.array([0.40, 0.125, 0.11], dtype=np.float32)
        col = col * (1.0 - brows * 0.98) + eyebrow_col * (brows * 0.98)
        col = col * (1.0 - lips * 0.78) + lip_col * (lips * 0.78)
        col = col * (0.40 + 0.60 * np.clip(ao, 0.0, 1.0))
    else:
        ao = clea[:, :, 3:4]
        col = col * (0.55 + 0.45 * np.clip(ao, 0.0, 1.0))

    save_srgb_from_linear(out_name, col)


def bake_hair():
    """Silver-platinum curls with deeper ash-taupe roots & dimensional strand contrast."""
    mska, w, h = load_rgba("HAIR_Astarion_MSKA.png", "Non-Color")
    strand_id = mska[:, :, 0:1]
    depth = mska[:, :, 1:2]
    root_tip = mska[:, :, 2:3]
    alpha = mska[:, :, 3:4]

    # Slightly deeper than pure white so AgX shows sculpted curly highlights & shadows
    hair_col = np.array([0.6456578, 0.60674226, 0.58395857], dtype=np.float32) * 0.80
    scalp_col = np.array([0.22816819, 0.18917778, 0.18288341], dtype=np.float32) * 0.72
    gray_col = np.array([0.37150836, 0.366335, 0.34859166], dtype=np.float32) * 0.85

    main = hair_col * 0.62 + gray_col * 0.38
    t = np.clip((root_tip - 0.12) / 0.52, 0.0, 1.0)
    col = scalp_col * (1.0 - t) + main * t
    var = 0.78 + 0.42 * np.clip(strand_id, 0.0, 1.0)
    occ = 0.52 + 0.48 * (1.0 - np.clip(depth, 0.0, 1.0) * 0.75)
    col = col * var * occ

    alpha_out = np.clip(alpha * 1.2, 0.0, 1.0)
    save_srgb_from_linear("Hair_Astarion_Color.png", col, alpha_out)


def bake_eyes():
    """Deep vampire ruby-crimson eyes with crisp limbal ring, glowing scarlet ring & black pupil."""
    parts, w, h = load_rgba("EYES_Parts_MSKA.png", "Non-Color")
    ao_reg, _, _ = load_rgba("EYES_AO_Region_MSKA.png", "Non-Color")
    ao_reg = resize_nearest(ao_reg, h, w)

    # Deeper ruby-garnet crimson eyes matching official portrait (not neon red)
    iris_col = np.array([0.18, 0.012, 0.012], dtype=np.float32)
    iris_sec = np.array([0.48, 0.048, 0.042], dtype=np.float32)
    sclera_col = np.array([0.46, 0.39, 0.36], dtype=np.float32)
    blood_col = np.array([0.26, 0.038, 0.032], dtype=np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / max(1, w - 1) - 0.5
    v = yy / max(1, h - 1) - 0.5
    r = np.sqrt(u * u + v * v)[:, :, None]

    iris_mask = np.clip((0.155 - r) / 0.012, 0.0, 1.0)
    pupil_mask = np.clip((0.058 - r) / 0.008, 0.0, 1.0)
    limbal = np.clip((r - 0.118) / 0.034, 0.0, 1.0) * iris_mask
    # Inner glowing crimson-amber ring around pupil
    inner_ring = np.clip(1.0 - np.abs(r - 0.088) / 0.026, 0.0, 1.0) * iris_mask

    iris_tex = iris_col * (0.45 + 0.85 * parts[:, :, 0:1]) + iris_sec * (inner_ring * 0.62 + parts[:, :, 1:2] * 0.32)
    iris_tex = iris_tex * (1.0 - limbal * 0.90)

    # Sclera subtle corner veins/redness
    blood_m = np.clip(parts[:, :, 3:4] * 1.1 + np.clip((r - 0.23) / 0.22, 0.0, 1.0) * 0.28, 0.0, 0.45)
    sclera = sclera_col * (1.0 - blood_m) + blood_col * blood_m

    col = sclera * (1.0 - iris_mask) + iris_tex * iris_mask
    col = col * (1.0 - pupil_mask) + np.array([0.004, 0.001, 0.001], dtype=np.float32) * pupil_mask
    col = col * (0.45 + 0.55 * np.clip(ao_reg[:, :, 0:1], 0.0, 1.0))

    save_srgb_from_linear("Eyes_Astarion_Color.png", col)


def main():
    # Tinted armor & clothing albedos (normals are already generated cleanly in textures_blender)
    bake_tinted_garment("Armor_Shirt_BM.png", "HUM_M_ARM_Astarion_Body_MSK.png", STARTER_ARMOR_PALETTE, "Armor_Shirt_Color.png", cloth_gain=1.18, metal_gain=1.35, metal_pm_name="Armor_Shirt_PM.png")
    bake_tinted_garment("Armor_Pants_BM.png", "HUM_M_ARM_Astarion_Pants_MSK.png", STARTER_ARMOR_PALETTE, "Armor_Pants_Color.png", cloth_gain=1.18, metal_gain=1.35)
    bake_tinted_garment("Boots_Leather_BM.png", "HUM_M_ARM_Footwear_Cloth_A_MSKcloth.png", BOOTS_PALETTE, "Boots_Leather_Color.png", cloth_gain=1.15, metal_gain=1.30, metal_pm_name="Boots_Leather_PM.png", always_snap=True)
    bake_tinted_garment("Camp_Shirt_BM.png", "HUM_M_CLT_Camp_Outfit_Astarion_MSKcloth.png", CAMP_BODY_PALETTE, "Camp_Shirt_Color.png", cloth_gain=1.18, metal_gain=1.35, metal_pm_name="Camp_Shirt_PM.png")
    bake_tinted_garment("Camp_Shoes_BM.png", "HUM_M_CLT_Footwear_Cloth_F_MSKcloth.png", CAMP_SHOES_PALETTE, "Camp_Shoes_Color.png", cloth_gain=1.18, metal_gain=1.35, metal_pm_name="Camp_Shoes_PM.png")

    # Skin, Hair, Eyes
    bake_skin("ELF_M_NKD_Head_Astarion_HMVY.png", "ELF_M_NKD_Head_Astarion_CLEA.png", "Head_Skin_Color.png", is_head=True)
    bake_skin("HUM_M_NKD_Body_A_Ritual_Scar_HMVY.png", "HUM_M_NKD_Body_A_CLEA.png", "Body_Skin_Color.png", is_head=False)
    bake_hair()
    bake_eyes()

    # Check if normals need regeneration (idempotent standalone run)
    nms = [
        ("ELF_M_NKD_Head_Astarion_NM.png", "Head_OGL_NM.png"),
        ("Body_Astarion_NM.png", "Body_OGL_NM.png"),
        ("DT_Skin_A_NM.png", "DT_Skin_OGL_NM.png"),
        ("Armor_Shirt_NM.png", "Armor_Shirt_OGL_NM.png"),
        ("Armor_Pants_NM.png", "Armor_Pants_OGL_NM.png"),
        ("Boots_Leather_NM.png", "Boots_Leather_OGL_NM.png"),
        ("Camp_Shirt_NM.png", "Camp_Shirt_OGL_NM.png"),
        ("Camp_Shoes_NM.png", "Camp_Shoes_OGL_NM.png"),
        ("Mouth_Interior_NM.png", "Mouth_Interior_OGL_NM.png"),
        ("EYES_Iris_Human_NM.png", "Eyes_Iris_OGL_NM.png"),
        ("EYES_Sclera_NM.png", "Eyes_Sclera_OGL_NM.png"),
    ]
    for s, d in nms:
        if not os.path.exists(os.path.join(DST, d)):
            convert_bg3_nm(s, d)

    print("ALL V2 BLENDER TEXTURES READY.")


if __name__ == "__main__":
    main()
