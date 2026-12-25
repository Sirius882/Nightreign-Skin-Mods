"""Assemble Astarion's initial BG3 model in Blender 5.2 (v2 polished) and render QC views.

Fixes from v1 QC:
- Facing direction: Astarion faces +Y (cameras & 3-point lights oriented to +Y front, -Y back).
- Zeros all 23 facial blendshapes so Astarion has his pure calm neutral face (blendshapes preserved!).
- Non-destructive HIDE_UNDER_ARMOR Mask modifier on HUM_M_NKD_Body_A so zero skin pokes through
  Starter Armor or Camp Clothes while neck & hands remain visible (toggle off for shirtless/back scar).
- Shared Pants visible in both Starter Armor and Camp Clothes renders.
- Subtle dark lash/eyeshadow shading and improved studio lighting.
"""
import os
import bpy
from mathutils import Vector

ROOT = r"E:\NRskin\model_materials\阿斯代伦"
GLB_DIR = os.path.join(ROOT, "models_glb")
TEX_DIR = os.path.join(ROOT, "textures_blender")
OUT_BLEND = os.path.join(ROOT, "astarion_initial.blend")
OUT_GLB = os.path.join(ROOT, "astarion_initial.glb")
RENDER_DIR = os.path.join(ROOT, "renders")
os.makedirs(RENDER_DIR, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_collection(name, parent=None, hide_render=False, hide_viewport=False):
    col = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(col)
    else:
        parent.children.link(col)
    col.hide_render = hide_render
    col.hide_viewport = hide_viewport
    return col


def move_to_collection(obj, col):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def load_img(name, colorspace="sRGB"):
    path = os.path.join(TEX_DIR, name)
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def make_pbr_mat(
    name,
    color_tex=None,
    normal_tex=None,
    pm_tex=None,
    use_color_alpha=False,
    alpha_clip=False,
    base_color=(0.8, 0.8, 0.8, 1.0),
    metallic=0.0,
    roughness=0.55,
    normal_strength=1.0,
    sss_weight=0.0,
    sss_scale=0.015,
    coat_weight=0.0,
    coat_roughness=0.05,
    specular_ior=0.5,
    double_sided=False,
    alpha_threshold=0.35,
):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_backface_culling = not double_sided
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (260, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular_ior
    if "Subsurface Weight" in bsdf.inputs and sss_weight > 0:
        bsdf.inputs["Subsurface Weight"].default_value = sss_weight
        bsdf.inputs["Subsurface Scale"].default_value = sss_scale
        if "Subsurface Radius" in bsdf.inputs:
            bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.36, 0.20)
    if "Coat Weight" in bsdf.inputs and coat_weight > 0:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness

    if color_tex:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.location = (-360, 260)
        tex.image = load_img(color_tex, "sRGB")
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if use_color_alpha:
            if alpha_clip:
                math_n = nt.nodes.new("ShaderNodeMath")
                math_n.operation = "GREATER_THAN"
                math_n.inputs[1].default_value = alpha_threshold
                math_n.location = (-40, 120)
                nt.links.new(tex.outputs["Alpha"], math_n.inputs[0])
                nt.links.new(math_n.outputs["Value"], bsdf.inputs["Alpha"])
            else:
                nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "DITHERED" if alpha_clip else "BLENDED"

    if pm_tex:
        pm = nt.nodes.new("ShaderNodeTexImage")
        pm.location = (-360, -260)
        pm.image = load_img(pm_tex, "Non-Color")
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-80, -260)
        nt.links.new(pm.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Red"], bsdf.inputs["Metallic"])
        map_r = nt.nodes.new("ShaderNodeMapRange")
        map_r.location = (60, -260)
        map_r.inputs["To Min"].default_value = 0.24
        map_r.inputs["To Max"].default_value = 0.90
        nt.links.new(sep.outputs["Green"], map_r.inputs["Value"])
        nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])

    if normal_tex:
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.location = (-360, -560)
        ntex.image = load_img(normal_tex, "Non-Color")
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.location = (-40, -560)
        nmap.inputs["Strength"].default_value = normal_strength
        nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def make_eyelash_mat(name, opacity=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_backface_culling = False
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (560, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (260, 0)
    bsdf.inputs["Base Color"].default_value = (0.015, 0.012, 0.012, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.42
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.location = (-280, 0)
    tex.image = load_img("EYES_LashShadow_MSKskin.png", "Non-Color")
    if opacity < 0.999:
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = opacity
        mul.location = (20, 0)
        nt.links.new(tex.outputs["Alpha"], mul.inputs[0])
        nt.links.new(mul.outputs["Value"], bsdf.inputs["Alpha"])
    else:
        nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    return mat


def make_tearline_mat(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (420, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (120, 0)
    bsdf.inputs["Base Color"].default_value = (0.95, 0.92, 0.92, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.04
    bsdf.inputs["Alpha"].default_value = 0.14
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 1.0
        bsdf.inputs["Coat Roughness"].default_value = 0.01
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    return mat


def assign_mat(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def reset_shape_keys(objs):
    """Zero all non-Basis shape keys so Astarion sits in his calm neutral face pose."""
    for o in objs:
        sk = getattr(o.data, "shape_keys", None)
        if sk and sk.key_blocks:
            for kb in sk.key_blocks[1:]:
                kb.value = 0.0


def add_body_armor_mask(body_obj):
    """Add a non-destructive Mask modifier hiding torso/arms/legs covered by clothes.

    Keeps neck (above collar) and hands/wrists cleanly visible while preventing any
    skin poke-through on Starter Armor or Camp Clothes. Disable modifier to reveal
    the full bare body with Cazador's ritual back scar!
    """
    keep_tokens = (
        "hand", "thumb", "index", "middle", "ring", "pinky", "metacarpal",
        "neck", "head",
    )
    hide_tokens = (
        "pelvis", "hips", "spine", "chest", "clavicle", "shoulder",
        "upperarm", "lowerarm", "elbow", "forearm",
        "thigh", "hip", "knee", "calf", "shin", "ankle", "foot", "toe",
    )
    vg_names = [vg.name.lower() for vg in body_obj.vertex_groups]
    keep_idx = {i for i, n in enumerate(vg_names) if any(t in n for t in keep_tokens)}
    hide_idx = {i for i, n in enumerate(vg_names) if any(t in n for t in hide_tokens) and i not in keep_idx}

    vg = body_obj.vertex_groups.new(name="HIDE_UNDER_ARMOR")
    to_hide = []
    for v in body_obj.data.vertices:
        wc = body_obj.matrix_world @ v.co
        # Always keep hands (far out on X) and upper neck (above shirt collar Z > 1.62)
        if abs(wc.x) > 0.67 or wc.z > 1.62:
            continue
        w_keep = sum(g.weight for g in v.groups if g.group in keep_idx)
        w_hide = sum(g.weight for g in v.groups if g.group in hide_idx)
        if w_hide > w_keep * 1.1 or wc.z < 1.56:
            to_hide.append(v.index)
    vg.add(to_hide, 1.0, "REPLACE")

    mod = body_obj.modifiers.new(name="HideUnderArmor", type="MASK")
    mod.vertex_group = "HIDE_UNDER_ARMOR"
    mod.invert_vertex_group = True
    print(f"MASK HIDE_UNDER_ARMOR: hiding {len(to_hide)}/{len(body_obj.data.vertices)} body verts (non-destructive)")

    # Second non-destructive mask for rolled-sleeve Camp Clothes (keeps forearms visible!)
    vg_camp = body_obj.vertex_groups.new(name="HIDE_UNDER_CAMP")
    to_hide_camp = []
    for v in body_obj.data.vertices:
        wc = body_obj.matrix_world @ v.co
        # Keep hands + bare forearms (rolled sleeves end around |x| ~ 0.44) and upper neck
        if abs(wc.x) > 0.415 or wc.z > 1.62:
            continue
        w_keep = sum(g.weight for g in v.groups if g.group in keep_idx)
        w_hide = sum(g.weight for g in v.groups if g.group in hide_idx)
        if w_hide > w_keep * 1.1 or wc.z < 1.56:
            to_hide_camp.append(v.index)
    vg_camp.add(to_hide_camp, 1.0, "REPLACE")
    mod_camp = body_obj.modifiers.new(name="HideUnderCamp", type="MASK")
    mod_camp.vertex_group = "HIDE_UNDER_CAMP"
    mod_camp.invert_vertex_group = True
    mod_camp.show_viewport = False
    mod_camp.show_render = False
    print(f"MASK HIDE_UNDER_CAMP: hiding {len(to_hide_camp)}/{len(body_obj.data.vertices)} body verts (toggle on for Camp Clothes)")
    return mod, mod_camp


def import_glb_lod0(filename, mesh_col, arm_col, prefix=""):
    before = set(bpy.data.objects)
    path = os.path.join(GLB_DIR, filename)
    bpy.ops.import_scene.gltf(filepath=path)
    added = [o for o in bpy.data.objects if o not in before]
    kept_meshes = []
    kept_arms = []
    for o in list(added):
        if o.type == "MESH":
            if o.name.startswith("Icosphere") or "_LOD" in o.name:
                bpy.data.objects.remove(o, do_unlink=True)
            else:
                if prefix:
                    o.name = f"{prefix}_{o.name}"
                move_to_collection(o, mesh_col)
                kept_meshes.append(o)
        elif o.type == "ARMATURE":
            if prefix:
                o.name = f"{prefix}_{o.name}"
            move_to_collection(o, arm_col)
            o.hide_viewport = True
            kept_arms.append(o)
        else:
            bpy.data.objects.remove(o, do_unlink=True)
    return kept_meshes, kept_arms


def world_bbox(objs):
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for o in objs:
        for corner in o.bound_box:
            wc = o.matrix_world @ Vector(corner)
            mins.x = min(mins.x, wc.x)
            mins.y = min(mins.y, wc.y)
            mins.z = min(mins.z, wc.z)
            maxs.x = max(maxs.x, wc.x)
            maxs.y = max(maxs.y, wc.y)
            maxs.z = max(maxs.z, wc.z)
    return mins, maxs


def setup_studio(scene):
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = -0.15
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 48

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.04, 0.048, 0.058, 1.0)
        bg.inputs["Strength"].default_value = 0.75

    lights_col = make_collection("06_Studio_Lights")

    def add_area(name, loc, target, energy, size, color):
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = loc
        direction = Vector(target) - Vector(loc)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        lights_col.objects.link(lobj)
        return lobj

    # Front is +Y! Warm key from front-right, soft cool fill from front-left, crisp rim from back (-Y)
    add_area("Key_Light", (1.6, 2.5, 2.25), (0, 0, 1.35), 115.0, 1.7, (1.0, 0.94, 0.88))
    add_area("Fill_Light", (-2.1, 1.9, 1.45), (0, 0, 1.20), 42.0, 2.2, (0.82, 0.90, 1.0))
    add_area("Rim_Light", (-1.0, -2.3, 2.35), (0, 0, 1.35), 125.0, 1.6, (0.94, 0.96, 1.0))

    cam_data = bpy.data.cameras.new("StudioCamera")
    cam_data.lens = 65.0
    cam_obj = bpy.data.objects.new("StudioCamera", cam_data)
    lights_col.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def render_view(scene, cam_obj, loc, target, lens, filename, res_x=960, res_y=1200):
    cam_obj.data.lens = lens
    cam_obj.location = loc
    direction = Vector(target) - Vector(loc)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.filepath = os.path.join(RENDER_DIR, filename)
    bpy.ops.render.render(write_still=True)
    print(f"RENDERED {filename}")


def main():
    clear_scene()
    scene = bpy.context.scene

    col_head = make_collection("01_Astarion_Head_Hair")
    col_body = make_collection("02_Base_Body")
    col_armor = make_collection("03_Starter_Armor")
    col_pants = make_collection("03b_Shared_Pants")
    col_camp = make_collection("04_Camp_Clothes", hide_render=True, hide_viewport=True)
    col_skel = make_collection("05_Skeletons", hide_render=True, hide_viewport=True)

    # Materials
    mat_head = make_pbr_mat(
        "MAT_Astarion_Head",
        color_tex="Head_Skin_Color.png",
        normal_tex="Head_OGL_NM.png",
        roughness=0.45,
        normal_strength=0.80,
        sss_weight=0.16,
        sss_scale=0.014,
        specular_ior=0.44,
    )
    mat_body = make_pbr_mat(
        "MAT_Astarion_Body",
        color_tex="Body_Skin_Color.png",
        normal_tex="Body_OGL_NM.png",
        roughness=0.47,
        normal_strength=0.95,
        sss_weight=0.16,
        sss_scale=0.014,
        specular_ior=0.44,
    )
    mat_hair = make_pbr_mat(
        "MAT_Astarion_Hair",
        color_tex="Hair_Astarion_Color.png",
        use_color_alpha=True,
        alpha_clip=True,
        alpha_threshold=0.28,
        roughness=0.40,
        specular_ior=0.55,
        double_sided=True,
    )
    mat_eyes = make_pbr_mat(
        "MAT_Astarion_Eyes",
        color_tex="Eyes_Astarion_Color.png",
        normal_tex="Eyes_Iris_OGL_NM.png",
        normal_strength=0.30,
        roughness=0.04,
        coat_weight=1.0,
        coat_roughness=0.01,
        specular_ior=0.65,
    )
    mat_mouth = make_pbr_mat(
        "MAT_Astarion_Mouth_Fangs",
        color_tex="Mouth_Interior_BM.png",
        normal_tex="Mouth_Interior_OGL_NM.png",
        pm_tex="Mouth_Interior_PM.png",
        roughness=0.25,
        coat_weight=0.6,
        coat_roughness=0.08,
    )
    mat_lashes = make_eyelash_mat("MAT_Astarion_Eyelashes", opacity=1.0)
    mat_eyeshadow = make_eyelash_mat("MAT_Astarion_Eyeshadow", opacity=0.58)
    mat_tear = make_tearline_mat("MAT_Astarion_Tearline")
    mat_shirt = make_pbr_mat(
        "MAT_Starter_Armor_Shirt",
        color_tex="Armor_Shirt_Color.png",
        normal_tex="Armor_Shirt_OGL_NM.png",
        pm_tex="Armor_Shirt_PM.png",
        roughness=0.62,
        normal_strength=1.0,
        double_sided=True,
    )
    mat_lace = make_pbr_mat(
        "MAT_Starter_Armor_Lace",
        color_tex="Armor_Shirt_Lace_BM.png",
        use_color_alpha=True,
        alpha_clip=True,
        alpha_threshold=0.35,
        roughness=0.78,
        double_sided=True,
    )
    mat_pants = make_pbr_mat(
        "MAT_Starter_Armor_Pants",
        color_tex="Armor_Pants_Color.png",
        normal_tex="Armor_Pants_OGL_NM.png",
        roughness=0.62,
        normal_strength=1.0,
    )
    mat_boots = make_pbr_mat(
        "MAT_Starter_Boots_Leather",
        color_tex="Boots_Leather_Color.png",
        normal_tex="Boots_Leather_OGL_NM.png",
        pm_tex="Boots_Leather_PM.png",
        roughness=0.52,
        normal_strength=1.0,
    )
    mat_camp_shirt = make_pbr_mat(
        "MAT_Camp_Shirt",
        color_tex="Camp_Shirt_Color.png",
        normal_tex="Camp_Shirt_OGL_NM.png",
        pm_tex="Camp_Shirt_PM.png",
        roughness=0.76,
        normal_strength=1.0,
        double_sided=True,
    )
    mat_camp_shoes = make_pbr_mat(
        "MAT_Camp_Shoes",
        color_tex="Camp_Shoes_Color.png",
        normal_tex="Camp_Shoes_OGL_NM.png",
        pm_tex="Camp_Shoes_PM.png",
        roughness=0.60,
        normal_strength=1.0,
    )

    # Import LOD0 meshes
    head_meshes, _ = import_glb_lod0("ELF_M_NKD_Head_Astarion.glb", col_head, col_skel, "Head")
    hair_meshes, _ = import_glb_lod0("HAIR_HUM_M_Astarion.glb", col_head, col_skel, "Hair")
    body_meshes, _ = import_glb_lod0("HUM_M_NKD_Body_A.glb", col_body, col_skel, "Body")
    shirt_meshes, _ = import_glb_lod0("HUM_M_ARM_Astarion_Shirt.glb", col_armor, col_skel, "ArmorShirt")
    lace_meshes, _ = import_glb_lod0("HUM_M_ARM_Astarion_Shirt_Lace.glb", col_armor, col_skel, "ArmorLace")
    pants_meshes, _ = import_glb_lod0("HUM_M_ARM_Astarion_Pants.glb", col_pants, col_skel, "ArmorPants")
    boots_meshes, _ = import_glb_lod0("HUM_M_ARM_Footwear_Cloth_A.glb", col_armor, col_skel, "StarterBoots")
    camp_shirt_meshes, _ = import_glb_lod0("HUM_M_CLT_Camp_Outfit_Astarion_Body.glb", col_camp, col_skel, "CampShirt")
    camp_shoes_meshes, _ = import_glb_lod0("HUM_M_CLT_Footwear_Cloth_F.glb", col_camp, col_skel, "CampShoes")
    import_glb_lod0("ELF_M_Base.glb", col_skel, col_skel, "MASTER_ELF_M_Base")
    import_glb_lod0("ELF_M_NKD_Head_Astarion_Base.glb", col_skel, col_skel, "MASTER_Head_Rig")

    # Zero all facial shape keys for calm neutral face!
    reset_shape_keys(head_meshes)

    # Assign materials
    for o in head_meshes:
        n = o.name
        if "Eyes_Mesh" in n:
            assign_mat(o, mat_eyes)
        elif "Mouth_Interior" in n:
            assign_mat(o, mat_mouth)
        elif "Eyelashes_Mesh" in n:
            assign_mat(o, mat_lashes)
        elif "Eyeshadow_Mesh" in n:
            assign_mat(o, mat_eyeshadow)
        elif "Tearline_Mesh" in n:
            assign_mat(o, mat_tear)
        elif "Scalp_Mesh" in n:
            o.hide_viewport = True
            o.hide_render = True
            assign_mat(o, mat_head)
        else:
            assign_mat(o, mat_head)

    for o in hair_meshes:
        assign_mat(o, mat_hair)
    for o in body_meshes:
        assign_mat(o, mat_body)
    for o in shirt_meshes:
        assign_mat(o, mat_shirt)
    for o in lace_meshes:
        assign_mat(o, mat_lace)
    for o in pants_meshes:
        assign_mat(o, mat_pants)
    for o in boots_meshes:
        assign_mat(o, mat_boots)
    for o in camp_shirt_meshes:
        assign_mat(o, mat_camp_shirt)
    for o in camp_shoes_meshes:
        assign_mat(o, mat_camp_shoes)

    # Smooth shading on all meshes
    for o in bpy.data.objects:
        if o.type == "MESH":
            for p in o.data.polygons:
                p.use_smooth = True

    bpy.context.view_layer.update()

    # Non-destructive masks hiding body skin covered by clothing
    body_mask_mod, body_camp_mask_mod = add_body_armor_mask(body_meshes[0])

    cam_obj = setup_studio(scene)

    # Pack all textures and save standalone .blend
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
    print(f"SAVED BLEND: {OUT_BLEND}")

    head_mn, head_mx = world_bbox(head_meshes)
    head_center = (head_mn + head_mx) * 0.5
    body_mn, body_mx = world_bbox(body_meshes + boots_meshes)
    body_mid_z = (body_mn.z + body_mx.z) * 0.5

    # 1. Full front (+Y)
    render_view(scene, cam_obj, (0.0, 3.6, body_mid_z + 0.14), (0.0, 0.0, body_mid_z + 0.10), 55.0, "01_front_full.png", 960, 1280)
    # 2. 3/4 Portrait (+Y, slightly from Astarion's left like official portrait!)
    render_view(scene, cam_obj, (-0.42, 1.32, head_center.z - 0.03), (0.0, 0.0, head_center.z - 0.02), 85.0, "02_three_quarter_portrait.png", 960, 960)
    # 3. Face close-up (+Y)
    render_view(scene, cam_obj, (0.0, 0.96, head_center.z + 0.02), (0.0, 0.0, head_center.z + 0.01), 95.0, "03_face_closeup.png", 960, 960)
    # 4. Full back of Starter Armor (-Y)
    render_view(scene, cam_obj, (0.0, -3.6, body_mid_z + 0.14), (0.0, 0.0, body_mid_z + 0.10), 55.0, "06_back_armor_full.png", 960, 1280)
    # 5. Camp clothes front (+Y) with shared pants & bare forearms!
    col_armor.hide_render = True
    col_camp.hide_render = False
    body_mask_mod.show_render = False
    body_camp_mask_mod.show_render = True
    render_view(scene, cam_obj, (0.0, 3.6, body_mid_z + 0.14), (0.0, 0.0, body_mid_z + 0.10), 55.0, "05_camp_clothes_front.png", 960, 1280)
    # 6. Back scar bare-body view (-Y) with Masks disabled!
    col_camp.hide_render = True
    col_pants.hide_render = True
    body_camp_mask_mod.show_render = False
    # Add temporary back fill light for scar detail readability
    scar_l = bpy.data.lights.new("ScarKey", type="AREA")
    scar_l.energy = 85.0
    scar_l.size = 1.6
    scar_l.color = (1.0, 0.94, 0.88)
    scar_obj = bpy.data.objects.new("ScarKey", scar_l)
    scar_obj.location = (1.2, -2.4, 1.8)
    scar_obj.rotation_euler = (Vector((0, 0, 1.25)) - scar_obj.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(scar_obj)
    render_view(scene, cam_obj, (0.0, -2.5, 1.32), (0.0, 0.0, 1.30), 60.0, "04_back_scar_body.png", 960, 1100)

    # Restore default Starter Armor visibility & remove temp light
    bpy.data.objects.remove(scar_obj, do_unlink=True)
    body_mask_mod.show_render = True
    col_armor.hide_render = False
    col_pants.hide_render = False
    col_camp.hide_render = True
    col_camp.hide_viewport = True

    # Export clean Starter Armor GLB (applies Mask modifier non-destructively via export_apply)
    bpy.ops.object.select_all(action="DESELECT")
    for col in (col_head, col_body, col_armor, col_pants):
        for o in col.objects:
            if not o.hide_render:
                o.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
    )
    print(f"EXPORTED GLB: {OUT_GLB}")


if __name__ == "__main__":
    main()
