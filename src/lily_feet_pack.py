"""Pack, verify, and deploy Lily's companion full-set stocking-feet slot (7904).

7900 (Lily Grace / 莉莉·精调) carries Down (no feet) in bd and Shoes in lg.
7904 (莉莉·丝袜脚) reuses 7900's exact hd/bd/am (no feet in bd) and carries
StockingFoot + InkStockingFoot in lg using the exact same 556-bone skeleton
and part bone orders as 7900.

Making 7904 a complete 4-part set (["hd", "bd", "am", "lg"]) ensures:
1. WardrobePanel lists 莉莉·丝袜脚 in 单件替换 -> 短靴 so boots and stocking
   feet are swapped in lg and strictly mutually exclusive (no regulation.bin edit).
2. Selecting 莉莉·丝袜脚 directly at the top outfit bar shows full Lily wearing
   her sheer stocking feet (with matching SponsorPose physics & expressions)
   instead of falling back to the vanilla hero.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tomllib
import numpy as np

from dynamic_build import ART, BASE, DEST, EXPORT, GEO, NATIVE, PARTS, POSE, WORK, digest, run
from lighting import (
    FILL_FLOAT_1,
    FILL_GLOW_SCALE,
    HAIR_FLOAT_1,
    HAIR_GLOW_SCALE,
    HAIR_MATERIAL,
    MATERIAL,
)
from matbin import glow_matbin

USERSKINS = NATIVE.parents[1] / "Skins/_user"
FEET_GEO = WORK / "feet_geo"
FEET_DEST = DEST / "feet"
FEET_DIR = FEET_DEST / "莉莉·丝袜脚"
FEET_EXPORT = FEET_DIR / "parts"
FEET_MAT_DIR = FEET_DIR / "material"
FEET_POSE_DIR = FEET_DEST / "pose-retarget"
FEET_CHECK = WORK / "feet_check"
FEET_MODEL = 7904
FEET_SOURCE = 5054
FEET_SLOT = 4
FEET_FILL_KEY = "l7904fillglow0"
FEET_HAIR_KEY = "l7904hairglow0"
FEET_PROFILE_NAME = f"Lily-Feet-{FEET_MODEL}"
FEET_MORPH_NAME = "lily-feet"
FEET_MORPH_FILE = "expressions/lily-feet-morph.bin"
FEET_NAME = "莉莉·丝袜脚"
FEET_META = {
    "name": FEET_NAME,
    "parts": {
        "hd": {"name": "裙装与双袖", "removable": False},
        "bd": {"name": "面容发辫与身体"},
        "am": {"name": "头纱裙片与星饰", "removable": False},
        "lg": {"name": "丝袜脚", "removable": False},
    },
}


def _file_entry(path: Path) -> dict:
    return {
        "name": path.name,
        "length": path.stat().st_size,
        "sha256": digest(path),
    }


def _skin_print(files: list[dict]) -> str:
    payload = "|".join(f"{r['name']}:{r['sha256']}" for r in sorted(files, key=lambda x: x["name"]))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _read_decoded(path: Path) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    out = []
    with path.open("rb") as f:
        count = int(np.fromfile(f, "<u4", 1)[0])
        for _ in range(count):
            nlen = int(np.fromfile(f, "u1", 1)[0])
            name = f.read(nlen).decode("ascii")
            nv, nf = map(int, np.fromfile(f, "<u4", 2))
            dt = np.dtype([("vec", "<f4", 8), ("bi", "u1", 4), ("bw", "u1", 4)])
            rows = np.fromfile(f, dt, nv)
            tri = np.fromfile(f, "<i4", 3 * nf).reshape(nf, 3)
            out.append((name, rows["vec"], rows["bi"], rows["bw"], tri))
        if f.read(1):
            raise ValueError(f"Trailing bytes in {path}")
    return out


def _check_seam(bd_decoded: Path, bd_order_json: Path, lg_decoded: Path, lg_order_json: Path) -> dict:
    bd_order = json.loads(bd_order_json.read_text("utf-8"))
    lg_order = json.loads(lg_order_json.read_text("utf-8"))
    down = next(x for x in _read_decoded(bd_decoded) if x[0] == "Lily_Down_D")
    feet = next(x for x in _read_decoded(lg_decoded) if x[0] == "Lily_StockingFoot_D")
    d_vec, d_bi, d_bw = down[1], down[2], down[3]
    f_vec, f_bi, f_bw = feet[1], feet[2], feet[3]
    # Top cuff ring of StockingFoot matches Lily's cut-off calf ring (y ~ 0.23..0.27 m).
    y_top = float(f_vec[:, 1].max())
    f_ring = np.flatnonzero(f_vec[:, 1] > y_top - 0.008)
    # Query nearest Down vertices on the calf cuff.
    dp = d_vec[:, :3]
    fp = f_vec[f_ring, :3]
    dist = np.linalg.norm(fp[:, None, :] - dp[None, :, :], axis=2)
    nn = dist.argmin(axis=1)
    min_d = dist[np.arange(len(f_ring)), nn]
    # Compare StockingFoot top-cuff vertices sitting on the matched calf ring (< 1.0 mm).
    matched = np.flatnonzero(min_d < 0.001)
    if len(matched) < 24:
        raise ValueError(f"Expected >=24 matched ankle ring vertices, got {len(matched)} (min_d max={min_d.max():.5f})")
    n_dot = np.einsum("ij,ij->i", f_vec[f_ring[matched], 3:6], d_vec[nn[matched], 3:6])
    max_wdiff = 0.0
    for fi, di in zip(f_ring[matched], nn[matched]):
        fw = {}
        for bi, bw in zip(f_bi[fi], f_bw[fi]):
            if bw:
                name = lg_order[int(bi)]
                fw[name] = fw.get(name, 0) + int(bw)
        dw = {}
        for bi, bw in zip(d_bi[di], d_bw[di]):
            if bw:
                name = bd_order[int(bi)]
                dw[name] = dw.get(name, 0) + int(bw)
        all_names = set(fw) | set(dw)
        for nm in all_names:
            max_wdiff = max(max_wdiff, abs(fw.get(nm, 0) - dw.get(nm, 0)) / 255.0)
    return {
        "matchedVerts": int(len(matched)),
        "maxDistMm": round(float(min_d[matched].max() * 1000.0), 4),
        "minNormalDot": round(float(n_dot.min()), 5),
        "maxBoneWeightDiff": round(float(max_wdiff), 5),
    }


def _spec_file() -> Path:
    spec = {
        "Prefix": "Lily",
        "Carrier": "LilyMeshCarrier",
        "Model": str(FEET_SOURCE),
        "FillMaterial": MATERIAL,
        "HairMaterial": HAIR_MATERIAL,
        "FillStrength": FILL_FLOAT_1,
        "FillHalo": list(FILL_GLOW_SCALE),
        "HairStrength": HAIR_FLOAT_1,
        "HairHalo": list(HAIR_GLOW_SCALE),
        "HairAtlases": [],
        "UnchangedAtlases": [],
        "MetalAtlases": [],
        "ClothParts": [],
        "PartsList": ["lg"],
    }
    path = WORK / "feet_spec.json"
    path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return path


def _body_spec_file() -> Path:
    spec = {
        "Prefix": "Lily",
        "Carrier": "LilyMeshCarrier",
        "Model": "5050",
        "FillMaterial": MATERIAL,
        "HairMaterial": HAIR_MATERIAL,
        "FillStrength": FILL_FLOAT_1,
        "FillHalo": list(FILL_GLOW_SCALE),
        "HairStrength": HAIR_FLOAT_1,
        "HairHalo": list(HAIR_GLOW_SCALE),
        "HairAtlases": ["Bangs", "Hair", "Braid"],
        "UnchangedAtlases": ["Star"],
        "MetalAtlases": ["Gold"],
        "ClothParts": ["bd", "hd"],
        "PartsList": ["hd", "bd", "am"],
    }
    path = WORK / "feet_body_spec.json"
    path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return path


def _build_pose_assets() -> dict:
    FEET_POSE_DIR.mkdir(parents=True, exist_ok=True)
    expr_dir = FEET_POSE_DIR / "expressions"
    expr_dir.mkdir(parents=True, exist_ok=True)

    lily_profile_path = DEST / "pose-retarget/Lily-7900.json"
    profile = json.loads(lily_profile_path.read_text("utf-8"))
    old_ids = [1720001 + 100 * i for i in range(10)]
    new_ids = [1720001 + (FEET_MODEL - 7900) + 100 * i for i in range(10)]
    if profile["skinIds"] != old_ids:
        raise ValueError(f"Unexpected Lily-7900 skinIds: {profile['skinIds']}")
    profile["name"] = FEET_PROFILE_NAME
    profile["skinIds"] = new_ids
    out_profile = FEET_POSE_DIR / f"{FEET_PROFILE_NAME}.json"
    out_profile.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Clone Lily's verified NRMORPH2 binary for slot 4 (7904) with distinct name & skinIds.
    blob = bytearray((DEST / "pose-retarget/expressions/lily-morph.bin").read_bytes())
    if blob[:8] != b"NRMORPH2" or blob[112:144].rstrip(b"\0") != b"lily":
        raise ValueError("Unexpected source lily-morph.bin header")
    if list(struct.unpack_from("<10i", blob, 144)) != old_ids:
        raise ValueError("Unexpected source lily-morph.bin skinIds")
    blob[112:144] = FEET_MORPH_NAME.encode("ascii").ljust(32, b"\0")
    struct.pack_into("<10i", blob, 144, *new_ids)
    out_morph = expr_dir / "lily-feet-morph.bin"
    out_morph.write_bytes(blob)

    src_faces = (DEST / "pose-retarget/expressions/lily-faces.tsv").read_text("utf-8")
    face_rows = []
    for line in src_faces.splitlines():
        fields = line.split("\t")
        if fields[0] != "lily":
            raise ValueError(f"Unexpected face mapping row: {line}")
        face_rows.append(f"{FEET_MORPH_NAME}\t" + "\t".join(fields[1:]))
    if len(face_rows) != 27:
        raise ValueError(f"Expected 27 face rows, got {len(face_rows)}")
    out_faces = expr_dir / "lily-feet-faces.tsv"
    out_faces.write_text("\n".join(face_rows) + "\n", encoding="utf-8")

    pf_sha = digest(out_profile)
    (FEET_POSE_DIR / "lily-feet-profile.toml").write_text(
        f'[[profiles]]\nfile = "{out_profile.name}"\nsha256 = "{pf_sha}"\n',
        encoding="utf-8",
    )
    return {
        "profileFile": out_profile.name,
        "profileSha256": pf_sha,
        "morphSha256": digest(out_morph),
        "skinIds": new_ids,
        "faceRows": len(face_rows),
    }


def _build_pack() -> dict:
    run("build", Path("src/Parts").resolve(), "--artifacts-path", ART, "-v:q")
    hkx_dir = FEET_GEO / "hkx"
    hkx_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(GEO / "hkx/skeleton.hkx", hkx_dir / "skeleton.hkx")

    spec_path = _spec_file()
    body_spec_path = _body_spec_file()
    out_5054 = WORK / "feet_export"
    if out_5054.exists():
        shutil.rmtree(out_5054)
    maps = WORK / "maps"
    src_mats = EXPORT.parent / "material"
    run(PARTS, "custom-pack", spec_path, BASE, FEET_GEO, maps, out_5054, src_mats)

    FEET_EXPORT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_5054 / f"lg_m_{FEET_SOURCE}.partsbnd.dcx", FEET_EXPORT / f"lg_m_{FEET_SOURCE}.partsbnd.dcx")

    FEET_MAT_DIR.mkdir(parents=True, exist_ok=True)
    fill_mat_path = FEET_MAT_DIR / f"{FEET_FILL_KEY}.matbin"
    hair_mat_path = FEET_MAT_DIR / f"{FEET_HAIR_KEY}.matbin"
    fill_mat_path.write_bytes(
        glow_matbin(FEET_FILL_KEY, color=(1.0, 1.0, 1.0), strength=FILL_FLOAT_1, halo=FILL_GLOW_SCALE)
    )
    hair_mat_path.write_bytes(
        glow_matbin(FEET_HAIR_KEY, color=(1.0, 1.0, 1.0), strength=HAIR_FLOAT_1, halo=HAIR_GLOW_SCALE)
    )
    (FEET_DIR / "skin.json").write_text(json.dumps(FEET_META, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Verify 5054 lg source pack.
    pre = FEET_CHECK / "pre"
    if pre.exists():
        shutil.rmtree(pre)
    run(PARTS, "custom-verify", spec_path, FEET_EXPORT, pre)

    # Remap lg (5054 -> 7904) and hd/bd/am (5050 -> 7904) with unique 7904 matbin keys.
    remapped = FEET_CHECK / "remapped"
    if remapped.exists():
        shutil.rmtree(remapped)
    mtd_map = {
        MATERIAL: f"{FEET_FILL_KEY}.matxml",
        HAIR_MATERIAL: f"{FEET_HAIR_KEY}.matxml",
    }
    run(PARTS, "custom-remap", spec_path, FEET_EXPORT, remapped, FEET_MODEL, json.dumps(mtd_map))
    run(PARTS, "custom-remap", body_spec_path, EXPORT, remapped, FEET_MODEL, json.dumps(mtd_map))
    post = FEET_CHECK / "post"
    if post.exists():
        shutil.rmtree(post)
    run(PARTS, "custom-verify", spec_path, remapped, post, FEET_MODEL, json.dumps(mtd_map))
    run(PARTS, "custom-verify", body_spec_path, remapped, post, FEET_MODEL, json.dumps(mtd_map))

    # Strict cross-check against Lily 7900 rig and all 4 part bone orders.
    lily_check = WORK / "check7900"
    if not (lily_check / "lg_m_7900.order.json").exists():
        lily_check = WORK / "decoded"
        ref_suffix = "5050"
    else:
        ref_suffix = "7900"
    for part in ("hd", "bd", "am", "lg"):
        feet_order = json.loads((post / f"{part}_m_{FEET_MODEL}.order.json").read_text("utf-8"))
        lily_order = json.loads((lily_check / f"{part}_m_{ref_suffix}.order.json").read_text("utf-8"))
        if feet_order != lily_order:
            raise ValueError(f"7904 {part} bone order does not match 7900 {part} bone order")
        if digest(post / f"{part}_m_{FEET_MODEL}.skeleton.hkx") != digest(lily_check / f"{part}_m_{ref_suffix}.skeleton.hkx"):
            raise ValueError(f"7904 {part} skeleton.hkx does not match 7900")

    lg_mats = json.loads((post / f"lg_m_{FEET_MODEL}.materials.json").read_text("utf-8"))
    if [m["Name"] for m in lg_mats] != ["Lily_StockingFoot", "Lily_InkStockingFoot"]:
        raise ValueError(f"Unexpected 7904 lg materials: {lg_mats}")
    if any(m["MTD"].lower() != f"{FEET_FILL_KEY}.matxml" for m in lg_mats):
        raise ValueError(f"Unexpected 7904 lg MTDs: {lg_mats}")

    seam = _check_seam(
        post / f"bd_m_{FEET_MODEL}.decoded",
        post / f"bd_m_{FEET_MODEL}.order.json",
        post / f"lg_m_{FEET_MODEL}.decoded",
        post / f"lg_m_{FEET_MODEL}.order.json",
    )
    print("Seam check (bd_m_7904 Down <-> lg_m_7904 StockingFoot):", seam)
    if seam["minNormalDot"] < 0.99 or seam["maxBoneWeightDiff"] > 0.01:
        raise ValueError(f"Seam mismatch between 7904 Down and 7904 StockingFoot: {seam}")

    pose_info = _build_pose_assets()
    info = {
        "model": FEET_MODEL,
        "source": FEET_SOURCE,
        "slot": FEET_SLOT,
        "name": FEET_NAME,
        "parts": ["hd", "bd", "am", "lg"],
        "materialKeys": {
            "fill": FEET_FILL_KEY,
            "hair": FEET_HAIR_KEY,
        },
        "materialSha256": {
            fill_mat_path.name: digest(fill_mat_path),
            hair_mat_path.name: digest(hair_mat_path),
        },
        "skeletonSha256": digest(post / f"lg_m_{FEET_MODEL}.skeleton.hkx"),
        "boneCount": len(json.loads((post / f"lg_m_{FEET_MODEL}.order.json").read_text("utf-8"))),
        "lgMaterials": lg_mats,
        "seam": seam,
        "pose": pose_info,
        "partSha256": {
            f"{part}_m_{FEET_MODEL}.partsbnd.dcx": digest(remapped / f"{part}_m_{FEET_MODEL}.partsbnd.dcx")
            for part in ("hd", "bd", "am", "lg")
        },
    }
    (FEET_DEST / "build.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return info


def _deploy_pose_profile() -> None:
    cfg_path = POSE / "config.toml"
    face_path = POSE / "expressions/faces.tsv"
    pf_src = FEET_POSE_DIR / f"{FEET_PROFILE_NAME}.json"
    pf_dst = POSE / f"{FEET_PROFILE_NAME}.json"
    morph_src = FEET_POSE_DIR / "expressions/lily-feet-morph.bin"
    morph_dst = POSE / FEET_MORPH_FILE
    shutil.copy2(pf_src, pf_dst)
    morph_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(morph_src, morph_dst)

    new_sha = digest(pf_dst)
    block = f'\n[[profiles]]\nfile = "{FEET_PROFILE_NAME}.json"\nsha256 = "{new_sha}"\n'.encode("utf-8")
    old_cfg = cfg_path.read_bytes()
    parsed = tomllib.loads(old_cfg.decode("utf-8-sig"))
    existing = [p for p in parsed["profiles"] if p["file"] == pf_dst.name]
    if existing:
        old_block = f'\n[[profiles]]\nfile = "{FEET_PROFILE_NAME}.json"\nsha256 = "{existing[0]["sha256"]}"\n'.encode("utf-8")
        if old_cfg.count(old_block) != 1:
            raise RuntimeError("Could not uniquely match existing Lily-Feet-7904 profile block in config.toml")
        new_cfg = old_cfg.replace(old_block, block, 1)
    else:
        if not old_cfg.endswith(b"\n"):
            old_cfg += b"\n"
        new_cfg = old_cfg + block
    if new_cfg != old_cfg:
        # Validate TOML before overwriting.
        tomllib.loads(new_cfg.decode("utf-8-sig"))
        cfg_path.write_bytes(new_cfg)

    rows = (FEET_POSE_DIR / "expressions/lily-feet-faces.tsv").read_text("utf-8").replace("\n", "\r\n").encode("utf-8")
    old_face = face_path.read_bytes()
    found = [ln for ln in old_face.splitlines() if FEET_MORPH_NAME.encode("utf-8") in ln.split(b"\t")[0].split(b",")]
    if found:
        if found != rows.splitlines():
            raise RuntimeError("Existing lily-feet rows in faces.tsv differ")
    else:
        if not old_face.endswith(b"\n"):
            old_face += b"\r\n"
        face_path.write_bytes(old_face + rows)


def _deploy() -> None:
    status = subprocess.check_output(["tasklist", "/FI", "IMAGENAME eq nightreign.exe", "/FO", "CSV", "/NH"])
    if b"nightreign.exe" in status.lower():
        raise RuntimeError("Exit nightreign.exe before deploying skins")

    index_path = USERSKINS / "user-skins.json"
    index = json.loads(index_path.read_text("utf-8-sig"))
    parts_out = USERSKINS / "content/parts"
    mats_out = USERSKINS / "materials"
    parts_out.mkdir(parents=True, exist_ok=True)
    mats_out.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()

    # 1. Remap and deploy Lily 7900 (no feet in bd, boots in lg, removable=false).
    lily_entry = next(s for s in index["skins"] if s["model"] == 7900 and s["source"] == 5050)
    lily_mtd_map = {
        MATERIAL: "q512rr9bzw4jgr.matxml",
        HAIR_MATERIAL: "qoddypb2oy51om.matxml",
    }
    lily_spec = {
        "Prefix": "Lily",
        "Carrier": "LilyMeshCarrier",
        "Model": "5050",
        "FillMaterial": MATERIAL,
        "HairMaterial": HAIR_MATERIAL,
        "FillStrength": FILL_FLOAT_1,
        "FillHalo": list(FILL_GLOW_SCALE),
        "HairStrength": HAIR_FLOAT_1,
        "HairHalo": list(HAIR_GLOW_SCALE),
        "HairAtlases": ["Bangs", "Hair", "Braid"],
        "UnchangedAtlases": ["Star"],
        "MetalAtlases": ["Gold"],
        "ClothParts": ["bd", "hd"],
    }
    lily_spec_path = WORK / "lily_spec.json"
    lily_spec_path.write_text(json.dumps(lily_spec, indent=2), encoding="utf-8")
    lily_remap = WORK / "lily_remap_7900"
    if lily_remap.exists():
        shutil.rmtree(lily_remap)
    run(PARTS, "custom-remap", lily_spec_path, EXPORT, lily_remap, 7900, json.dumps(lily_mtd_map))
    lily_files = []
    for part in ("hd", "bd", "am", "lg"):
        src = lily_remap / f"{part}_m_7900.partsbnd.dcx"
        for suffix in ("", "_l"):
            dst = parts_out / f"{part}_m_7900{suffix}.partsbnd.dcx"
            shutil.copy2(src, dst)
            lily_files.append(_file_entry(dst))
    lily_entry["files"] = lily_files
    lily_entry["print"] = _skin_print(lily_files)
    lily_entry["imported"] = now
    lily_entry["partInfo"] = {
        "hd": {"name": "裙装与双袖"},
        "bd": {"name": "面容发辫与身体"},
        "am": {"name": "头纱裙片与星饰"},
        "lg": {"name": "短靴", "removable": False},
    }

    # 2. Deploy Lily Feet 7904 (full 4-part set reusing 7900 hd/bd/am + 7904 StockingFoot lg).
    feet_files = []
    for part in ("hd", "bd", "am", "lg"):
        feet_src = FEET_CHECK / f"remapped/{part}_m_{FEET_MODEL}.partsbnd.dcx"
        for suffix in ("", "_l"):
            dst = parts_out / f"{part}_m_{FEET_MODEL}{suffix}.partsbnd.dcx"
            shutil.copy2(feet_src, dst)
            feet_files.append(_file_entry(dst))
    mats_reg = []
    for key in (FEET_FILL_KEY, FEET_HAIR_KEY):
        mat_src = FEET_MAT_DIR / f"{key}.matbin"
        mat_dst = mats_out / f"{key}.matbin"
        shutil.copy2(mat_src, mat_dst)
        mats_reg.append({
            "key": key,
            "shader": "C[AMSN]_Glow",
            "sha256": digest(mat_dst),
        })
    feet_entry = {
        "slot": FEET_SLOT,
        "model": FEET_MODEL,
        "name": FEET_NAME,
        "source": FEET_SOURCE,
        "hero": 5,
        "print": _skin_print(feet_files),
        "parts": ["hd", "bd", "am", "lg"],
        "imported": now,
        "files": feet_files,
        "materials": mats_reg,
        "partInfo": {
            "hd": {"name": "裙装与双袖"},
            "bd": {"name": "面容发辫与身体"},
            "am": {"name": "头纱裙片与星饰"},
            "lg": {"name": "丝袜脚", "removable": False},
        },
        "glow": True,
    }
    others = [s for s in index["skins"] if s["model"] != FEET_MODEL]
    if any(s["slot"] == FEET_SLOT for s in others):
        raise RuntimeError(f"Slot {FEET_SLOT} is already occupied by another skin")
    others.append(feet_entry)
    others.sort(key=lambda s: s["slot"])
    index["skins"] = others
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 3. Register Lily-Feet-7904 profile + morphs in SponsorPose.
    _deploy_pose_profile()
    print(f"Deployed 7900 (print={lily_entry['print']}) and 7904 full set (print={feet_entry['print']})")


def _render_compare() -> None:
    from PIL import Image, ImageDraw
    import math
    from lighting import _ALL_DIFFUSE, linear, srgb
    from preview import raster

    def load_meshes(items):
        out = []
        textures = {}
        for decoded_path, tex_dir in items:
            for name, vec, _bi, _bw, tri in _read_decoded(decoded_path):
                if name.startswith("Lily_Ink"):
                    continue
                pos = vec[:, :3].astype(np.float32)
                nrm = vec[:, 3:6].astype(np.float32)
                uv = vec[:, 6:8].astype(np.float32)
                if name not in textures:
                    dds = tex_dir / f"{name}.dds"
                    with Image.open(dds) as im:
                        arr = np.asarray(im.convert("RGB"))
                    atlas = name.removeprefix("Lily_").removesuffix("_D")
                    if atlas in _ALL_DIFFUSE:
                        lut = srgb(linear(np.arange(256)) / _ALL_DIFFUSE[atlas])
                        arr = lut[arr]
                    textures[name] = arr
                out.append((name, pos, nrm, uv, tri.astype(np.int32), False))
        return out, textures

    c7900 = WORK / "check7900"
    if not (c7900 / "bd_m_7900.decoded").exists():
        c7900 = WORK / "decoded"
        p7900 = "5050"
    else:
        p7900 = "7900"
    pf = FEET_CHECK / "post"

    def render_panel(loaded, yaw_deg, pitch_deg, y_lo, y_hi, w=680, h=760, title=""):
        meshes, textures = loaded
        ya, pa = math.radians(yaw_deg), math.radians(pitch_deg)
        ry = np.array([[math.cos(ya), 0, math.sin(ya)], [0, 1, 0], [-math.sin(ya), 0, math.cos(ya)]], np.float32)
        rx = np.array([[1, 0, 0], [0, math.cos(pa), -math.sin(pa)], [0, math.sin(pa), math.cos(pa)]], np.float32)
        rot = rx @ ry
        color = np.full((h, w, 3), (242, 240, 245), np.uint8)
        depth = np.full((h, w), np.inf, np.float32)
        span = y_hi - y_lo
        scale = (h * 0.84) / span
        cy = (y_lo + y_hi) * 0.5
        light_dir = np.array([0.32, 0.45, -0.84], np.float32)
        light_dir /= np.linalg.norm(light_dir)
        for name, pos, nrm, uv, tri, cull in meshes:
            py = pos[:, 1]
            keep = (py[tri].max(1) >= y_lo - 0.12) & (py[tri].min(1) <= y_hi + 0.12)
            if not keep.any():
                continue
            rp = (pos - np.array([0.0, cy, 0.0], np.float32)) @ rot.T
            rn = nrm @ rot.T
            pts = np.empty_like(rp)
            pts[:, 0] = rp[:, 0] * scale + w * 0.5
            pts[:, 1] = -rp[:, 1] * scale + h * 0.5
            pts[:, 2] = -rp[:, 2]
            lit_1 = (0.72 + 0.28 * np.maximum(0.0, -(rn @ light_dir))).astype(np.float32)
            if cull:
                lit_1 = np.ones_like(lit_1)
            lit = np.repeat(lit_1[:, None], 3, axis=1)
            raster(pts, lit, uv, tri[keep], textures[name], color, depth, cull=cull)
        pil = Image.fromarray(color)
        if title:
            ImageDraw.Draw(pil).text((16, 12), title, fill=(32, 26, 40))
        return pil

    boots = load_meshes([(c7900 / f"bd_m_{p7900}.decoded", c7900), (c7900 / f"lg_m_{p7900}.decoded", c7900)])
    feet = load_meshes([(c7900 / f"bd_m_{p7900}.decoded", c7900), (pf / f"lg_m_{FEET_MODEL}.decoded", pf)])
    p1 = render_panel(boots, 200, 14, -0.02, 0.46, title="7900 bd + 7900 lg (Boots only, 3/4 front)")
    p2 = render_panel(boots, 270, 8, -0.02, 0.46, title="7900 bd + 7900 lg (Boots only, side)")
    p3 = render_panel(feet, 200, 14, -0.02, 0.46, title="7900 bd + 7904 lg (Stocking feet, 3/4 front)")
    p4 = render_panel(feet, 270, 8, -0.02, 0.46, title="7900 bd + 7904 lg (Stocking feet, side)")
    canvas = Image.new("RGB", (680 * 2, 760 * 2), (255, 255, 255))
    canvas.paste(p1, (0, 0))
    canvas.paste(p2, (680, 0))
    canvas.paste(p3, (0, 760))
    canvas.paste(p4, (680, 760))
    out = Path("temp/lily_mutex_decoded_verify.png")
    canvas.save(out)
    print("Saved comparison render:", out.resolve())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deploy", action="store_true")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    info = _build_pack()
    print(json.dumps(info, ensure_ascii=False, indent=2))
    if args.deploy:
        _deploy()
    if args.render:
        _render_compare()


if __name__ == "__main__":
    main()
