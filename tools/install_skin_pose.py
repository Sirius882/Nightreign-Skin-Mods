#!/usr/bin/env python3
"""Slot-aware installer for Nightreign custom skin physics and facial assets.

Reads <DATA>/Skins/_user/user-skins.json to detect each skin's actual slot/model
(supports 10-slot 7900-7909, 30-slot 7900-7929, or arbitrary slots), patches
skinIds inside both <Prefix>-<model>.json and expressions/<tag>-morph.bin
(offset 0x90), safely merges config.toml and expressions/faces.tsv, and
optionally registers the 15-expression switcher in WardrobePanel menu.tsv.

Requires Python 3.11+ (uses stdlib only; no third-party dependencies).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

if sys.version_info < (3, 11):
    raise SystemExit("需要 Python 3.11 或更高版本。")

import tomllib


MORPH_HEADER = struct.Struct("<8s15i6f5i32s")
MORPH_MESH = struct.Struct("<iiiii")
MORPH_KEY = struct.Struct("<128sII")
MORPH_CLIP = struct.Struct("<32s4I")
SKIN_IDS_OFFSET = MORPH_HEADER.size  # 144 == 0x90
SKIN_IDS_COUNT = 10
EXPECTED_SCHEMA_CFG = "EldenNR.PoseRetarget.Config.v1"
EXPECTED_SCHEMA_PROFILE = "EldenNR.PoseRetarget.Profile.v1"


@dataclass(frozen=True)
class SkinSpec:
    key: str
    display_name: str
    source: int
    prefix: str
    tag: str
    folder: str
    dist_rel: str
    legacy_names: tuple[str, ...] = ()


SPECS = (
    SkinSpec("lily", "莉莉", 5050, "Lily", "lily", "莉莉", "dist/dynamic/pose-retarget", ("莉莉·精调",)),
    SkinSpec("peach", "蜜桃冰", 5051, "Peach", "peach", "蜜桃冰", "dist/peach/pose-retarget"),
    SkinSpec("astarion", "阿斯代伦", 5052, "Astarion", "astarion", "阿斯代伦", "dist/astarion/pose-retarget"),
)
SPEC_BY_KEY = {s.key: s for s in SPECS}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def game_running() -> bool:
    if os.name != "nt":
        return False
    out = subprocess.check_output(
        ["tasklist", "/FI", "IMAGENAME eq nightreign.exe", "/FO", "CSV", "/NH"],
        stderr=subprocess.DEVNULL,
    )
    return b"nightreign.exe" in out.lower()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".nrskin_", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def resolve_data_dir(data_arg: str | None, root_arg: str | None) -> Path:
    raw = data_arg or root_arg
    if not raw:
        if sys.stdin.isatty():
            raw = input("请输入基米包 / NRChimi 根目录（或 Launcher\\App\\Data 目录）路径: ").strip()
        else:
            raise RuntimeError("请通过 --data 或 --root 指定基米包目录。")
    raw = raw.strip().strip('"').strip("'")
    if not raw:
        raise RuntimeError("未提供路径。")
    base = Path(raw).expanduser().resolve()
    candidates = [
        base,
        base / "Launcher" / "App" / "Data",
        base / "App" / "Data",
        base / "Data",
    ]
    for cand in candidates:
        if (cand / "Skins" / "_user" / "user-skins.json").is_file():
            return cand
    raise RuntimeError(f"在 {base} 下未找到 Skins\\_user\\user-skins.json，请确认路径是否正确。")


def find_template_dir(spec: SkinSpec, base_dir: Path) -> Path | None:
    candidates = [
        base_dir / "pose-retarget",
        base_dir.parent / spec.dist_rel,
    ]
    for cand in candidates:
        if not cand.is_dir():
            continue
        jsons = sorted(cand.glob(f"{spec.prefix}-*.json"))
        morph = cand / "expressions" / f"{spec.tag}-morph.bin"
        faces = cand / "expressions" / f"{spec.tag}-faces.tsv"
        if len(jsons) == 1 and morph.is_file() and faces.is_file():
            return cand
    return None


def find_skin_dir(spec: SkinSpec, base_dir: Path) -> Path | None:
    dist_parent = Path(spec.dist_rel).parent
    candidates = [
        base_dir / spec.folder,
        base_dir.parent / dist_parent / spec.folder,
    ]
    for cand in candidates:
        if cand.is_dir() and (cand / "parts").is_dir():
            return cand
    return None


def load_expected_materials(spec: SkinSpec, base_dir: Path) -> set[str]:
    skin_dir = find_skin_dir(spec, base_dir)
    if skin_dir is None:
        return set()
    mat_dir = skin_dir / "material"
    if not mat_dir.is_dir():
        return set()
    return {sha256_file(p).lower() for p in sorted(mat_dir.glob("*.matbin"))}


def _format_entries(entries: list[dict]) -> str:
    return ", ".join(
        f"「{s.get('name', '?')}」(slot={s.get('slot')}, model={s.get('model')})"
        for s in entries
    )


def match_skin_entry(
    spec: SkinSpec,
    skins_list: list[dict],
    expected_mats: set[str],
) -> tuple[dict | None, list[str]]:
    """Match a skin inside user-skins.json, disambiguating shared source IDs (e.g. 5050)."""
    by_source = [s for s in skins_list if s.get("source") == spec.source]
    if not by_source:
        return None, []

    if expected_mats:
        by_mat = [
            s
            for s in by_source
            if expected_mats <= {(m.get("sha256") or "").lower() for m in (s.get("materials") or [])}
        ]
        if len(by_mat) == 1:
            notes = []
            if len(by_source) > 1:
                notes.append(
                    f"[{spec.display_name}] 检测到多个 source={spec.source} 条目，"
                    f"已通过材质 SHA-256 精确匹配到「{by_mat[0].get('name')}」（model={by_mat[0].get('model')}）。"
                )
            return by_mat[0], notes
        if len(by_mat) > 1:
            raise RuntimeError(
                f"user-skins.json 中存在多个 {spec.display_name}（材质一致）条目: {_format_entries(by_mat)}，请先在启动器删除重复卡片。"
            )

    by_name = [s for s in by_source if s.get("name") == spec.display_name]
    if not by_name and spec.legacy_names:
        by_name = [s for s in by_source if s.get("name") in spec.legacy_names]
    if len(by_name) == 1:
        notes = []
        if len(by_source) > 1:
            notes.append(
                f"[{spec.display_name}] 检测到多个 source={spec.source} 条目，"
                f"已按名称匹配到「{by_name[0].get('name')}」（model={by_name[0].get('model')}）。"
            )
        return by_name[0], notes
    if len(by_name) > 1:
        raise RuntimeError(
            f"user-skins.json 中存在多个名为「{by_name[0].get('name')}」且 source={spec.source} 的条目: {_format_entries(by_name)}，请先去重。"
        )

    if len(by_source) == 1:
        cand = by_source[0]
        entry_mats = {(m.get("sha256") or "").lower() for m in (cand.get("materials") or []) if m.get("sha256")}
        if expected_mats and entry_mats and not (expected_mats & entry_mats):
            return None, [
                f"[{spec.display_name}] 仅发现 source={spec.source} 的「{cand.get('name')}」，"
                f"但名称和材质均不匹配，已跳过以免误改其他皮肤。"
            ]
        return cand, []

    raise RuntimeError(
        f"user-skins.json 中存在多个 source={spec.source} 条目（{_format_entries(by_source)}），"
        f"且无法通过材质哈希或名称（{spec.display_name}）唯一匹配 {spec.display_name}。"
        f"请在启动器保留原皮肤名「{spec.display_name}」或移除冲突卡片后重试。"
    )


def compute_skin_ids(slot: int) -> list[int]:
    if slot < 0 or slot >= 100:
        raise RuntimeError(f"异常槽位号: {slot}")
    return [1720000 + 100 * hero + (slot + 1) for hero in range(10)]


def parse_and_patch_morph(raw: bytes, expected_tag: str, target_ids: list[int]) -> tuple[bytes, list[str]]:
    if len(raw) < SKIN_IDS_OFFSET + SKIN_IDS_COUNT * 4:
        raise RuntimeError(f"{expected_tag}-morph.bin 文件过短（{len(raw)} 字节）")
    vals = MORPH_HEADER.unpack_from(raw, 0)
    magic, version, nk, nc, nm = vals[:5]
    num_ids = vals[24]
    tag = vals[27].split(b"\x00", 1)[0].decode("ascii", errors="strict")
    if magic != b"NRMORPH2" or version != 2:
        raise RuntimeError(f"不支持的表情二进制格式: magic={magic!r}, version={version}")
    if num_ids != SKIN_IDS_COUNT:
        raise RuntimeError(f"期望 10 个 skinIds，实际为 {num_ids}")
    if tag != expected_tag:
        raise RuntimeError(f"表情资源标签不匹配: 期望 {expected_tag!r}，实际 {tag!r}")
    old_ids = list(struct.unpack_from(f"<{SKIN_IDS_COUNT}I", raw, SKIN_IDS_OFFSET))
    old_slot_id = old_ids[0] - 1720000
    if not (1 <= old_slot_id <= 99) or any(v != 1720000 + 100 * i + old_slot_id for i, v in enumerate(old_ids)):
        raise RuntimeError(f"表情二进制偏移 0x90 处原 ID 异常: {old_ids}")

    patched = bytearray(raw)
    struct.pack_into(f"<{SKIN_IDS_COUNT}I", patched, SKIN_IDS_OFFSET, *target_ids)
    patched_bytes = bytes(patched)

    # Readback verify
    check_ids = list(struct.unpack_from(f"<{SKIN_IDS_COUNT}I", patched_bytes, SKIN_IDS_OFFSET))
    if check_ids != target_ids:
        raise RuntimeError("表情二进制回读校验失败")
    if patched_bytes[:SKIN_IDS_OFFSET] != raw[:SKIN_IDS_OFFSET] or (
        patched_bytes[SKIN_IDS_OFFSET + 40:] != raw[SKIN_IDS_OFFSET + 40:]
    ):
        raise RuntimeError("表情二进制非 ID 区域被意外修改")

    clip_off = SKIN_IDS_OFFSET + num_ids * 4 + nm * MORPH_MESH.size + nk * 4 + nk * MORPH_KEY.size
    clips = []
    for i in range(nc):
        cname = MORPH_CLIP.unpack_from(patched_bytes, clip_off + i * MORPH_CLIP.size)[0]
        clips.append(cname.split(b"\x00", 1)[0].decode("utf-8"))
    return patched_bytes, clips


def patch_profile_json(raw: bytes, prefix: str, model: int, target_ids: list[int]) -> tuple[str, bytes]:
    data = json.loads(raw.decode("utf-8-sig"))
    if data.get("schema") != EXPECTED_SCHEMA_PROFILE:
        raise RuntimeError(f"不支持的物理配置 schema: {data.get('schema')!r}")
    name = f"{prefix}-{model}"
    data["name"] = name
    data["skinIds"] = target_ids
    out = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    # Readback check
    verify = json.loads(out.decode("utf-8"))
    if verify["name"] != name or verify["skinIds"] != target_ids:
        raise RuntimeError(f"物理配置回读校验失败: {name}")
    return f"{name}.json", out


def check_skin_materials(data_dir: Path, entry: dict, spec: SkinSpec) -> list[str]:
    warnings: list[str] = []
    mats = entry.get("materials") or []
    glow = bool(entry.get("glow"))
    part_info = entry.get("partInfo") or {}
    if not mats:
        if not glow:
            warnings.append(
                f"[{spec.display_name}] 警告：user-skins.json 中未登记自定义材质且 glow=false。"
                f"如果你导入的是旧版 v1 压缩包，进游戏后模型会完全隐身！"
                f"请在启动器删除旧卡片后重新导入新版完整目录（包含 parts/、material/、skin.json）。"
            )
        else:
            warnings.append(
                f"[{spec.display_name}] 提示：user-skins.json 中无 materials 记录（glow=true），"
                f"可能是手动替换内置材质修复过的旧版 v1。"
            )
    else:
        mat_dir = data_dir / "Skins" / "_user" / "materials"
        for row in mats:
            key = row.get("key", "")
            expected = (row.get("sha256") or "").lower()
            mp = mat_dir / f"{key}.matbin"
            if not mp.is_file():
                warnings.append(f"[{spec.display_name}] 缺少材质文件: {mp}（模型可能隐身或贴图异常）")
            elif expected and sha256_file(mp).lower() != expected:
                warnings.append(f"[{spec.display_name}] 材质文件校验不一致: {mp}")
    if not part_info:
        warnings.append(f"[{spec.display_name}] 提示：缺少 partInfo 部位名称（可在新版重新导入以显示完整部位标签）。")
    return warnings


def merge_config_toml(raw: bytes, updates: dict[str, str]) -> bytes:
    """Insert or update [[profiles]] entries while preserving existing comments/format."""
    text = raw.decode("utf-8-sig")
    parsed = tomllib.loads(text)
    if parsed.get("schema") != EXPECTED_SCHEMA_CFG:
        raise RuntimeError(f"不支持的 config.toml schema: {parsed.get('schema')!r}")
    if not parsed.get("enabled"):
        raise RuntimeError("目标 config.toml 中 enabled 不为 true，请先在启动器启用 SponsorPose。")

    newline = "\r\n" if "\r\n" in text else "\n"
    for filename, digest in updates.items():
        pattern = re.compile(
            r"^\[\[profiles\]\][ \t]*\r?\nfile[ \t]*=[ \t]*\""
            + re.escape(filename)
            + r"\"[ \t]*\r?\nsha256[ \t]*=[ \t]*\"[0-9a-fA-F]+\"[ \t]*$",
            re.MULTILINE,
        )
        block = f'[[profiles]]{newline}file = "{filename}"{newline}sha256 = "{digest}"'
        matches = list(pattern.finditer(text))
        if len(matches) == 1:
            text = pattern.sub(lambda _: block, text, count=1)
        elif len(matches) > 1:
            raise RuntimeError(f"config.toml 中存在多个重复的 {filename} 条目，请先手动去重。")
        else:
            existing_files = [row.get("file") for row in parsed.get("profiles", [])]
            if filename in existing_files:
                raise RuntimeError(f"config.toml 已含 {filename} 但格式非标准三行块，请手动更新其 sha256。")
            if not text.endswith("\n"):
                text += newline
            text += newline + block + newline

    after = tomllib.loads(text)
    files = [row["file"] for row in after.get("profiles", [])]
    if len(files) != len(set(files)):
        raise RuntimeError("合并后 config.toml 出现重复 profile。")
    by_file = {row["file"]: row["sha256"].lower() for row in after["profiles"]}
    for filename, digest in updates.items():
        if by_file.get(filename) != digest.lower():
            raise RuntimeError(f"config.toml 回读校验失败: {filename}")
    return text.encode("utf-8")


def merge_faces_tsv(raw: bytes, tag_rows: dict[str, list[str]]) -> bytes:
    """Merge per-tag facial event rows (UTF-8 no BOM + CRLF) without touching other tags."""
    existing_lines = raw.decode("utf-8-sig").splitlines()
    for tag, canonical in tag_rows.items():
        # Fast-path idempotency check
        matched_raw = [ln for ln in existing_lines if tag in ln.split("\t")[0].split(",")]
        if matched_raw == canonical:
            continue
        cleaned: list[str] = []
        for ln in existing_lines:
            if not ln:
                continue
            cols = ln.split("\t")
            tags = cols[0].split(",")
            if tag in tags:
                rest = [t for t in tags if t != tag]
                if rest:
                    cols[0] = ",".join(rest)
                    cleaned.append("\t".join(cols))
            else:
                cleaned.append(ln)
        cleaned.extend(canonical)
        existing_lines = cleaned
    out_text = "\r\n".join(existing_lines) + "\r\n"
    return out_text.encode("utf-8")


def merge_menu_tsv(raw: bytes, menu_entries: list[tuple[int, int, str, list[str]]]) -> bytes:
    """Merge WardrobePanel expressions/menu.tsv rows (UTF-8 no BOM + CRLF)."""
    lines = [ln for ln in raw.decode("utf-8-sig").splitlines() if ln.strip()]
    used_keys = {}
    for ln in lines:
        cols = ln.split("\t")
        if len(cols) >= 3:
            used_keys[cols[0]] = cols[2]

    for model, base_skin_id, tag, clips in menu_entries:
        model_s = str(model)
        salt = 0
        while True:
            seed = f"nrskin:{tag}:{model}:{base_skin_id}" + (f":{salt}" if salt else "")
            menu_key = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
            if not any(k != model_s and v == menu_key for k, v in used_keys.items()):
                break
            salt += 1
        row = "\t".join([model_s, str(base_skin_id), menu_key, str(len(clips)), *clips])
        idx = next((i for i, ln in enumerate(lines) if ln.split("\t")[0] == model_s), None)
        if idx is not None:
            if lines[idx] == row:
                continue
            # Keep existing key if same model already has identical clip columns
            old_cols = lines[idx].split("\t")
            if len(old_cols) >= 4 and old_cols[1] == str(base_skin_id) and old_cols[3:] == [str(len(clips)), *clips]:
                continue
            lines[idx] = row
        else:
            lines.append(row)
        used_keys[model_s] = menu_key
    return ("\r\n".join(lines) + "\r\n").encode("utf-8")


def backup_files(backup_root: Path, files: list[Path], base_dir: Path) -> Path | None:
    existing = [p for p in files if p.is_file()]
    if not existing:
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest_dir = backup_root / stamp
    for p in existing:
        try:
            rel = p.relative_to(base_dir)
        except ValueError:
            rel = Path(p.name)
        target = dest_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    return dest_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="按实际槽位自动安装/校验黑夜君临自制皮肤的物理与表情数据。")
    parser.add_argument("--data", help="基米包 Launcher\\App\\Data 目录路径")
    parser.add_argument("--root", help="基米包根目录路径")
    parser.add_argument("--skin", default="all", help="要处理的皮肤: all, lily, peach, astarion（逗号分隔）")
    parser.add_argument("--check", action="store_true", help="仅只读校验，不写入任何文件")
    parser.add_argument("--dry-run", action="store_true", help="预览将要写入的改动，不落盘")
    parser.add_argument("--no-menu", action="store_true", help="不修改 WardrobePanel expressions/menu.tsv")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    data_dir = resolve_data_dir(args.data, args.root)
    pose_dir = data_dir / "Runtime" / "Native" / "SponsorPose" / "pose-retarget"
    expr_dir = pose_dir / "expressions"
    cfg_path = pose_dir / "config.toml"
    faces_path = expr_dir / "faces.tsv"
    menu_path = data_dir / "Runtime" / "Native" / "WardrobePanel" / "WardrobePanel" / "expressions" / "menu.tsv"
    index_path = data_dir / "Skins" / "_user" / "user-skins.json"

    for req in (index_path, cfg_path, faces_path):
        if not req.is_file():
            raise RuntimeError(f"缺少必要文件: {req}")

    if args.skin == "all":
        selected = [s for s in SPECS if find_template_dir(s, script_dir) is not None]
        if not selected:
            raise RuntimeError("当前目录下未发现任何可用的皮肤物理/表情模板（pose-retarget）。")
    else:
        keys = [k.strip().lower() for k in args.skin.split(",") if k.strip()]
        unknown = [k for k in keys if k not in SPEC_BY_KEY]
        if unknown:
            raise RuntimeError(f"未知皮肤名: {unknown}（可选: {', '.join(SPEC_BY_KEY)}）")
        selected = [SPEC_BY_KEY[k] for k in keys]

    index = json.loads(index_path.read_text("utf-8-sig"))
    skins_list = index.get("skins", [])
    cfg_raw = cfg_path.read_bytes()
    cfg_parsed = tomllib.loads(cfg_raw.decode("utf-8-sig"))
    faces_raw = faces_path.read_bytes()
    menu_raw = menu_path.read_bytes() if (not args.no_menu and menu_path.is_file()) else None

    file_writes: dict[Path, bytes] = {}
    toml_updates: dict[str, str] = {}
    tag_rows: dict[str, list[str]] = {}
    menu_entries: list[tuple[int, int, str, list[str]]] = []
    warnings: list[str] = []
    summary_lines: list[str] = []
    target_id_map: dict[str, set[int]] = {}
    active_files: set[str] = set()
    active_source_prefixes: dict[str, SkinSpec] = {}
    found_any = False

    for spec in selected:
        tmpl = find_template_dir(spec, script_dir)
        if tmpl is None:
            raise RuntimeError(f"未找到 {spec.display_name} 的模板目录（pose-retarget）。")
        expected_mats = load_expected_materials(spec, script_dir)
        entry, match_notes = match_skin_entry(spec, skins_list, expected_mats)
        warnings.extend(match_notes)
        if entry is None:
            if args.skin == "all" and len(selected) > 1:
                if not match_notes:
                    warnings.append(f"[{spec.display_name}] 未在 user-skins.json 中找到 source={spec.source}，已跳过。")
                continue
            detail = ("；" + " ".join(match_notes)) if match_notes else ""
            raise RuntimeError(
                f"未在 {index_path} 中找到 {spec.display_name}（source={spec.source}）{detail}。"
                f"请先在启动器导入 {spec.folder} 目录。"
            )
        found_any = True
        slot = int(entry["slot"])
        model = int(entry["model"])
        if model != 7900 + slot:
            warnings.append(f"[{spec.display_name}] 注意：model={model} 与 7900+slot({7900+slot}) 不一致，按 slot={slot} 计算 skinIds。")
        target_ids = compute_skin_ids(slot)

        warnings.extend(check_skin_materials(data_dir, entry, spec))

        src_json = next(tmpl.glob(f"{spec.prefix}-*.json"))
        src_morph = tmpl / "expressions" / f"{spec.tag}-morph.bin"
        src_faces = tmpl / "expressions" / f"{spec.tag}-faces.tsv"

        prof_name, patched_json = patch_profile_json(src_json.read_bytes(), spec.prefix, model, target_ids)
        patched_morph, clips = parse_and_patch_morph(src_morph.read_bytes(), spec.tag, target_ids)
        prof_sha = sha256_bytes(patched_json)

        target_id_map[prof_name] = set(target_ids)
        active_files.add(prof_name)
        active_source_prefixes[prof_name] = spec

        prof_path = pose_dir / prof_name
        morph_path = expr_dir / f"{spec.tag}-morph.bin"
        if not prof_path.is_file() or prof_path.read_bytes() != patched_json:
            file_writes[prof_path] = patched_json
        if not morph_path.is_file() or morph_path.read_bytes() != patched_morph:
            file_writes[morph_path] = patched_morph

        toml_updates[prof_name] = prof_sha
        tag_rows[spec.tag] = [ln for ln in src_faces.read_text("utf-8-sig").splitlines() if ln]
        menu_entries.append((model, target_ids[0], spec.tag, clips))
        summary_lines.append(
            f"  - {spec.display_name}: slot={slot}, model={model}, skinIds={target_ids[0]}..{target_ids[-1]}, profile={prof_name}"
        )

    if not found_any:
        raise RuntimeError("user-skins.json 中未匹配到任何已导入的目标皮肤。")

    # Detect skinIds collisions and stale orphaned entries for the same prefix
    for row in cfg_parsed.get("profiles", []):
        rf = row["file"]
        rp = pose_dir / rf
        if rf in active_files:
            continue
        if not rp.is_file():
            continue
        try:
            other_ids = set(json.loads(rp.read_text("utf-8-sig")).get("skinIds", []))
        except Exception:
            continue
        for mine_name, mine_ids in target_id_map.items():
            if other_ids & mine_ids:
                raise RuntimeError(
                    f"skinIds 冲突：{mine_name} 与现有配置 {rf} 重叠 ID {sorted(other_ids & mine_ids)}。"
                    f"请先检查 {cfg_path}。"
                )
        for mine_name, spec in active_source_prefixes.items():
            if rf.startswith(f"{spec.prefix}-") and rf.endswith(".json"):
                warnings.append(
                    f"[{spec.display_name}] 检测到旧槽位条目 {rf} 仍在 config.toml 中（当前实际槽位为 {mine_name}），"
                    f"如不再使用请手动移除旧条目以免混淆。"
                )

    new_cfg = merge_config_toml(cfg_raw, toml_updates)
    if new_cfg != cfg_raw:
        file_writes[cfg_path] = new_cfg

    new_faces = merge_faces_tsv(faces_raw, tag_rows)
    if new_faces != faces_raw:
        file_writes[faces_path] = new_faces

    if menu_raw is not None:
        new_menu = merge_menu_tsv(menu_raw, menu_entries)
        if new_menu != menu_raw:
            file_writes[menu_path] = new_menu
    elif not args.no_menu:
        warnings.append(f"提示：未找到衣柜表情菜单 {menu_path}，已跳过可选的 menu.tsv 登记。")

    print(f"目标数据目录: {data_dir}")
    print("匹配到的皮肤:")
    for ln in summary_lines:
        print(ln)

    if warnings:
        print("\n检查提示:")
        for w in warnings:
            print("  " + w)

    if not file_writes:
        print("\n状态: 已全部就绪，无需修改任何文件。")
        return 0

    print("\n待写入文件:")
    for p in sorted(file_writes):
        print(f"  - {p.relative_to(data_dir)} ({len(file_writes[p])} bytes)")

    if args.check:
        print("\n[只读校验] 发现待更新项。")
        return 2
    if args.dry_run:
        print("\n[演练模式] 未写入任何文件。")
        return 0

    if game_running():
        raise RuntimeError("检测到 nightreign.exe 正在运行，请先退出游戏再执行安装。")

    backup_root = data_dir / "Runtime" / "Native" / "SponsorPose" / "_nrskin_backup"
    backup_dir = backup_files(backup_root, list(file_writes.keys()), data_dir)
    for path, content in file_writes.items():
        atomic_write(path, content)
    # Readback verify
    for path, content in file_writes.items():
        if path.read_bytes() != content:
            raise RuntimeError(f"写入后校验失败: {path}")

    if backup_dir:
        print(f"\n已备份原文件至: {backup_dir}")
    print("完成！所有物理配置、表情二进制、config.toml、faces.tsv" + (" 和 menu.tsv" if menu_path in file_writes else "") + " 已同步并通过回读校验。")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\n[错误] {exc}", file=sys.stderr)
        raise SystemExit(1)
