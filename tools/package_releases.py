#!/usr/bin/env python3
"""Package complete launcher-importable v2 release archives (.7z) with slot-aware installer."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import sys
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
RELEASES = ROOT / "releases"
STAGE = ROOT / "temp" / "release_stage"
INSTALLER = ROOT / "tools" / "install_skin_pose.py"
BAT = ROOT / "tools" / "安装物理和表情.bat"


@dataclass(frozen=True)
class ReleaseItem:
    key: str
    archive_name: str
    display_name: str
    skin_dir: Path
    pose_dir: Path
    profile_glob: str
    tag: str
    build_json: Path


ITEMS = (
    ReleaseItem(
        "lily",
        "莉莉-v2.7z",
        "莉莉",
        ROOT / "dist" / "dynamic" / "莉莉",
        ROOT / "dist" / "dynamic" / "pose-retarget",
        "Lily-*.json",
        "lily",
        ROOT / "dist" / "dynamic" / "build.json",
    ),
    ReleaseItem(
        "peach",
        "蜜桃冰-v2.7z",
        "蜜桃冰",
        ROOT / "dist" / "peach" / "蜜桃冰",
        ROOT / "dist" / "peach" / "pose-retarget",
        "Peach-*.json",
        "peach",
        ROOT / "dist" / "peach" / "build.json",
    ),
    ReleaseItem(
        "astarion",
        "阿斯代伦-v2.7z",
        "阿斯代伦",
        ROOT / "dist" / "astarion" / "阿斯代伦",
        ROOT / "dist" / "astarion" / "pose-retarget",
        "Astarion-*.json",
        "astarion",
        ROOT / "dist" / "astarion" / "build.json",
    ),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_7z() -> str:
    for cand in (
        shutil.which("7z"),
        r"C:\Program Files\7-Zip\7z.exe",
        r"C:\Program Files (x86)\7-Zip\7z.exe",
    ):
        if cand and Path(cand).is_file():
            return cand
    raise RuntimeError("未找到 7z.exe，请安装 7-Zip。")


def make_readme(item: ReleaseItem) -> str:
    return (
        f"{item.display_name}（v2 完整修复版）安装说明\r\n"
        "========================================\r\n"
        "\r\n"
        "本版已修复 v1 的两个问题：\r\n"
        "1. 随包附带完整的 parts/、material/*.matbin 与 skin.json，\r\n"
        "   导入启动器后不会再缺失自定义材质导致模型隐身。\r\n"
        "2. 附带自动槽位适配脚本 install_skin_pose.py，\r\n"
        "   会按你本机 user-skins.json 的实际 slot/model 自动改写物理 JSON 与表情 BIN（偏移 0x90）中的 skinIds，\r\n"
        "   并安全合并 config.toml、expressions/faces.tsv 和衣柜表情菜单 menu.tsv。\r\n"
        "\r\n"
        "安装步骤（请先退出游戏）\r\n"
        "------------------------\r\n"
        "1. 解压本压缩包到任意目录。\r\n"
        f"2. 如果之前导入过旧版 v1 卡片，请先在启动器里删除旧卡片。\r\n"
        f"3. 在启动器里导入完整文件夹「{item.skin_dir.name}」（里面必须同时有 parts/、material/、skin.json）。\r\n"
        "4. 双击运行「安装物理和表情.bat」，按提示输入你的基米包 / NRChimi 根目录路径\r\n"
        "   （也可以直接把文件夹拖进命令行窗口再回车；命令行可运行：\r\n"
        f"   python -B -X utf8 install_skin_pose.py --root \"<基米包根目录>\"）。\r\n"
        "5. 启动游戏即可生效（物理、15 组自动表情、衣柜「调整」页表情切换）。\r\n"
        "\r\n"
        "注意事项\r\n"
        "--------\r\n"
        "- 脚本仅需 Python 3.11+，无第三方依赖；运行前会自动备份原 config.toml / faces.tsv / menu.tsv。\r\n"
        "- 不会改动共用的 events.tsv，也不会覆盖其他皮肤的物理/表情条目。\r\n"
        "- 若基米包或启动器更新后重置了 config.toml / faces.tsv，重新双击运行「安装物理和表情.bat」补回即可。\r\n"
        "- 若不想修改衣柜表情菜单 menu.tsv，可在命令行加上 --no-menu。\r\n"
    )


def verify_item(item: ReleaseItem) -> None:
    build = json.loads(item.build_json.read_text("utf-8-sig"))
    parts_dir = item.skin_dir / "parts"
    mat_dir = item.skin_dir / "material"
    skin_json = item.skin_dir / "skin.json"
    if not skin_json.is_file():
        raise RuntimeError(f"缺少 {skin_json}")
    if build.get("skinJson") and sha256(skin_json) != build["skinJson"]:
        raise RuntimeError(f"skin.json 校验失败: {skin_json}")
    for fn, exp in build["sha256"].items():
        fp = parts_dir / fn
        if not fp.is_file() or sha256(fp) != exp:
            raise RuntimeError(f"parts 校验失败: {fp}")
    for fn, exp in build["materials"].items():
        mp = mat_dir / fn
        if not mp.is_file() or sha256(mp) != exp:
            raise RuntimeError(f"material 校验失败: {mp}")


def main() -> int:
    seven_zip = find_7z()
    targets = sys.argv[1:] or [i.key for i in ITEMS]
    selected = [i for i in ITEMS if i.key in targets]
    if not selected:
        raise RuntimeError(f"未匹配到打包目标: {targets}")

    RELEASES.mkdir(parents=True, exist_ok=True)
    if STAGE.exists():
        shutil.rmtree(STAGE)

    for item in selected:
        verify_item(item)
        box = STAGE / item.key
        shutil.copytree(item.skin_dir, box / item.skin_dir.name)

        pose_out = box / "pose-retarget"
        expr_out = pose_out / "expressions"
        expr_out.mkdir(parents=True, exist_ok=True)
        prof = next(item.pose_dir.glob(item.profile_glob))
        shutil.copy2(prof, pose_out / prof.name)
        shutil.copy2(item.pose_dir / "expressions" / f"{item.tag}-morph.bin", expr_out / f"{item.tag}-morph.bin")
        shutil.copy2(item.pose_dir / "expressions" / f"{item.tag}-faces.tsv", expr_out / f"{item.tag}-faces.tsv")
        shutil.copy2(INSTALLER, box / INSTALLER.name)
        bat_bytes = BAT.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n").replace(b"\n", b"\r\n")
        if b"\r\n" not in bat_bytes or b"\n" in bat_bytes.replace(b"\r\n", b""):
            raise RuntimeError(f"批处理换行符校验失败: {BAT}")
        (box / BAT.name).write_bytes(bat_bytes)
        (box / "使用说明.txt").write_bytes(make_readme(item).encode("utf-8"))

        out_arc = RELEASES / item.archive_name
        if out_arc.exists():
            out_arc.unlink()
        subprocess.run(
            [seven_zip, "a", "-t7z", "-mx=5", str(out_arc), "."],
            cwd=str(box),
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run([seven_zip, "t", str(out_arc)], check=True, stdout=subprocess.DEVNULL)
        print(f"OK {out_arc} ({out_arc.stat().st_size:,} bytes, sha256={sha256(out_arc)[:12]})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
