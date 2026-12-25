"""Stage Lily's standalone .matbin materials, unclipped hair _E maps, and skin.json."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import numpy as np
from PIL import Image

from build import ROOT, TEMP
from dynamic_build import ART, DEST, EXPORT, MODEL, PARTS, SKIN_META, digest, run
from lighting import FILL, HAIR, fill_map, linear, settings as lighting_settings, verify_materials
from maps import MATERIALS, _mask, hair_maps
from matbin import write_lily_materials
from pmx import read_pmx
from textures import convert, lily_albedo

OLD_HAIR_GAIN = 15 * 0.15 * np.array([0.436853, 0.535039, 0.580195], np.float32)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compare_hair(model, extra, out_png: Path) -> dict:
    from lighting import HAIR_GAIN
    stats = {}
    panels = []
    for name in HAIR:
        img = lily_albedo(model, MATERIALS[name])
        img, _ = hair_maps(img, _mask(extra, name + "_Hi")) if name in ("Bangs", "Hair") else (img, None)
        lin = linear(img.convert("RGB"))
        old_raw = lin * (FILL[name] / OLD_HAIR_GAIN)
        old_peak = old_raw.max(axis=2, keepdims=True)
        old_eff = (old_raw / np.maximum(1.0, old_peak)) * OLD_HAIR_GAIN
        new_raw = lin * (FILL[name] / HAIR_GAIN)
        assert float(new_raw.max()) <= 1.0, f"{name} still clipped: {new_raw.max()}"
        new_eff = new_raw * HAIR_GAIN
        clipped = old_peak[..., 0] > 1.0
        # Visualize amplified difference (where the old stock cyan preset clipped highlights)
        diff = np.clip((new_eff - old_eff) * 3.0, 0.0, 1.0)
        thumb_old = np.clip(old_eff / 1.35, 0.0, 1.0) ** (1 / 2.2)
        thumb_new = np.clip(new_eff / 1.35, 0.0, 1.0) ** (1 / 2.2)
        row = np.hstack([
            (thumb_old * 255).round().astype(np.uint8),
            (thumb_new * 255).round().astype(np.uint8),
            (diff * 255).round().astype(np.uint8),
        ])
        panels.append(Image.fromarray(row).resize((960, 320), Image.Resampling.BILINEAR))
        stats[name] = dict(
            newRawMax=round(float(new_raw.max()), 4),
            oldClippedFraction=round(float(clipped.mean()), 4),
            maxChannelDelta=round(float(np.abs(new_eff - old_eff).max()), 4),
        )
    canvas = Image.new("RGB", (960, 320 * len(panels)), (28, 30, 42))
    for i, p in enumerate(panels):
        canvas.paste(p, (0, i * 320))
    canvas.save(out_png)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-local", action="store_true", help="Copy verified staging output into dist/dynamic/莉莉·精调")
    args = parser.parse_args()

    stage = TEMP / "lily-restyle"
    if stage.exists():
        shutil.rmtree(stage)
    mat_dir = stage / "material"
    maps_dir = stage / "maps"
    parts_dir = stage / "parts"
    check_dir = stage / "check"
    maps_dir.mkdir(parents=True, exist_ok=True)

    run("build", ROOT / "src/Parts", "--artifacts-path", ART, "-v:q")
    mat_files = write_lily_materials(mat_dir)
    for mp in mat_files:
        assert mp.stat().st_size <= 1024 * 1024 and 6 <= len(mp.stem) <= 96

    model = read_pmx(MODEL)
    extra = model.materials[1].texture.parent.parent / "AONMPB"
    for name in HAIR:
        img = lily_albedo(model, MATERIALS[name])
        if name in ("Bangs", "Hair"):
            img, _ = hair_maps(img, _mask(extra, name + "_Hi"))
        convert(fill_map(name, img), maps_dir / f"Lily_{name}_E.dds", "BC7_UNORM_SRGB", alpha="opaque", dx10=True)

    hair_stats = _compare_hair(model, extra, stage / "hair_E_comparison.png")
    print("Hair E stats:", json.dumps(hair_stats, ensure_ascii=False))

    skin_path = stage / "skin.json"
    skin_path.write_text(json.dumps(SKIN_META, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    run(PARTS, "restyle-materials", EXPORT, mat_dir, maps_dir, parts_dir)
    run(PARTS, "verify-dynamic", parts_dir, check_dir, 5050)
    light = lighting_settings()
    verify_materials(check_dir, 5050, light)

    # Confirm all geometry, skeleton, and archive metadata match previous export.
    prev_check = TEMP / "dynamic/check5050"
    for part in ("am", "bd", "hd", "lg"):
        stem = f"{part}_m_5050"
        for suffix in (".decoded", ".order.json", ".skeleton.hkx"):
            a = check_dir / (stem + suffix)
            b = prev_check / (stem + suffix)
            assert _sha(a) == _sha(b), f"Unexpected mismatch in {stem + suffix}"
        old_h = json.loads((prev_check / (stem + ".hashes.json")).read_text("utf8"))
        new_h = json.loads((check_dir / (stem + ".hashes.json")).read_text("utf8"))
        for k in old_h:
            if k not in ("100", "200"):
                assert old_h[k] == new_h[k], f"Archive entry {k} changed on {stem}"
    print("Verified exact parity for geometry, bone orders, skeleton.hkx, and cloth/anibnd entries.")

    report = json.loads((DEST / "build.json").read_text("utf8"))
    report["lighting"] = light
    report["sha256"] = {f.name: digest(f) for f in sorted(parts_dir.glob("*_5050.partsbnd.dcx"))}
    report["materials"] = {f.name: digest(f) for f in sorted(mat_dir.glob("*.matbin"))}
    report["skinJson"] = digest(skin_path)
    report["hairEmissiveFix"] = hair_stats
    (stage / "build.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")

    if args.publish_local:
        pkg = DEST / "莉莉·精调"
        dst_mat = pkg / "material"
        dst_mat.mkdir(parents=True, exist_ok=True)
        for old in dst_mat.glob("*.matbin"):
            old.unlink()
        for f in mat_dir.glob("*.matbin"):
            shutil.copy2(f, dst_mat / f.name)
        shutil.copy2(skin_path, pkg / "skin.json")
        for f in parts_dir.glob("*_5050.partsbnd.dcx"):
            shutil.copy2(f, EXPORT / f.name)
        shutil.copy2(stage / "build.json", DEST / "build.json")
        print("Published local package to", pkg)


if __name__ == "__main__":
    main()
