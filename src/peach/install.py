"""Install, update-motion, check, or remove Peach Ice (蜜桃冰) in NRChimi & SponsorPose.

Leaves Lily (slot 7900) and all existing SponsorPose profiles untouched.
"""
import argparse
import base64
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import tomllib
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from peach import config, lighting

CFG = 'config.toml'
FACE = 'expressions/faces.tsv'
BIN = 'expressions/peach-morph.bin'
KEYS = {
    'Peach_Fill_Glow.matbin': 'p7901fillglow0',
    'Peach_Hair_Glow.matbin': 'p7901hairglow0',
}


def load(path: Path):
    return json.loads(path.read_text('utf-8-sig'))


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf8')


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha(data: bytes | None) -> str | None:
    return hashlib.sha256(data).hexdigest() if data is not None else None


def reading(path: Path) -> bytes | None:
    return path.read_bytes() if path.exists() else None


def require(ok: bool, msg: str):
    if not ok:
        raise RuntimeError(msg)


def game_running() -> bool:
    out = subprocess.check_output(['tasklist', '/FI', 'IMAGENAME eq nightreign.exe', '/FO', 'CSV', '/NH'])
    return b'nightreign.exe' in out.lower()


def run_parts(*args):
    subprocess.run([str(config.SDK), str(config.PARTS), *map(str, args)], check=True)


def run_build_parts():
    cmd = [str(config.SDK), 'build', str(ROOT / 'src/Parts'), '--artifacts-path', str(config.ART), '-v:q']
    if (config.SMITH / 'Andre.SoulsFormats.dll').is_file():
        cmd.append('-p:SmithRoot=' + str(config.SMITH))
    subprocess.run(cmd, check=True)


def install_registry():
    """Copy Peach Ice into Skins/_user/ (slot 1 / model 7901) without touching Lily."""
    require(not game_running(), 'Exit nightreign.exe before modifying Skins/_user')
    build = load(config.DEST / 'build.json')
    n = build['model']
    require(n == 7901, f'Expected slot model 7901, got {n}')
    slot = n - 7900
    spec_path = config.WORK / 'spec.json'
    require(spec_path.is_file(), 'Missing temp/peach/spec.json; run peach.build first')
    index_path = config.USERSKINS / 'user-skins.json'
    index = load(index_path)

    # Refuse if slot 1 / model 7901 belongs to a different source skin.
    existing = [s for s in index['skins'] if s['model'] == n or s['slot'] == slot]
    for s in existing:
        require(s['source'] == config.SOURCE_ID and s['model'] == n, f'Slot {n} already occupied by {s["name"]} ({s["source"]})')

    mat_dir = config.SKIN_DIR / 'material'
    u_mats = config.USERSKINS / 'materials'
    u_parts = config.USERSKINS / 'content/parts'
    u_mats.mkdir(parents=True, exist_ok=True)
    u_parts.mkdir(parents=True, exist_ok=True)

    # Remap materials & copy parts atomically into a temp dir first.
    mtd_map = {}
    mat_entries = []
    for fn, expected_sha in sorted(build['materials'].items()):
        key = KEYS[fn]
        require(len(key) == 14 and key.isalnum() and key.islower(), f'Bad material key: {key}')
        mp = mat_dir / fn
        require(digest(mp) == expected_sha, f'Material hash mismatch: {mp}')
        shutil.copy2(mp, u_mats / f'{key}.matbin')
        require(digest(u_mats / f'{key}.matbin') == expected_sha, f'Copy failed: {key}.matbin')
        mtd_map[mp.stem + '.matxml'] = key + '.matxml'
        mat_entries.append({'key': key, 'shader': 'C[AMSN]_Glow', 'sha256': expected_sha})

    run_build_parts()
    stage = config.WORK / 'user-stage'
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    run_parts('custom-remap', spec_path, config.EXPORT, stage, str(n), json.dumps(mtd_map))

    file_rows = []
    for part in ('hd', 'bd', 'am', 'lg'):
        src_file = stage / f'{part}_m_{n}.partsbnd.dcx'
        require(src_file.is_file(), f'Missing remapped part {src_file}')
        for suffix in ('', '_l'):
            name = f'{part}_m_{n}{suffix}.partsbnd.dcx'
            dst = u_parts / name
            shutil.copy2(src_file, dst)
            file_rows.append({'name': name, 'length': dst.stat().st_size, 'sha256': digest(dst)})

    fp = hashlib.sha256(''.join(r['sha256'] for r in file_rows).encode()).hexdigest()[:32]
    meta = load(config.SKIN_DIR / 'skin.json')
    part_info = {}
    for k, v in meta['parts'].items():
        info = {'name': v['name']}
        if v.get('removable') is True:
            info['hide'] = True
        part_info[k] = info

    entry = {
        'slot': slot,
        'model': n,
        'name': meta['name'],
        'source': config.SOURCE_ID,
        'hero': 5,
        'print': fp,
        'parts': ['hd', 'bd', 'am', 'lg'],
        'imported': datetime.now(timezone.utc).isoformat().replace('+00:00', '+00:00'),
        'files': file_rows,
        'materials': mat_entries,
        'partInfo': part_info,
        'glow': True,
    }
    skins = [s for s in index['skins'] if not (s['model'] == n and s['source'] == config.SOURCE_ID)]
    skins.append(entry)
    skins.sort(key=lambda s: s['slot'])
    index['skins'] = skins
    tmp = index_path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding='utf8')
    os.replace(tmp, index_path)
    print(f'Registered {meta["name"]} in slot {slot} (model {n}), fingerprint {fp}')


def remove_registry():
    require(not game_running(), 'Exit nightreign.exe before modifying Skins/_user')
    index_path = config.USERSKINS / 'user-skins.json'
    index = load(index_path)
    n = config.SLOT
    removed = [s for s in index['skins'] if s['model'] == n and s['source'] == config.SOURCE_ID]
    if not removed:
        print('No Peach registry entry to remove.')
        return
    for s in removed:
        for row in s.get('files', []):
            p = config.USERSKINS / 'content/parts' / row['name']
            if p.exists():
                p.unlink()
        for row in s.get('materials', []):
            p = config.USERSKINS / 'materials' / f"{row['key']}.matbin"
            if p.exists():
                p.unlink()
    index['skins'] = [s for s in index['skins'] if not (s['model'] == n and s['source'] == config.SOURCE_ID)]
    tmp = index_path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding='utf8')
    os.replace(tmp, index_path)
    print(f'Removed model {n} from user-skins.json')


def check_files():
    build = load(config.DEST / 'build.json')
    n = build['model']
    require(7900 <= n <= 7909, 'Invalid custom model')
    index = load(config.USERSKINS / 'user-skins.json')
    cands = [s for s in index['skins'] if s['model'] == n and s['source'] == config.SOURCE_ID]
    require(len(cands) == 1, f'Expected one registered {config.SOURCE_ID} set in slot {n}')
    skin = cands[0]
    parts = ('bd', 'hd', 'am', 'lg')
    require(n == 7900 + skin['slot'] and sorted(parts) == sorted(skin['parts']), 'Slot mismatch')
    expected_files = {f'{k}_m_{n}{l}.partsbnd.dcx' for k in parts for l in ('', '_l')}
    require({r['name'] for r in skin['files']} == expected_files, 'Unexpected installed list')
    installed = config.USERSKINS / 'content/parts'
    for row in skin['files']:
        p = installed / row['name']
        require(p.stat().st_size == row['length'] and digest(p) == row['sha256'].lower(), str(p))
    for k in parts:
        require(digest(installed / f'{k}_m_{n}.partsbnd.dcx') == digest(installed / f'{k}_m_{n}_l.partsbnd.dcx'), k)

    mtd_map = {}
    by_sha = {r['sha256'].lower(): r for r in skin.get('materials', [])}
    require(skin.get('glow') is True and len(by_sha) == len(build['materials']), 'Material registry mismatch')
    meta = load(config.SKIN_DIR / 'skin.json')
    part_info = skin.get('partInfo', {})
    for k, v in meta.get('parts', {}).items():
        require(part_info.get(k, {}).get('name') == v.get('name'), f'partInfo mismatch for {k}')
        if v.get('removable') is True:
            require(part_info.get(k, {}).get('hide') is True, f'partInfo hide mismatch for {k}')
    for fn, expected_sha in build['materials'].items():
        mp = config.SKIN_DIR / 'material' / fn
        require(mp.is_file() and digest(mp) == expected_sha, str(mp))
        row = by_sha.get(expected_sha.lower())
        require(row is not None and row['shader'] == 'C[AMSN]_Glow', f'Missing material {fn}')
        im = config.USERSKINS / 'materials' / f"{row['key']}.matbin"
        require(im.is_file() and digest(im) == expected_sha, str(im))
        mtd_map[mp.stem + '.matxml'] = row['key'] + '.matxml'

    spec_path = config.WORK / 'spec.json'
    spec_path.write_text(json.dumps(lighting.spec_json(config.SOURCE_ID), indent=2), encoding='utf8')
    run_build_parts()
    pre = config.WORK / f'check{config.SOURCE_ID}'
    post = config.WORK / f'check{n}'
    run_parts('custom-verify', spec_path, config.EXPORT, pre, config.SOURCE_ID)
    run_parts('custom-verify', spec_path, installed, post, n, json.dumps(mtd_map))
    lighting.verify_materials(pre, config.SOURCE_ID, build['lighting'])
    lighting.verify_materials(post, n, build['lighting'], mtd_map)

    a_dir = config.DEST / 'pose-retarget'
    pf = f'Peach-{n}.json'
    profile = load(a_dir / pf)
    ids = [1720001 + n - 7900 + 100 * i for i in range(10)]
    require(profile['name'] == pf[:-5] and profile['skinIds'] == ids, 'ID mismatch')
    require(profile['source'] == load(config.POSE / 'Daniya-7840.json')['source'], 'Source rig mismatch')
    bones = profile['target']
    lookup = {b['name']: b for b in bones}
    for i, k in enumerate(parts):
        x, y = f'{k}_m_{config.SOURCE_ID}', f'{k}_m_{n}'
        one, two = load(pre / f'{x}.hashes.json'), load(post / f'{y}.hashes.json')
        meta = load(post / f'{y}.anibnd.json')
        require(meta['normalizedHash'] == one['400'], f'{k} anibnd mismatch')
        two['400'] = meta['normalizedHash']
        require({ik: v for ik, v in one.items() if ik != '200'} == {ik: v for ik, v in two.items() if ik != '200'}, f'{k} entries mismatch')
        require(digest(pre / f'{x}.decoded') == digest(post / f'{y}.decoded'), f'{k} geometry mismatch')
        order = load(post / f'{y}.order.json')
        require(order == profile['partBoneOrders'][i] and len(order) == len(set(order)) == len(bones), f'{k} bone order mismatch')
        pp = [lookup[b]['parent'] for b in order]
        require(profile['partBoneParents'][i] == [order.index(bones[j]['name']) if j >= 0 else -1 for j in pp], f'{k} parent mismatch')

    binary = (a_dir / BIN).read_bytes()
    require(binary[:8] == b'NRMORPH2' and list(struct.unpack_from('<10i', binary, 144)) == ids, 'Morph IDs mismatch')
    phy = profile['secondaryMotion']
    c = phy['cloth'][0]
    head = struct.unpack_from('<4s8I', base64.b64decode(c['asset'], validate=True))
    require(head[:3] == (b'NROC', 2, len(bones)), 'Cloth header mismatch')
    for chain in phy['chains']:
        require(not ('overCloth' in chain and (chain.get('fixedStepContact') or 'verticalInertia' in chain)),
                'Unsafe overCloth combination on ' + chain['name'])
        if 'verticalInertia' in chain:
            vi = chain['verticalInertia']
            require(set(vi.keys()) == {'rise', 'fall', 'maxFallSpeed'},
                    'Invalid verticalInertia keys on ' + chain['name'])
            require(0.0 <= vi['rise'] <= 2.0 and 0.0 <= vi['fall'] <= 2.0 and vi['maxFallSpeed'] > 0.0,
                    'Out-of-range verticalInertia on ' + chain['name'])
        if 'runResponse' in chain:
            rr = chain['runResponse']
            require(set(rr.keys()) == {'startSpeed', 'fullSpeed', 'horizontalFollow', 'spring', 'lateralAngleScale', 'windScale'},
                    'Invalid runResponse keys on ' + chain['name'])
            require(0.0 <= rr['startSpeed'] < rr['fullSpeed'] <= 9.0
                    and 0.0 <= rr['horizontalFollow'] <= 0.95
                    and 0.2 <= rr['spring'] <= 0.985
                    and 1.0 <= rr['lateralAngleScale'] <= 3.0
                    and 0.0 <= rr['windScale'] <= 9.0,
                    'Out-of-range runResponse on ' + chain['name'])
        if 'restDrape' in chain:
            w = np.asarray(chain['restDrape']['weights'], float)
            require(len(w) == len(chain['nodes']) and np.all(np.diff(w) >= 0) and np.all((w >= 0) & (w <= 1)),
                    'Invalid restDrape on ' + chain['name'])

    run_parts('slots', config.BASE.parent / 'regulation.bin', config.SMITH / 'Assets/PARAM/NR/Defs', config.WORK / 'slots.json')
    table = load(config.WORK / 'slots.json')
    require(all(table.get(str(1720001 + 100 * h + (n - 7900))) == [n] * 4 for h in range(10)),
            f'CharaInitParam slot {n} mapping missing in regulation.bin')
    return pf, {
        'model': n, 'skinIds': ids, 'chains': len(phy['chains']),
        'chainNodes': sum(len(ch['nodes']) for ch in phy['chains']),
        'colliders': len(phy['colliders']), 'cloth': build['cloth'],
        'installedMaterials': mtd_map,
    }


def put(path: Path, before: bytes | None, after: bytes | None):
    require(not path.is_symlink() and reading(path) == before, f'Concurrent change at {path}')
    if after is None:
        path.unlink()
    else:
        with tempfile.NamedTemporaryFile(delete=False, dir=config.WORK) as fh:
            fh.write(after)
        if before is None:
            os.rename(fh.name, path)
        else:
            os.replace(fh.name, path)


def apply_runtime(action: str):
    a_dir = config.DEST / 'pose-retarget'
    delete = action == 'remove'
    updating = action == 'update-motion'
    if delete:
        pf = f'Peach-{config.SLOT}.json'
        report = None
    else:
        pf, report = check_files()

    old = {k: reading(config.POSE / k) for k in (pf, BIN, FACE, CFG)}
    new = old.copy()
    if updating:
        require(old[pf] is not None and old[BIN] is not None, 'Peach not yet installed in SponsorPose')
        before = json.loads(old[pf])
        after = load(a_dir / pf)
        before.pop('secondaryMotion')
        after.pop('secondaryMotion')
        require(before == after, 'Only secondaryMotion may change during update-motion')

    cfg = tomllib.loads(old[CFG].decode('utf-8-sig'))
    require(cfg['schema'] == 'EldenNR.PoseRetarget.Config.v1' and cfg['enabled'], 'SponsorPose unavailable')
    files = [r['file'] for r in cfg['profiles']]
    require(len(set(files)) == len(files), 'Duplicate profile in config.toml')
    ids = set(load(a_dir / pf)['skinIds'])
    for row in cfg['profiles']:
        if row['file'] == pf:
            continue
        f = config.POSE / row['file']
        require(digest(f) == row['sha256'].lower(), f'Unrelated profile changed: {f}')
        require(not ids.intersection(load(f)['skinIds']), f'Occupied ID in {f}')

    for k in (pf, BIN):
        data = (a_dir / k).read_bytes()
        require((updating and k == pf) or old[k] in (None, data), f'Existing file differs: {k}')
        new[k] = None if delete else data

    toml_data = (a_dir / 'peach-profile.toml').read_text('utf-8-sig').encode()
    require(tomllib.loads(toml_data.decode())['profiles'] == [{'file': pf, 'sha256': digest(a_dir / pf)}], 'Invalid toml')
    block = b'\n' + toml_data
    if updating and pf in files:
        prev = block.replace(digest(a_dir / pf).encode(), sha(old[pf]).encode())
        require(old[CFG].count(prev) == 1, 'Previous Peach hash mismatch in config.toml')
        new[CFG] = old[CFG].replace(prev, block, 1)
    if pf in files:
        require(new[CFG].count(block) == 1, 'Profile block differs on disk')
        if delete:
            new[CFG] = old[CFG].replace(block, b'', 1)
    elif not delete:
        require(old[CFG].endswith(b'\n'), 'Missing newline in config.toml')
        new[CFG] += block

    rows = (a_dir / 'expressions/peach-faces.tsv').read_text('utf-8-sig').replace('\n', '\r\n').encode()
    found = [ln for ln in old[FACE].splitlines() if b'peach' in ln.split(b'\t')[0].split(b',')]
    if found:
        require(found == rows.splitlines() and old[FACE].count(rows) == 1, 'Existing peach face rows differ')
        if delete:
            new[FACE] = old[FACE].replace(rows, b'', 1)
    elif not delete:
        require(old[FACE].endswith(b'\n'), 'Missing newline in faces.tsv')
        new[FACE] += rows

    final_cfg = tomllib.loads(new[CFG].decode('utf-8-sig'))
    require((pf in [r['file'] for r in final_cfg['profiles']]) != delete, 'TOML readback failed')
    diffs = [k for k in new if old[k] != new[k]]
    print('Pending:', diffs)
    if action == 'plan':
        return
    if action == 'check':
        require(not diffs, f'Incomplete installation: {diffs}')
    if diffs:
        require(not game_running(), 'Exit nightreign.exe before modifying SponsorPose')
        applied = []
        try:
            for k in diffs:
                put(config.POSE / k, old[k], new[k])
                applied.append(k)
            require(all(reading(config.POSE / k) == new[k] for k in new), 'Post-write mismatch')
        except BaseException:
            for k in reversed(applied):
                put(config.POSE / k, new[k], old[k])
            raise
    if not delete:
        report.update(verified=datetime.now().astimezone().isoformat(), profileCount=len(final_cfg['profiles']),
                      runtimeFiles={k: digest(config.POSE / k) for k in new})
        save(config.DEST / 'verification.json', report)
        print(f'Verified Peach {report["model"]}: chains={report["chains"]}, nodes={report["chainNodes"]}, colliders={report["colliders"]}, profiles={report["profileCount"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['install', 'install-all', 'check', 'plan', 'update-motion', 'remove', 'register', 'unregister'], default='check', nargs='?')
    args = parser.parse_args()
    if args.action == 'register':
        install_registry()
    elif args.action == 'unregister':
        remove_registry()
    elif args.action == 'install-all':
        install_registry()
        apply_runtime('install')
    elif args.action == 'remove':
        apply_runtime('remove')
        remove_registry()
    else:
        apply_runtime(args.action)


if __name__ == '__main__':
    main()
