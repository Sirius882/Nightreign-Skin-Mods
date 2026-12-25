"""Check a corrected Lily profile in a recorded body pose, offline.

The plugin's initial four part snapshots supply the body pose only. The
secondary skeleton is reconstructed from the installed profile, then run
through the independent chain solver. This is not an in-game screenshot.
"""
import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
from preview import ROOT, render
from gesture_check import read_json, load_skin
from motion_check import world, solve, unit, length
from runtime_report import lily_slot
from limb_weights import HELPERS

RUNTIME = Path(r'E:\NRChimi\Launcher\App\Data\Runtime\Native\SponsorPose')
OUTPUT = ROOT/'dist/dynamic/Lily-standing.png'


def check(log, output, decoded):
    model, skins = lily_slot()
    profile_file = RUNTIME/f'pose-retarget/Lily-{model}.json'
    profile = read_json(profile_file)
    if profile['name'] != profile_file.stem or profile['skinIds'] != skins:
        raise ValueError('Installed Lily profile does not match the current build')
    target = profile['target']
    names = [n['name'] for n in target]
    bind = world(target)
    n_body = len(profile['source'])
    orders = dict(zip(('bd', 'hd', 'am', 'lg'), profile['partBoneOrders']))
    parts, textures, weights, stats = load_skin(profile, decoded, orders)
    if not log.isdecimal():
        raise ValueError('Pass a numeric log suffix')
    frames = {}
    for path in RUNTIME.glob('NR-PoseRetarget-'+log+'-*-part*-skin.json'):
        snap = read_json(path)
        if snap['skin'] in skins:
            frames.setdefault((snap['skin'],snap['frame']), {})[snap['part']] = snap
    complete = [k for k,v in frames.items() if set(v)=={2,3,4,5}]
    if not complete:
        raise ValueError('No complete four-part Lily snapshot. Use the PID of a recent Lily session.')
    # A later re-equip samples the settled wardrobe pose after loading.
    key = max(complete, key=lambda k:k[1])
    error, samples, roll = [], [], {}
    for part, snap in sorted(frames[key].items()):
        bones = snap['bones']
        if names != [n['name'] for n in bones]:
            raise ValueError('Unexpected bone order')
        def matrices(k):
            mats = np.repeat(np.eye(4)[None],len(bones),axis=0)
            mats[:,:3] = np.asarray([n[k] for n in bones]).reshape(-1,3,4)
            return mats
        skin = matrices('actualSkin')
        effective = np.linalg.inv(skin) @ matrices('worldAfter')
        error.append(float(length((effective-bind)[:,:3,3]).max()*1000))
        if part in (2,5):
            if (str(snap['pid']) != log or not snap['bodyEnabled']
                    or snap['execution'] != 'native_game_callback'
                    or snap['stage'] != 'final_exporter_input_and_actual_gx_cache'):
                raise ValueError('Expected live game skin cache from the specified process')
            # Use raw skin matrices here. A replay adjusted to new pivots
            # cannot establish which version the game actually rendered.
            indices = np.array([names.index(n) for n in HELPERS])
            parents = [target[i]['parent'] for i in indices]
            relative = np.linalg.inv(skin[parents]) @ skin[indices]
            angles = np.rad2deg(Rotation.from_matrix(relative[:,:3,:3]).magnitude())
            delta = length((effective-bind)[indices,:3,3])*1000
            roll[part] = {names[i]:dict(owned=bool(bones[i]['correctiveOwned']),
                                        rotationFromParentDeg=float(angle),
                                        inverseBindErrorMm=float(dist))
                          for i,angle,dist in zip(indices,angles,delta)}
        samples.append(matrices('worldBefore')[:n_body])
    # Non-deforming targeting helpers may legitimately differ between parts.
    used = set(np.concatenate([ids[w>0] for ids,w in weights]))
    used.update(names.index(c['bone']) for c in profile['secondaryMotion']['colliders'])
    used.update(n['parent'] for n in target[n_body:] if n['name']!='LilyMeshCarrier')
    mask = sorted(i for i in used if 0 <= i < n_body)
    if max(error) > .01 or not np.allclose(np.asarray(samples)[:,mask], samples[0][mask], atol=.0001):
        raise ValueError('Inconsistent inverse bind pose or body mismatch')
    body = samples[0]
    body[:,:3,3] -= body[0,:3,3].copy()
    for i, pose in enumerate(body):
        parent = target[i]['parent']
        loc = np.linalg.inv(body[parent]) @ pose if parent >= 0 else pose
        for nodes in [target, profile['source']]:
            nodes[i]['translation'] = loc[:3,3].tolist()
            nodes[i]['rotation'] = Rotation.from_matrix(loc[:3,:3]).as_quat().tolist()
    rest = world(target)
    names, _, sampled, summary, driven = solve(profile)
    rotation, positions, _, _ = sampled['recovery']
    final = rest.copy()
    final[:,:3,:3] = rotation @ rest[:,:3,:3]
    final[:,:3,3] = positions
    matrices = final @ np.linalg.inv(bind)
    posed = []
    for (p,n,uv,groups), (ids,w) in zip(parts,weights):
        m = np.einsum('ni,nijk->njk', w, matrices[ids])
        pts = np.einsum('nij,nj->ni',m[:,:3,:3],p) + m[:,:3,3]
        norm = unit(np.einsum('nij,nj->ni', m[:,:3,:3],n))
        if not np.isfinite(pts).all() or not np.isfinite(norm).all():
            raise ValueError('Invalid posed mesh')
        posed.append((pts.astype('f'),norm.astype('f'),uv,groups))
    report = dict(model=model, process=int(log), bodySkin=key[0], inputFrame=key[1], bodyJoints=n_body,
                  nativeCorrectives=roll,
                  parts=stats, checkedBodyJoints=len(mask), maxInverseBindErrorMm=max(error), poseSHA256=hashlib.sha256(profile_file.read_bytes()).hexdigest(),
                  limits='Body matrices captured in game. Secondary joints and light simulated offline. '
                         'Excludes skirt cloth, weapons, and game shaders.', motion=summary)
    w,h = 740,1220
    canvas = Image.new('RGB',(3*w,h+115),'#191a2a')
    for i,angle in enumerate([5,72,168]):
        canvas.paste(render(posed,textures,(w,h),angle,2),(i*w,0))
    draw = ImageDraw.Draw(canvas)
    draw.text((48,h+53),'莉莉    /    圆桌站姿     ·     鸣潮 / 1010浣',fill='#f4dbe4',
              font=ImageFont.truetype('msyh.ttc',32),anchor='lm')
    draw.text((3*w-48,h+55),'实机身体姿态    /    离线物理链与光照    ·    未模拟裙摆布料',
              fill='#cac5e2',font=ImageFont.truetype('msyh.ttc',24),anchor='rm')
    output.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(output)
    output.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    print('Inverse bind error (mm)',max(error),'Drift (mm)',summary['last_10_frames_drift_mm'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log')
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--decoded',type=Path,default=ROOT/f'temp/dynamic/check{lily_slot()[0]}')
    check(**vars(parser.parse_args()))

