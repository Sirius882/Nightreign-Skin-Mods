"""Offline particle-chain approximation for Lily. This does not run SponsorPose."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
if __package__:
    from .preview import load, render
else:
    from preview import load, render


def length(a):
    return np.linalg.norm(a, axis=-1)


def unit(a):
    return a / np.maximum(length(a)[..., None], 1e-12)


def world(nodes):
    out = np.zeros((len(nodes), 4, 4))
    for i, node in enumerate(nodes):
        p = node['parent']
        if not (-1 <= p < i):
            raise ValueError('Invalid parent for ' + node['name'])
        loc = np.eye(4)
        loc[:3, :3] = Rotation.from_quat(node['rotation']).as_matrix()
        loc[:3, 3] = node['translation']
        out[i] = loc if p < 0 else out[p] @ loc
    return out


def solve(profile):
    """Verlet integration in the moving character frame, with fixed-length links."""
    source, target = profile['source'], profile['target']
    bind = world(target)
    if ([n['name'] for n in source] != [n['name'] for n in target[:len(source)]]
            or [n['parent'] for n in source] != [n['parent'] for n in target[:len(source)]]
            or not np.allclose(world(source)[:,:3,:3], bind[:len(source),:3,:3], atol=1e-4)):
        raise ValueError('Source and target body axes or hierarchy disagree')
    rest = bind[:, :3, 3]
    names = {n['name']: i for i, n in enumerate(target)}
    dynamics = profile['secondaryMotion']
    chains, colliders = dynamics['chains'], dynamics['colliders']
    collider_ids = {c['name']: i for i, c in enumerate(colliders)}
    if len(names) != len(target) or len(collider_ids) != len(colliders):
        raise ValueError('Duplicate bone or collider')
    caps = []
    planar = []
    for c in colliders:
        r = c['radius']
        bone = bind[names[c['bone']]]
        center = bone[:3, 3] + bone[:3, :3] @ c['position']
        axis = bone[:3, :3] @ Rotation.from_quat(c['rotation']).apply([0, 1, 0])
        d = max(0, c['height'] * .5-r) if c['shapeType'] == 1 else 0
        planar.append(c['shapeType']==2)
        if c['insideBounds'] or c['shapeType'] not in (0, 1, 2):
            raise ValueError('Unsupported collider ' + c['name'])
        caps.append((center, axis, d, r))
    ids, params, links, groups = [], [], [], []
    for chain in chains:
        for n in chain['nodes']:
            i = names[n['bone']]
            if chain['limitType'] == 1:
                x, y = np.asarray([n['limitAxisX'], n['limitAxisY']], dtype=float)
                if not (np.allclose([length(x), length(y), x @ y], [1., 1., 0.], atol=1e-5)
                        and unit(np.asarray(n['vector'], dtype=float)) @ y > .9999):
                    raise ValueError('Invalid rest cone at ' + n['bone'])
            if n.get('child'):
                j = names[n['child']]
                if target[j]['parent'] != i or length(rest[i]+bind[i,:3,:3]@n['vector']-rest[j]) > 1e-5:
                    raise ValueError('Chain mismatch at ' + n['bone'])
            ids.append(i)
            params.append(n)
            groups.append(chain['name'].split('_')[1])
            links.append([collider_ids[k] for k in chain['colliders']])
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError('Empty or multiply assigned chain bones')
    ids = np.asarray(ids)
    parent = np.array([target[i]['parent'] for i in ids])
    levels = np.zeros(len(target), int)
    for i in sorted(ids):
        levels[i] = levels[target[i]['parent']] + 1
    layers = [np.where(levels[ids] == k)[0] for k in range(1, levels.max()+1)]
    def scalar(key):
        return np.array([n[key] for n in params])[:,None]
    base = np.einsum('nij,nj->ni', bind[ids,:3,:3], np.array([n['vector'] for n in params]))
    size = length(base)[:,None]
    if size.min() < 1e-6:
        raise ValueError('Degenerate link')
    axis = unit(base)
    end = rest[ids] + base
    angle = np.radians(np.array([min(n['maxAngle']) for n in params]))[:,None]
    pull, spring, stiff = map(scalar, ('pull','spring','stiffness'))
    retention = .45 + .43 * spring
    attraction = .033 + .24*pull + .10*stiff
    gravity = scalar('gravity') * np.array([0., -9.81, 0.]) / 60**2
    inertia = 1-scalar('immobile')
    radius = scalar('radiusEnd')
    pos = rest.copy()
    rot = np.repeat(np.eye(3)[None], len(target), axis=0)
    current, prior = end.copy(), end.copy()
    old, older = end.copy(), end.copy()
    records, peaks, samples = [], {}, {}
    conflicts = {}
    residual_drift = {}
    if caps:
        centers, directions, half, radii = (np.asarray(x) for x in zip(*caps))
        use = np.zeros((len(ids),len(caps)), bool)
        for i, subset in enumerate(links):
            use[i, subset] = True
    def curve(t):
        t = np.clip(t, 0., 1.)
        return t*t*t*(10 + t*(-15 + 6*t))
    for frame in range(253):
        # Slide 0.55 m, brake, turn 130 degrees, then hold for two seconds.
        yaw = 130 * curve((frame-98)/36)
        root = Rotation.from_euler('y',yaw,degrees=True).as_matrix()
        moving = end @ root.T + np.array([.55*curve((frame-60)/29),0.,0.])
        accel = (moving-2*old+older) @ root
        older,old = old,moving
        predicted = current + retention*(current-prior) + gravity - inertia*accel
        predicted += attraction * (end-current)
        new = np.empty_like(end)
        penetration = 0.
        for j in layers:
            p, k = parent[j], ids[j]
            start = pos[p] + np.einsum('nij,nj->ni',rot[p],rest[k]-rest[p])
            pos[k] = start
            candidate = predicted[j]
            for it in range(6):
                if caps:
                    delta = candidate[:,None,:]-centers
                    delta -= np.clip((delta*directions).sum(-1), -half, half)[:,:,None]*directions
                    depth = length(delta)
                    depth[:,planar] = (delta[:,planar]*directions[planar]).sum(-1)
                    delta[:,planar] = directions[planar]
                    overlap = np.where(use[j], np.maximum(0, radius[j]+radii-depth), 0)
                    if it == 5:
                        penetration = max(penetration, float(overlap.max()))
                        if frame >= 59:
                            for row, col in zip(*np.nonzero(overlap > 1e-5)):
                                pair = (params[j[row]]['bone'], colliders[col]['name'])
                                mm = float(overlap[row,col]*1000)
                                if pair not in conflicts or mm > conflicts[pair][0]:
                                    conflicts[pair] = (mm, frame)
                        break
                    deep = overlap.argmax(1)
                    ii = np.arange(len(j))
                    candidate += unit(delta[ii,deep])*overlap[ii,deep,None]
                delta = unit(candidate-start)
                tangent = delta - (delta*axis[j]).sum(1)[:,None]*axis[j]
                limited = np.cos(angle[j])*axis[j] + np.sin(angle[j])*unit(tangent)
                direction = np.where((delta*axis[j]).sum(1)[:,None] < np.cos(angle[j]), limited, delta)
                candidate = start + direction*size[j]
                if not caps:
                    break
            new[j] = candidate
            cross = np.cross(axis[j],direction)
            q = np.c_[cross, 1+(axis[j]*direction).sum(1)]
            rot[k] = Rotation.from_quat(q).as_matrix()
        prior, current = current,new
        if frame == 59:
            settled = current.copy()
        if frame < 59:
            continue
        phase = 'slide' if frame < 98 else 'turn' if frame <= 145 else 'recovery'
        motion = length(current-settled)
        error = np.abs(length(current-pos[ids])-size.ravel())
        speed = length(current-prior)*60
        if not np.isfinite(current).all():
            raise ValueError('Non-finite particle position')
        records.append((frame,motion.max(),error.max(),speed.max(),penetration))
        if frame >= 243:
            for k in np.flatnonzero(motion > 1e-5):
                key=params[k]['bone']
                residual_drift[key]=max(residual_drift.get(key,0.),float(1000*motion[k]))
        if phase == 'recovery' or phase not in peaks or motion.max() > peaks[phase][1]:
            peaks[phase] = records[-1]
            samples[phase] = (rot.copy(),pos.copy(),motion.copy(),yaw)
    stats = np.asarray(records)
    summary = dict(method='Offline constrained particles, 60 Hz. No game or runtime plugin executed.',
                   stimulus=dict(translation_m=.55, turn_degrees=130, fps=60,
                                 acceleration_frames=[60,89], turn_frames=[98,134],
                                 rest_reference_frame=59, last_frame=252),
                   limits='Rigid carrier, static capsules and sphere tips, circular cone limits, no wind or cloth self-contact.',
                   chains=len(chains), links=len(ids), colliders=len(caps),
                   max_length_error_mm=float(stats[:,2].max()*1000),
                   max_residual_collision_mm=float(stats[:,4].max()*1000),
                   last_10_frames_drift_mm=float(stats[-10:,1].max()*1000),
                   final_speed_mm_s=float(stats[-1,3]*1000),
                   residuals=[dict(bone=b,collider=c,mm=round(v,6),frame=f)
                              for (b,c),(v,f) in sorted(conflicts.items(), key=lambda q:-q[1][0])],
                   drift_over_001mm=residual_drift,
                   samples={})
    for phase,(rotation,position,dist,yaw) in samples.items():
        peak = peaks[phase]
        summary['samples'][phase] = dict(frame=peak[0], yaw_deg=float(yaw),
            displacement_mm=float(peak[1]*1000),
            by_group_mm={g:round(float(dist[np.asarray(groups)==g].max()*1000),3) for g in sorted(set(groups))})
    return names, rest, samples, summary, ids


def check(profile_path, decoded, order_file, output):
    profile_path, decoded, order_file, output = map(Path, (profile_path, decoded, order_file, output))
    profile, orders = [json.loads(p.read_text('utf-8-sig')) for p in (profile_path,order_file)]
    names, rest, samples, summary, driven = solve(profile)
    model = profile['name'].rsplit('-', 1)[-1]
    if not model.isdecimal():
        raise ValueError('Invalid model number')
    if not (decoded / f'bd_m_{model}.npz').exists():
        model = '5050'
    pattern = f'*_m_{model}.npz'
    parts, maps = load(decoded, pattern)
    skin = []
    for path in sorted(decoded.glob(pattern)):
        order = orders[path.name[:2]]
        if order not in profile['partBoneOrders']:
            raise ValueError('Unregistered bone order ' + path.name)
        with np.load(path) as arrays:
            ids = np.asarray([names[n] for n in order])[arrays['bones']]
            weight = arrays['weights']/255.
            if not np.allclose(weight.sum(1),1):
                raise ValueError('Non-normalized weights')
            skin.append((ids,weight))
    summary['decoded_model'] = int(model)
    summary['driven_vertices'] = sum(int((np.isin(i,driven)&(w>0)).any(1).sum()) for i,w in skin)
    if len(parts)!=4 or not summary['driven_vertices']:
        raise ValueError('Expected four parts and at least one weighted chain')
    width, height = 816, 1000
    sheet = Image.new('RGB',(width*3,height+120),'#191a2a')
    draw = ImageDraw.Draw(sheet)
    title, body = [ImageFont.truetype('msyh.ttc',s) for s in (26,19)]
    for panel,(key,label) in enumerate([('slide','横移制动'),('turn','转身'),('recovery','静止回稳')]):
        rot,pos,displacement,yaw = samples[key]
        shift = pos-np.einsum('nij,nj->ni',rot,rest)
        updated = []
        peak = 0.
        for (v,n,uv,groups),(idx,w) in zip(parts,skin):
            m = np.einsum('ni,nijk->njk',w,rot[idx])
            points = np.einsum('nij,nj->ni',m,v)+np.einsum('ni,nij->nj',w,shift[idx])
            normals = unit(np.einsum('nij,nj->ni',m,n))
            updated.append((points.astype('f'),normals.astype('f'),uv,groups))
            for name,tri in groups.items():
                edges = tri[:,[0,1,2,0]]
                growth = length(np.diff(points[edges],axis=1))-length(np.diff(v[edges],axis=1))
                peak = max(peak, float(growth.max()*1000))
        row = summary['samples'][key]
        row['max_edge_growth_mm'] = peak
        sheet.paste(render(updated,maps,(width,height),26+yaw,2),(panel*width,0))
        x = width*panel + 32
        draw.text((x,height+12),label,fill='#f5dce7',font=title)
        draw.text((x,height+56),f"第 {row['frame']} 帧     末端最大位移 {row['displacement_mm']:.1f} mm",
                  fill='#c6c6df',font=body)
    draw.text((width*3-30,height+102),"莉莉   /   离线质点链测试   ·   60 Hz",
              fill='#b8bbdb', font=body, anchor='rs')
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    output.with_suffix('.json').write_text(json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=2))
    if summary['max_length_error_mm'] > .01 or summary['last_10_frames_drift_mm'] > 2:
        raise ValueError('Length or recovery error above offline tolerance')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('profile_path','decoded','order_file','output'):
        parser.add_argument(arg,type=Path)
    check(**vars(parser.parse_args()))
