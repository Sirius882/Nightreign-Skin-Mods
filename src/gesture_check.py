"""Repose the four decoded Lily FLVERs and check selected cloth/body intersections.

Run python -B -X utf8 src/gesture_check.py after dynamic_build.py. The four
optional paths follow the same argument order as motion_check.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

if __package__:
    from .motion_check import length, unit, world
    from .preview import ROOT, load, render
else:
    from motion_check import length, unit, world
    from preview import ROOT, load, render


WORK = ROOT / 'temp/dynamic'
OUTPUT = ROOT / 'dist/dynamic/Lily-gesture.png'
POSES = [
    ('elbow', 0, '转头 30°  ·  屈肘 68°', dict(
        Head=(0, 30, 0), L_UpperArm=(5, 0, -24), R_UpperArm=(-12, 0, 22),
        L_Forearm=(68, 0, -16), R_Forearm=(30, 0, 15))),
    ('stride', -50, '抬腿 42°  ·  屈膝 50°', dict(
        Spine2=(0, -10, 0), Head=(0, -26, 0), L_UpperArm=(-16, 0, -20),
        R_UpperArm=(32, 0, 28), L_Forearm=(15, 0, 0), R_Forearm=(48, 0, 0),
        L_Thigh=(42, 0, 0), R_Thigh=(-17, 0, 0), L_Calf=(-50, 0, 0), R_Calf=(-16, 0, 0))),
    ('turn', 166, '转身 12°  ·  背面衣摆', dict(
        Spine2=(2, -12, 0), Head=(0, -20, 0), L_UpperArm=(22, 0, -30),
        R_UpperArm=(-24, 0, 14), L_Forearm=(52, 0, 0), R_Forearm=(13, 0, 0),
        L_Thigh=(-15, 0, 0), R_Thigh=(32, 0, 0), L_Calf=(-14, 0, 0), R_Calf=(-34, 0, 0))),
]


def read_json(path):
    return json.loads(path.read_text('utf-8-sig'))


def load_skin(profile, decoded, orders):
    nodes = profile['target']
    index = {node['name']: i for i, node in enumerate(nodes)}
    if len(index) != len(nodes) or any(set(pose) - index.keys() for *_, pose in POSES):
        raise ValueError('Missing gesture joints or duplicate bone names')
    if not np.allclose([n['scale'] for n in nodes], 1.):
        raise ValueError('Expected unit-scale skeleton')
    # Check either the pre-import 5050 set or an installed copy renamed by NRChimi.
    model = profile['name'].rsplit('-', 1)[-1]
    if not model.isdecimal():
        raise ValueError('Expected numeric Lily slot')
    if not (decoded / f'bd_m_{model}.npz').exists():
        model = '5050'
    pattern = f'*_m_{model}.npz'
    paths = sorted(decoded.glob(pattern))
    if [p.stem[:2] for p in paths] != ['am', 'bd', 'hd', 'lg']:
        raise ValueError('Expected one am, bd, hd and lg file')
    parts, textures = load(decoded, pattern)
    if len(parts) != 4:
        raise ValueError('Empty mesh')
    offsets, stats = [], {}
    for path, (p, _, _, groups) in zip(paths, parts):
        part = path.stem[:2]
        order = orders[part]
        if (len(order) != len(index) or set(order) != index.keys()
                or read_json(path.with_suffix('.order.json')) != order):
            raise ValueError('Unexpected decoded bone order in ' + part)
        slot = profile['partBoneOrders'].index(order)
        local = {name: j for j, name in enumerate(order)}
        parents = [nodes[index[n]]['parent'] for n in order]
        expected = [local[nodes[j]['name']] if j >= 0 else -1 for j in parents]
        if expected != profile['partBoneParents'][slot] or any(j >= i for i, j in enumerate(expected)):
            raise ValueError('Unexpected parent order in ' + part)
        with np.load(path, allow_pickle=False) as arrays:
            ids, w = arrays['bones'], arrays['weights']
            if (ids.shape != (len(p), 4) or w.shape != ids.shape or ids.dtype != np.uint8
                    or w.dtype != np.uint8 or ids.max() >= len(order) or (w.sum(1) != 255).any()):
                raise ValueError('Invalid skin weights in ' + part)
            ids = np.array([index[name] for name in order])[ids]
            offsets.append((ids, w / 255.))
            stats[part] = dict(mesh=path.stem, order=slot, vertices=len(p),
                               triangles=sum(map(len, groups.values())),
                               weighted_bones=len(np.unique(ids[w > 0])))
    return parts, textures, offsets, stats


def deform(nodes, bind, pose, parts, offsets):
    # Rotate about the original world-space pivots, then inherit parent motion.
    # Unanimated secondary joints keep their local bind transform.
    matrices = np.zeros_like(bind)
    for i, node in enumerate(nodes):
        t = np.eye(4)
        if node['name'] in pose:
            pivot = bind[i, :3, 3]
            r = Rotation.from_euler('xyz', pose[node['name']], degrees=True).as_matrix()
            t[:3, :3], t[:3, 3] = r, pivot - r @ pivot
        parent = node['parent']
        matrices[i] = matrices[parent] @ t if parent >= 0 else t
    updated, edges = [], {}
    for (p, n, uv, groups), (ids, w) in zip(parts, offsets):
        m = np.einsum('ni,nijk->njk', w, matrices[ids])
        points = np.einsum('nij,nj->ni', m[:, :3, :3], p) + m[:, :3, 3]
        normals = unit(np.einsum('nij,nj->ni', m[:, :3, :3], n))
        if not (np.isfinite(points).all() and np.isfinite(normals).all()):
            raise ValueError('Invalid skinned coordinates')
        for tex, tri in groups.items():
            a, b = tri.ravel(), tri[:, [1, 2, 0]].ravel()
            growth = (length(points[a] - points[b]) - length(p[a] - p[b])) * 1000
            edges[tex] = dict(max_mm=round(float(growth.max()), 4),
                              p999_mm=round(float(np.quantile(growth, .999)), 4),
                              over_18mm=int((growth > 18).sum()))
        updated.append((points.astype('f'), normals.astype('f'), uv, groups))
    return updated, edges


def pierces(a, b):
    """Segment-triangle tests for paired rows. Ignore coplanar faces and edge touches."""
    def dot(x, y):
        return np.einsum('ij,ij->i', x, y)

    origin, x, y = b.transpose(1, 0, 2)
    x, y = x - origin, y - origin
    hit = np.zeros(len(a), bool)
    for j in range(3):
        start = a[:, j]
        direction = a[:, (j+1) % 3] - start
        p = np.cross(direction, y)
        det = dot(x, p)
        inv = np.divide(1., det, out=np.zeros_like(det), where=abs(det) > 1e-14)
        delta = start - origin
        q = np.cross(delta, x)
        u, v, t = dot(delta, p) * inv, dot(direction, q) * inv, dot(y, q) * inv
        hit |= (u > 0) & (v > 0) & (u+v < 1) & (t > 0) & (t < 1)
    return hit


def intersections(a, b):
    """Count intersecting triangle pairs after sphere and bounding box pruning."""
    ac, bc = a.mean(1), b.mean(1)
    ar, br = length(a - ac[:, None]).max(1), length(b - bc[:, None]).max(1)
    hits = cKDTree(bc).query_ball_point(ac, ar + br.max())
    i = np.repeat(np.arange(len(a)), [len(h) for h in hits])
    j = np.asarray([v for row in hits for v in row], dtype=int)
    keep = ((a.min(1)[i] <= b.max(1)[j]) & (b.min(1)[j] <= a.max(1)[i])).all(1)
    x, y = a[i[keep]], b[j[keep]]
    return int((pierces(x, y) | pierces(y, x)).sum())


def contacts(nodes, parts, offsets):
    # Lily's Veil atlas also contains skirt trim. Use weighted joint names to
    # separate the two, and compare to the skin atlas in the leg FLVER.
    def region(prefixes, body=False):
        selected = np.array([n['name'].startswith(prefixes) for n in nodes])
        faces = []
        for (p, _, _, groups), (ids, w) in zip(parts, offsets):
            use = (selected[ids] * w).sum(1) > .05
            for tex, tri in groups.items():
                if not tex.startswith("Lily_Ink") and (tex == 'Lily_Down_D') == body:
                    faces.append(p[tri[use[tri].any(1)]])
        result = np.concatenate(faces).astype(float)
        if not len(result):
            raise ValueError('No weighted triangles for ' + str(prefixes))
        return result

    def limbs(*bones):
        return region(tuple(side + bone for side in ('L_', 'R_') for bone in bones), True)

    skirt, thigh = region('Lily_Skirt_'), limbs('Thigh')
    forearm = limbs('Forearm', 'ForeArmTwist', 'Hand', 'Finger')
    return dict(skirt_thigh=intersections(skirt, thigh),
                sash_thigh=intersections(region('Lily_Sash_'), thigh),
                skirt_forearm_hand=intersections(skirt, forearm),
                sleeve_forearm_hand=intersections(region('Lily_Sleeve_'), forearm),
                veil_shoulder=intersections(region(('Lily_Veil_', 'Lily_Lace_')), limbs('Clavicle', 'UpperArm', 'UpArmTwist')))


def check(profile_path=WORK/'profile.json', decoded=WORK/'decoded',
          order_file=WORK/'geo/orders.json', output=OUTPUT):
    profile, orders = read_json(Path(profile_path)), read_json(Path(order_file))
    nodes = profile['target']
    bind = world(nodes)
    parts, textures, offsets, stats = load_skin(profile, Path(decoded), orders)
    summary = dict(profile=profile['name'], bones=len(nodes), parts=stats,
                   method='Decoded FLVER skin weights and XYZ rotations in degrees about bind-pose pivots.',
                   limits='Offline linear skinning only. No game, secondary physics or collision response.',
                   edge_metric='Each triangle contributes three edges. The 18 mm flag is a review aid.',
                   contact_metric='Selected noncoplanar triangle pairs crossing before physics. '
                                  'Regions use a >5% joint weight at any corner. Counts depend on tessellation.',
                   bind_intersections=contacts(nodes, parts, offsets), samples={})
    canvas = Image.new('RGB', (1980, 1190), '#191a2a')
    draw = ImageDraw.Draw(canvas)
    label, credit, note = [ImageFont.truetype('msyh.ttc', size) for size in (26, 24, 22)]
    for panel, (key, angle, title, pose) in enumerate(POSES):
        updated, edges = deform(nodes, bind, pose, parts, offsets)
        summary['samples'][key] = dict(view_deg=angle, joint_xyz_deg=pose, edge_growth=edges,
                                      max_edge_growth_mm=max(row['max_mm'] for row in edges.values()),
                                      intersections=contacts(nodes, updated, offsets))
        canvas.paste(render(updated, textures, (660, 1050), angle, 2), (panel*660, 0))
        draw.text((330+660*panel, 1083), title, anchor='mm', fill='#eedce8', font=label)
    draw.line((40, 1116, 1940, 1116), fill='#555266')
    draw.text((40, 1151), '莉莉     /     鸣潮 · 1010浣', anchor='lm', fill='#eedce8', font=credit)
    draw.text((1940, 1151), 'NIGHTREIGN     /     离线骨骼测试    ·    未模拟布料碰撞',
              anchor='rm', fill='#bdbcd6', font=note)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    report = output.with_suffix('.json')
    report.write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
    print(output, report)
    for key, sample in summary['samples'].items():
        print(key, sample['max_edge_growth_mm'], 'mm', sample['intersections'])
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg, default in [('profile_path', WORK/'profile.json'), ('decoded', WORK/'decoded'),
                         ('order_file', WORK/'geo/orders.json'), ('output', OUTPUT)]:
        parser.add_argument(arg, nargs='?', type=Path, default=default)
    check(**vars(parser.parse_args()))
