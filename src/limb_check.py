"""Check native roll helpers on the exported Lily meshes against rigid limb skinning.

The comparison collapses the weights of each helper onto its parent without
changing the rest geometry, face topology, or any cloth influence. Synthetic
roll tests are independent of gameplay and use actual 8-bit FLVER weights.
Optional snapshot replay preserves measured local roll, adjusting only its pivot.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from secondary import world_matrices
from limb_weights import SEGMENTS, HELPERS


def load(path):
    return path.read_text(encoding='utf-8-sig')


def limbs(nodes):
    world = world_matrices(nodes)
    idx = {n['name']:i for i,n in enumerate(nodes)}
    used = {n['parent'] for n in nodes}
    for side in ('L_', 'R_'):
        for k,(base,end,helper) in enumerate(SEGMENTS):
            a = world[side+base][:3,3]
            b = world[side+end][:3,3]
            unit = (b-a)/np.linalg.norm(b-a)
            roll = [idx[side+helper+s] for s in ('','1')]
            i = idx[side+base]
            for j in roll:
                assert nodes[j]['parent']==i and j not in used
                q = world[nodes[j]['name']][:3,3]
                assert np.linalg.norm(np.cross(q-a,unit)) < 1e-6
            yield k, i, idx[side+end], roll, unit, a, side


def twist(nodes, k, degrees):
    result = np.repeat(np.eye(4)[None],len(nodes),0)
    helpers = {}
    def turn(origin, rotation, angle):
        r = np.eye(4)
        r[:3,:3] = Rotation.from_rotvec(rotation*angle,degrees=True).as_matrix()
        r[:3,3] = origin-r[:3,:3]@origin
        return r
    for kind,base,end,roll,u,a,side in limbs(nodes):
        if k != kind:
            continue
        angle = degrees if side=='L_' else -degrees
        helpers[base if k%2==0 else end] = turn(a,u,angle)
        # The proximal correctors unwind the rotated parent. The distal
        # correctors distribute the corresponding hand or foot rotation.
        for j,amount in zip(roll,(1.,.5)):
            helpers[j] = turn(a,u,amount*angle*(-1 if k%2==0 else 1))
    for j,n in enumerate(nodes):
        if n['parent']>=0:
            result[j] = result[n['parent']]
        if j in helpers:
            result[j] = result[j]@helpers[j]
    return result


def actual(folder, nodes, part):
    """Replay snapshots from old or current builds with identical non-roll bones."""
    if not folder:
        return
    world = world_matrices(nodes)
    compare = [j for j,n in enumerate(nodes) if n['name'] not in HELPERS]
    bind = np.asarray(list(world.values()))
    for f in sorted(folder.glob('NR-PoseRetarget-*-part'+str({'hd':2,'lg':5}[part])+'-*-skin.json')):
        sample = json.loads(load(f))
        bones = sample['bones']
        if [n['name'] for n in bones] != list(world):
            continue
        def matrices(key):
            T = np.repeat(np.eye(4)[None],len(nodes),0)
            T[:,:3] = np.array([n[key] for n in bones]).reshape(-1,3,4)
            return T
        pose = matrices('actualSkin')
        before = np.linalg.inv(pose)@matrices('worldAfter')
        if np.max(np.abs((before-bind)[compare])) > 1e-5:
            continue
        for _,i,_,roll,_,_,_ in limbs(nodes):
            for j in roll:
                assert bones[j]['correctiveOwned']
                pose[j,:3,3] = pose[i,:3,3]+(pose[i,:3,:3]-pose[j,:3,:3])@bind[j,:3,3]
        yield str(sample['pid'])+'-'+str(sample['frame']),pose


def export(profile, folder, snapshots=None):
    nodes = json.loads(load(profile))['target']
    names = [n['name'] for n in nodes]
    out = dict(sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),
               description='Absolute edge-length changes in millimetres, non-outline edges longer than 0.7 mm. '
               'Rigid control reassigns the same FLVER helper weights to parent bones. '
               'Synthetic axial rotations and optional static matrix replay only.',
               parts={})
    parent = np.arange(len(names))
    section = np.full(len(names), -1)
    for k,i,_,roll,_,_,_ in limbs(nodes):
        parent[roll] = i
        section[i] = k
    for part in ('lg','hd'):
        path, = folder.glob(part+'_m_*.npz')
        order = json.loads(load(path.with_suffix('.order.json')))
        with np.load(path,allow_pickle=False) as a:
            ids = np.array([names.index(n) for n in order])[a['bones']]
            w = a['weights']/255.
            p = a['pos'].astype(float)
            tri = a['tri'][np.char.find(a['mat'],'Ink')<0]
        assert np.allclose(w.sum(1),1)
        helper = (parent[ids]!=ids)&(w>0)
        used = [names[j] for j in np.unique(ids[helper])]
        if part=='lg':
            assert set(used)==set(HELPERS)
        else:
            assert used
        stats = dict(helpers=used,weighted_vertices=int(np.any(helper,1).sum()),roll={},replay={})
        out['parts'][part]=stats
        edges = np.unique(np.sort(np.vstack([tri[:,[0,1]],tri[:,[0,2]],tri[:,[1,2]]]),1),axis=0)
        distance = lambda pos,e: np.linalg.norm(pos[e[:,0]]-pos[e[:,1]],axis=1)*1000
        lengths = distance(p,edges)
        coords = np.column_stack([p,np.ones(len(p))])
        rigid = parent[ids]
        def check(pose,region):
            mask = np.any(((section[rigid]>=0) if region<0 else section[rigid]==region)&(w>0),1)
            active = np.any(mask[edges],1)&(lengths>.7)
            metrics = {}
            for label,index in [('rigid',rigid),('fitted',ids)]:
                skin = np.einsum('ni,nijk->njk',w,pose[index,:3])
                q = np.einsum('nkj,nj->nk',skin,coords)
                delta = abs(distance(q,edges[active])-lengths[active])
                assert np.isfinite(delta).all()
                metrics[label] = dict(edges=len(delta),mean_mm=float(delta.mean()),
                                      p95_mm=float(np.percentile(delta,95)),
                                      p99_mm=float(np.percentile(delta,99)),
                                      max_mm=float(delta.max()))
            return metrics
        for k,angle in enumerate([35,55,30,25]):
            if k>1 and part=='hd':
                continue
            for sign in [1,-1]:
                key = SEGMENTS[k][0]+f'{sign*angle:+d}'
                metrics = check(twist(nodes,k,sign*angle),k)
                if part=='lg':
                    assert metrics['fitted']['p95_mm']<metrics['rigid']['p95_mm'],key
                stats['roll'][key]=metrics
        for name,pose in actual(snapshots,nodes,part):
            stats['replay'][name]=check(pose,-1)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('profile','decoded','output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--snapshots',type=Path)
    args = parser.parse_args()
    result = export(args.profile,args.decoded,args.snapshots)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    for part,stats in result['parts'].items():
        print(part,len(stats['helpers']),'helpers',stats['weighted_vertices'],'weighted vertices')
        for runs in (stats['roll'],stats['replay']):
            for label,v in runs.items():
                print(label,'p95 mm',round(v['rigid']['p95_mm'],4),'->',round(v['fitted']['p95_mm'],4))

