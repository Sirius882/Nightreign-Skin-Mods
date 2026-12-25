"""Check an NROC v2 asset and stress its triangulated proxy at 60 Hz.

This is a positional solver for offline QA. It does not invoke SponsorPose
or reproduce its integrator, friction model or collision broad phase.
"""
import argparse
import base64
import json
from pathlib import Path
import struct

import numpy as np
from scipy.spatial.transform import Rotation
if __package__:
    from .motion_check import world, length
else:
    from motion_check import world, length
from numba import njit


class Reader:
    def __init__(self, encoded):
        self.data = base64.b64decode(encoded, validate=True)
        self.offset = 0

    def record(self, fmt):
        obj = struct.Struct('<' + fmt)
        values = obj.unpack_from(self.data, self.offset)
        self.offset += obj.size
        return values

    def array(self, dtype, count):
        a = np.frombuffer(self.data, dtype, count=int(count), offset=self.offset)
        self.offset += a.nbytes
        return a


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def frames(xyz, faces):
    corners = xyz[faces]
    center = corners.mean(axis=1)
    a, b, _ = (corners - center[:, None, :]).transpose(1, 0, 2)
    return center, np.stack((a, b, np.cross(a, b)), axis=1)


def skin_points(indices, weights, transforms):
    a = transforms[weights['bone']]
    pos = np.einsum('nij,nj->ni', a[:,:3,:3], weights['p']) + a[:,:3,3]
    result = np.zeros((indices[-1]+1, 3))
    np.add.at(result, indices, pos * weights['w'][:,None])
    return result


def check_skirt_parents(profile, bindings, base_weights):
    # A serial chain can reconstruct the rest pose perfectly while applying
    # upstream cloth motion twice. Every display bone must follow the base skin
    # directly, in both the canonical skeleton and each part's local order.
    nodes = profile['target']
    names = [node['name'] for node in nodes]
    display = {name for name in names if name.startswith('Lily_Skirt_')}
    bound = {names[i] for i in bindings}
    check(display == bound and len(display) == len(bindings),
          f'Skirt display bone mismatch, missing {sorted(display-bound)}, extra {sorted(bound-display)}')
    drivers = np.unique(base_weights['bone'])
    check(len(drivers) == 1 and names[drivers[0]] == 'Spine', 'Skirt base skin must follow Spine alone')
    orders, parents = profile['partBoneOrders'], profile['partBoneParents']
    check(orders and len(orders) == len(parents), 'Missing skirt part hierarchy')
    for k, (order, links) in enumerate(zip([names, *orders], [[n['parent'] for n in nodes], *parents])):
        label = f'part order {k-1}' if k else 'target'
        index = {name:i for i,name in enumerate(order)}
        check(len(index) == len(links) == len(order) and 'Spine' in index,
              f'Invalid skirt hierarchy in {label}')
        for name in sorted(display):
            check(name in index and links[index[name]] == index['Spine'] < index[name],
                  f'{name} must be a direct child of Spine in {label}')
    return dict(display_bones=len(display), display_parent='Spine', part_orders=len(orders))


def decode(profile, *, binding_data=None):
    nodes = profile['target']
    motion = profile['secondaryMotion']
    cloth = motion['cloth'][0]
    bind = world(nodes)
    reader = Reader(cloth['asset'])
    magic,version,bones,pelvis,n,f,pin_count,nb,nr = reader.record('4s8I')
    check(magic == b'NROC' and version == 2 and bones == len(nodes), 'Invalid NROC header')
    check(nodes[pelvis]['name']=='Pelvis' and 0 < pin_count < n and nb > 0, 'Missing pelvis, pins or bindings')
    pos = reader.array('<f4',3*n).reshape(n,3).astype(float)
    slack = reader.array('<f4',n).astype(float)
    mask = reader.array('<u4',n)
    faces = reader.array('<u2',3*f).reshape(f,3).astype(int)
    pins = reader.array('<u2',pin_count).astype(int)
    check(np.isfinite(pos).all() and np.isfinite(slack).all() and slack.min()>=0, 'Invalid vertex data')
    check(faces.max()<n and pins.max()<n and len(set(pins))==pin_count, 'Invalid vertex reference')
    center,basis = frames(pos,faces)
    check(length(basis[:,2]).min()>1e-10,'Degenerate proxy triangles')
    report = dict(name=cloth['name'],format='NROC v2',bytes=len(reader.data),vertices=n,
                  faces=f,pins=pin_count,bindings=nb,rest_bones=nr)
    skins=[]
    for k in range(2):
        counts=reader.array('u1',n)
        check(counts.min() > 0, 'Missing skin weight')
        ids=np.repeat(np.arange(n),counts)
        w=reader.array([('bone','<u2'),('w','<f4'),('p','<f4',3)],len(ids))
        check(w['bone'].max()<bones and w['w'].min()>=0, 'Invalid weight')
        sums=np.bincount(ids,weights=w['w'])
        check(np.max(abs(sums-1))<1e-5, 'Non-unit skin weights')
        delta=length(pos-skin_points(ids,w,bind)).max()
        # The second skin may deliberately bias the leg-follow target. Lily
        # generates both skins at the same rest position and checks them both.
        if k == 0 or cloth['name']=='lily-skirt':
            check(delta<.0001, f'Skin {k} bind pose mismatch {delta} m')
        report[f'skin{k}_error_mm']=float(delta*1000)
        skins.append((ids,w))
    bindings=[]
    ids=[]
    for _ in range(nb):
        bone,count=reader.record('HH')
        pairs=reader.array([('face','<u2'),('w','<f4'),('inv','<f4',(3,3)),('offset','<f4',3)],count)
        check(count and bone<bones and pairs['face'].max()<f and pairs['w'].min()>=0,'Invalid triangle binding')
        check(abs(pairs['w'].sum()-1)<1e-5,'Non-unit binding weights')
        bindings.append(pairs)
        ids.append(bone)
    check(len(set(ids))==nb,'Multiply bound cloth bone')
    if cloth['name'] == 'lily-skirt':
        report.update(check_skirt_parents(profile, ids, skins[0][1]))
    if cloth['name']=='lily-veil':
        from veil_cloth import PREFIX,PARENT,COLS,TAIL
        index={node['name']:i for i,node in enumerate(nodes)}
        display={k for k in index if k.startswith(PREFIX)}
        check({nodes[i]['name'] for i in ids}==display and len(ids)==84,'Missing veil joint')
        check(all(nodes[i]['parent']==index[PARENT]for i in ids),'Nested veil joint')
        for local,parents in zip(profile['partBoneOrders'],profile['partBoneParents']):
            check(all(parents[local.index(k)]==local.index(PARENT)for k in display),'Nested local veil joint')
        check(set(skins[0][1]['bone'])=={index['Head'],index[PARENT]},'Veil attachment mismatch')
        check(np.array_equal(pins,np.arange(COLS)) and not np.any(mask[pins]),'Unstable pinned edge')
        # A bridge across the free hems would force both to turn as one.
        fork=n-2*5*TAIL
        independent=np.where(faces<fork,0,np.where(faces<fork+5*TAIL,1,2))
        check(not np.any((independent==1).any(1)&(independent==2).any(1)),'Bridged hems')
        check(len(np.unique(faces))==n,'Unused cloth vertex')
        report.update(free_panels=2,display_parent=PARENT,free_rows=TAIL)
    report['chain_overlap']=sorted({n['bone'] for c in motion['chains'] for n in c['nodes']} &
                                    {nodes[k]['name'] for k in ids})
    check(not report['chain_overlap'],'A cloth bone is also a chain driver')
    pairs=np.concatenate(bindings)
    grouped=np.repeat(np.arange(nb),[len(x) for x in bindings])
    bone_ids=np.asarray(ids)
    if binding_data is not None:
        binding_data.update(pairs=pairs,grouped=grouped,bone_ids=bone_ids)
    def mapped(x):
        c,h=frames(x,faces)
        index=pairs['face']
        loc=c[index]+np.einsum('ni,nij->nj',pairs['offset'],h[index])
        xyz=np.zeros((nb,3))
        np.add.at(xyz,grouped,loc*pairs['w'][:,None])
        return xyz
    err=length(mapped(pos)-bind[bone_ids,:3,3]).max()
    inv=pairs['inv']@basis[pairs['face']]
    rot=np.zeros((nb,3,3))
    np.add.at(rot,grouped,inv*pairs['w'][:,None,None])
    rot_err=np.abs(rot-bind[bone_ids,:3,:3].transpose(0,2,1)).max()
    report.update(binding_error_mm=float(err*1000),rotation_error=float(rot_err))
    check(err < .0001 and rot_err < .005, f'Broken rest bindings {err=} {rot_err=}')
    rest=reader.array([('id','<u2'),('mat','<f4',(4,4))],nr)
    check(len(set(rest['id']))==nr and rest['id'].max()<bones,'Invalid rest skeleton')
    rest_error=np.abs(rest['mat'].transpose(0,2,1)-bind[rest['id']]).max()
    check(rest_error < .0001, f'Wrong rest matrices {rest_error}')
    report['rest_matrix_error']=float(rest_error)
    tail=reader.array([('v','<u2'),('c','<u2'),('d','<f4')],reader.record('I')[0])
    check(reader.offset==len(reader.data),'Unexpected trailing bytes')
    lookup={c['name']:c for c in motion['colliders']}
    caps=[lookup[k] for k in cloth['colliders']]
    check(len(caps)<=32 and all(int(k)>>len(caps)==0 for k in mask),'Out-of-range collision mask')
    check(((tail['v']<n)&(tail['c']<len(caps))&(tail['d']>=0)).all(),'Invalid collision exceptions')
    report.update(colliders=len(caps),exceptions=len(tail),masked_vertices=int(np.count_nonzero(mask)))
    return report,cloth,bind,nodes,skins,pos,slack,mask,faces,pins,mapped,caps,tail


@njit(cache=True)
def project(x, goal, old, edges, sizes, fixed, caps, limits, leg_caps, move,
            compression, stretch, bending, shape, reach, gravity, retention):
    # Semi-implicit prediction in the origin-relative frame.
    n=len(x)
    for i in range(n):
        for j in range(3):
            v=x[i,j]
            x[i,j]=v+(v-old[i,j])*retention-move[j]
            old[i,j]=v
        x[i,1]-=gravity
        for j in range(3):
            x[i,j]+=(goal[i,j]-x[i,j])*shape[i]
            if fixed[i]:
                x[i,j]=goal[i,j]
    contacts=0
    leg_contacts=0
    for step in range(5):
        for k in range(len(edges)):
            a,b=edges[k,0],edges[k,1]
            free=2-int(fixed[a])-int(fixed[b])
            if not free:
                continue
            dx=x[b,0]-x[a,0]
            dy=x[b,1]-x[a,1]
            dz=x[b,2]-x[a,2]
            dist=np.sqrt(dx*dx+dy*dy+dz*dz)
            factor=bending if edges[k,2] else (compression if dist<sizes[k] else stretch)
            if dist>1e-12:
                correction=(dist-sizes[k])/(dist*(free+factor))
                for j in range(3):
                    v=(x[b,j]-x[a,j])*correction
                    if not fixed[a]:x[a,j]+=v
                    if not fixed[b]:x[b,j]-=v
        for i in range(n):
            if fixed[i]:continue
            dist2=0.
            for j in range(3):
                dist2+=(x[i,j]-goal[i,j])**2
            if dist2>reach[i]**2:
                frac=reach[i]/np.sqrt(dist2)
                for j in range(3):x[i,j]=goal[i,j]+frac*(x[i,j]-goal[i,j])
            for k in range(len(caps)):
                limit=limits[i,k]
                if limit<=0:continue
                dx=x[i,0]-caps[k,0]
                dy=x[i,1]-caps[k,1]
                dz=x[i,2]-caps[k,2]
                t=dx*caps[k,3]+dy*caps[k,4]+dz*caps[k,5]
                t=max(-caps[k,6],min(t,caps[k,6]))
                dx-=t*caps[k,3]
                dy-=t*caps[k,4]
                dz-=t*caps[k,5]
                dist=np.sqrt(dx*dx+dy*dy+dz*dz)
                if 1e-12<dist<limit:
                    contacts+=1
                    if leg_caps[k]:leg_contacts+=1
                    offset=limit/dist-1
                    x[i,0]+=dx*offset
                    x[i,1]+=dy*offset
                    x[i,2]+=dz*offset
    return contacts,leg_contacts


def setup(profile, expanded=False, binding_data=None):
    report,cloth,bind,nodes,skins,rest,slack,mask,faces,pins,mapped,colliders,tail=decode(profile,binding_data=binding_data)
    names={node['name']:i for i,node in enumerate(nodes)}
    param=cloth['params']
    edge_map={}
    for a,b,c in faces:
        for i,j,k in ((a,b,c),(b,c,a),(c,a,b)):
            key=tuple(sorted((i,j)))
            edge_map.setdefault(key,[]).append(k)
    edges=[(i,j,0) for i,j in edge_map]
    edge_count=len(edges)
    edges.extend((a[0],a[1],1) for a in edge_map.values() if len(a)==2)
    edges=np.asarray(edges,np.int32)
    sizes=length(rest[edges[:,0]]-rest[edges[:,1]])
    check(sizes.min()>1e-7,'Zero-length cloth constraint')
    fixed=np.zeros(len(rest),bool)
    fixed[pins]=True
    caps=np.zeros((len(colliders),7))
    limits=np.full((len(rest),len(colliders)),0.)
    bones=np.asarray([names[c['bone']] for c in colliders])
    centers=np.asarray([c['position'] for c in colliders])
    axes=Rotation.from_quat([c['rotation'] for c in colliders]).apply([0,1,0])
    extra=param.get('shellMargin',0) if expanded else 0.
    for k,c in enumerate(colliders):
        check(c['shapeType'] in (0,1,3) and not c['insideBounds'],'Expected outward spheres/capsules')
        r=c['radius']
        if c['shapeType']==3:
            # Some reference costumes specify two local endpoints. Bound the
            # tapered section by a conservative capsule for this offline test.
            segment=np.asarray(c['pointB'])-centers[k]
            centers[k]+=segment*.5
            caps[k,6]=length(segment)*.5
            axes[k]=segment/max(1e-10,length(segment))
            r=max(r,c['radiusEnd'])
        elif c['shapeType']==1:
            caps[k,6]=max(c['height']/2-c['radius'],0)
        limits[(mask & (1<<k))!=0,k]=r+param['radius']+extra
    for v,k,d in tail:
        limits[v,k]=min(limits[v,k],d)
    left=names['L_Thigh']
    leg={left}
    for i,node in enumerate(nodes):
        if node['parent'] in leg:leg.add(i)
    leg=sorted(leg)
    leg_caps=np.isin(bones,leg)
    pivot=bind[left,:3,3]
    steps=int(param['substeps'])
    check(0 < steps <= 10,'Unexpected substep count')
    dt=1/(60*steps)
    strength=[param[k+'Compliance']/dt**2 for k in ('compress','stretch','bend')]
    level=1-np.clip((rest[:,1]-rest[:,1].min())/np.ptp(rest[:,1]),0,1)
    shape=param['shapeTip']+(param['shapeRoot']-param['shapeTip'])*(1-level)**param.get('shapePower',3)
    shape=1-(1-np.clip(shape*.3+.008,0,1))**(1/steps)
    reach=param['rangeRoot']+(param['rangeTip']-param['rangeRoot'])*level+slack
    from types import SimpleNamespace
    return SimpleNamespace(report=report,bind=bind,skins=skins,rest=rest,faces=faces,pins=pins,
        mapped=mapped,colliders=colliders,param=param,edges=edges,edge_count=edge_count,
        sizes=sizes,fixed=fixed,caps=caps,limits=limits,bones=bones,centers=centers,axes=axes,
        leg=leg,leg_caps=leg_caps,pivot=pivot,steps=steps,dt=dt,strength=strength,
        shape=shape,reach=reach,extra=extra)


def solve(profile, expanded=False):
    s=setup(profile,expanded)
    report,bind,skins,rest,pins,mapped=s.report,s.bind,s.skins,s.rest,s.pins,s.mapped
    colliders,param,edges,edge_count,sizes,fixed=s.colliders,s.param,s.edges,s.edge_count,s.sizes,s.fixed
    caps,limits,bones,centers,axes=s.caps,s.limits,s.bones,s.centers,s.axes
    leg,leg_caps,pivot,steps,dt=s.leg,s.leg_caps,s.pivot,s.steps,s.dt
    strength,shape,reach,extra=s.strength,s.shape,s.reach,s.extra
    x=rest.copy()
    old=x.copy()
    old_shift=older_shift=np.zeros(3)
    records=[]
    def ease(t):
        t=min(1.,max(0.,t))
        return t**3*(10-15*t+6*t*t)
    for frame in range(423):
        ct=leg_hits=0
        depth=0.
        for sub in range(steps):
            t=frame+sub/steps
            shift=np.array([.56*ease((t-72)/30),0.,0.])
            move=(shift-2*old_shift+older_shift)*(1-param.get('inertiaCarry',.3))
            older_shift,old_shift=old_shift,shift
            angle=42*(ease((t-116)/24)-ease((t-158)/24))
            pose=bind.copy()
            if angle>0:
                r=Rotation.from_euler('x',angle,degrees=True).as_matrix()
                pose[leg,:3,:3]=r@bind[leg,:3,:3]
                pose[leg,:3,3]=(bind[leg,:3,3]-pivot)@r.T+pivot
            caps[:,:3]=pose[bones,:3,3]+np.einsum('nij,nj->ni',pose[bones,:3,:3],centers)
            caps[:,3:6]=np.einsum('nij,nj->ni',pose[bones,:3,:3],axes)
            target=skin_points(*skins[0],pose)
            follow=skin_points(*skins[1],pose)
            goal=target+(follow-target)*param.get('legFollow',.75)
            goal[pins]=target[pins]
            hits,touches=project(x,goal,old,edges,sizes,fixed,caps,limits,leg_caps,move,
                             *strength,shape,reach,param['gravity']*dt*dt,
                             (1-param['damping'])**(1/steps))
            ct+=hits
            leg_hits+=touches
        if frame==71:
            base=x.copy()
            ref=mapped(x)
        if frame<71:continue
        # Measure overlap after the last projection, not the solver correction.
        for k,c in enumerate(colliders):
            d=x-caps[k,:3]
            d-=np.clip(d@caps[k,3:6],-caps[k,6],caps[k,6])[:,None]*caps[k,3:6]
            depth=max(depth,float((limits[:,k]-length(d))[~fixed].max()))
        gap=length(x[edges[:edge_count,0]]-x[edges[:edge_count,1]])-sizes[:edge_count]
        records.append((frame,angle,length(x-base).max(),length(mapped(x)-ref).max(),ct,depth,
                        gap.max(),length(x[pins]-goal[pins]).max(),length(x-old).max()/dt,leg_hits))
    s=np.asarray(records)
    check(np.isfinite(s).all(),'Nonfinite simulation')
    report.update(method='Offline particle projection, 60 Hz, 0.56 m side step, 42 degree left hip flexion. No game runtime.',
                  limitations='Approximate compliance, bending and vertex contacts. Tapered capsules use the larger radius. No self-contact or swept edge solver.',
                  added_margin_mm=extra*1000,edge_count=edge_count,substeps=steps,max_pin_error_mm=s[:,7].max()*1000,
                  max_edge_growth_mm=s[:,6].max()*1000,max_residual_overlap_mm=s[:,5].max()*1000,
                  drift_at_2s_mm=s[s[:,0]==302,2][0]*1000,
                  last_10_frames_drift_mm=s[-10:,2].max()*1000,final_speed_mm_s=s[-1,8]*1000,
                  mean_final_offset_mm=float(length(x-base).mean()*1000),
                  slide_peak_mm=s[(s[:,0]>=72)&(s[:,0]<116),2].max()*1000,
                  raised_leg_peak_mm=s[(s[:,0]>=116)&(s[:,0]<182),2].max()*1000,
                  binding_peak_mm=s[:,3].max()*1000,contact_frames=int((s[:,4]>0).sum()),
                  raised_leg_contact_frames=int(((s[:,9]>0)&(s[:,1]>0)).sum()))
    return report


def run(profile,output):
    data=json.loads(Path(profile).read_text('utf-8-sig'))
    # Lily's exception distances use collider radius + particle radius.
    # Separately test the conservative case of applying shell margin to
    # every capsule, since native handling of this option is unverified.
    report=solve(data)
    expanded=solve(data,expanded=True)
    report['expanded_capsule_stress']={k:v for k,v in expanded.items()
        if k.endswith('_mm') or k.endswith('_mm_s') or k.endswith('_frames')}
    if any(c['name']=='lily-veil'for c in data['secondaryMotion']['cloth']):
        from veil_cloth import view
        v=view(data)
        report['veil']=solve(v)
        expanded=solve(v,expanded=True)
        report['veil']['expanded_capsule_stress']={k:x for k,x in expanded.items()
            if k.endswith(('_mm','_mm_s','_frames'))}
    text=json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)
    print(text)
    if output:
        output=Path(output)
        output.parent.mkdir(exist_ok=True,parents=True)
        output.write_text(text,encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile',type=Path)
    parser.add_argument('output',type=Path,nargs='?')
    run(**vars(parser.parse_args()))
