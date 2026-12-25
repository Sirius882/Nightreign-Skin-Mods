"""Run the decoded NROC proxy with the same articulated input as motion_suite.

This independent projection check omits the native swept edges and friction.
Frames are in the moving Spine2 frame. The optional skin output maps the cloth
back to all 100 triangle-driven display joints via fitted proper rotations.
"""
import json
from pathlib import Path
from scipy.interpolate import CubicSpline
import numpy as np
from motion_suite import track,sample,world,length,ROOT,read
from panel_check import RANGES,mm
from cloth_check import setup,frames,project,skin_points

def carrier(skin,root):
    """Recover world rotations and root-relative translations, excluding path."""
    basis=root@skin[:,0,:,:3].transpose(0,2,1)
    a=np.empty_like(skin)
    a[:,:,:,:3]=basis[:,None]@skin[:,:,:,:3]
    a[:,:,:,3]=np.einsum('fij,fnj->fni',basis,skin[:,:,:,3]-skin[:,0:1,:,3])
    return basis,a

def map_bones(pos,pose,s,bindings):
    ids,grouped,pairs=[bindings[k] for k in ('bone_ids','grouped','pairs')]
    _,h=frames(pos,s.faces)
    inv=pairs['inv']@h[pairs['face']]
    m=np.zeros((len(ids),3,3))
    np.add.at(m,grouped,inv*pairs['w'][:,None,None])
    u,_,v=np.linalg.svd(m)
    u[:,:,2]*=np.linalg.det(u@v)[:,None]
    R=(u@v).transpose(0,2,1)
    pose[ids,:,:3]=R
    pose[ids,:,3]=s.mapped(pos)-np.einsum('nij,nj->ni',R,s.bind[ids,:3,3])

def drive(profile,skin,mirror,*,bake=False,ticks=None):
    bindings={}
    s=setup(profile,binding_data=bindings)
    p=s.param
    if ticks is None:ticks=track(profile['target'],s.bind,mirror)
    t,_,path,root,_,_=ticks
    basis,a=carrier(skin,root)
    n=len(t)
    pose=a[:,:len(profile['source'])]@s.bind[:len(profile['source'])]
    # Interpolate target particles and capsule axes between 60 Hz poses.
    target=np.array([skin_points(*s.skins[0],q)for q in pose])
    follow=np.array([skin_points(*s.skins[1],q)for q in pose])
    goal=target+(follow-target)*p.get('legFollow',.75)
    goal[:,s.pins]=target[:,s.pins]
    cs=pose[:,s.bones][:,:,:,3]+np.einsum('fkij,kj->fki',pose[:,s.bones,:,:3],s.centers)
    axes=np.einsum('fkij,kj->fki',pose[:,s.bones,:,:3],s.axes)
    sub=np.maximum(0,(np.arange(n*s.steps)+1-s.steps)*s.dt)
    def interp(q):
        return CubicSpline(t,q,axis=0)(sub)
    path,gs,cs,axes=map(interp,(path,goal,cs,axes))
    axes/=np.maximum(1.e-12,length(axes)[...,None])
    x=target[0].copy()
    old=x.copy()
    edges=s.edges[:s.edge_count]
    out=np.zeros((n,len(x),3))
    records=[]
    idx=0
    for f in range(n):
        for tick in range(s.steps):
            move=(path[idx]-2*path[max(0,idx-1)]+path[max(0,idx-2)])*(1-p['inertiaCarry'])
            move[1]*=1-p.get('followVertical',0.)
            s.caps[:,:3]=cs[idx]
            s.caps[:,3:6]=axes[idx]
            project(x,gs[idx],old,s.edges,s.sizes,s.fixed,s.caps,s.limits,s.leg_caps,move,
                    *s.strength,s.shape,s.reach,p['gravity']*s.dt**2,(1-p['damping'])**(1/s.steps))
            idx+=1
        gap=length(x[edges[:,0]]-x[edges[:,1]])-s.sizes[:s.edge_count]
        d=x[:,None]-s.caps[None,:,:3]
        proj=(d*s.caps[None,:,3:6]).sum(2)
        d-=np.clip(proj,-s.caps[:,6],s.caps[:,6])[:,:,None]*s.caps[None,:,3:6]
        depth=np.maximum(0.,s.limits-length(d))[~s.fixed]
        pin=length(x[s.pins]-target[f,s.pins]).max()
        out[f]=x@basis[f]+skin[f,0,:,3]
        if bake:map_bones(out[f],skin[f],s,bindings)
        records.append([pin,gap.max(),depth.max(),np.percentile(gap,99)])
    if not np.isfinite(out).all():raise ValueError('Invalid proxy positions')
    stats=np.asarray(records)
    # Follow the garment's moving attachment, and sample both hems of
    # a forked proxy in the correct order. Only the skirt has closed rings.
    veil=s.report['name']=='lily-veil'
    anchor=next(i for i,k in enumerate(profile['target'])if k['name']==('Head' if veil else 'Spine'))
    rel=(out-skin[:,anchor,None,:,3])@skin[:,anchor,:,:3]
    if veil:
        from veil_cloth import surface,world_matrices
        idx=surface(world_matrices(profile['target']))[-1][:,-1].ravel()
        hem=rel[:,idx]
    else:hem=rel[:,-len(s.pins):]
    err=length(hem-hem[75:120].mean(axis=0))
    result=dict(max_pin_error_mm=mm(stats[:,0].max()),max_edge_growth_mm=mm(stats[:,1].max()),
                worst_frame=int(stats[:,1].argmax()),max_residual_overlap_mm=mm(stats[:,2].max()),
                max_edge_growth_p99_mm=mm(stats[:,3].max()),recovery_drift_mm=mm(length(hem[-12:]-hem[-1]).max()))
    for label,(i,j) in RANGES.items():
        if i>=len(out):continue
        result[label]=dict(hem_p95_mm=mm(np.percentile(err[i:j],95)),hem_peak_mm=mm(err[i:j].max()),
           max_edge_growth_mm=mm(stats[i:j,1].max()),max_overlap_mm=mm(stats[i:j,2].max()))
    return result,out

def solve_veil(profile,data,mirror,ticks,stats=None):
    # Save the kinematic tip positions before fitting the new surface.
    from veil_cloth import view,PREFIX
    tr,delta,tags,names,end,skin=data
    n=profile['target']
    ext=[i for i,x in enumerate(n) if x['name'].startswith(PREFIX)]
    assert len(ext)==84
    rest=world(n)[ext,:3,3]
    keys=[n[i]['name'] for i in ext]
    last=[]
    for i,k in enumerate(keys):
        j=int(k[-2:])
        tip=k[:-2]+f'{j+1:02}'
        last.append(rest[keys.index(tip)] if tip in keys else rest[i]+.78*(rest[i]-rest[i-1]))
    target=np.array(last)
    def place():
        return np.einsum('fkij,kj->fki',skin[:,ext,:,:3],target)+skin[:,ext][:,:,:,3]
    bound=place()
    report,_=drive(view(profile),skin,mirror,bake=True,ticks=ticks)
    if stats is not None:stats.update(report)
    real=place()
    change=(real-bound)@skin[:,0,:,:3]
    assert not set(keys).intersection(names)
    return (np.concatenate((tr,real),axis=1),np.concatenate((delta,change),axis=1),
            tags+tuple(k.split('_')[1]for k in keys),names+tuple(keys),end+tuple(target),skin)

def coupled(profile,mirror,*,ticks=None):
    """Drive the skirt first, then solve strands against its moving guards."""
    if ticks is None:ticks=track(profile['target'],world(profile['target']),mirror)
    base=sample(profile,mirror,skin_frames=True,ticks=ticks,with_veil=False)[-1]
    stats,_=drive(profile,base,mirror,bake=True,ticks=ticks)
    results={}
    frames=sample(profile,mirror,ticks=ticks,skin_frames=True,external=base,veil_stats=results)
    if results:stats['veil']=results
    return stats,frames

if __name__=='__main__':
    import argparse,hashlib
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidate',type=Path,default=ROOT/'dist/dynamic/pose-retarget/Lily-7900.json')
    ap.add_argument('--output',type=Path,default=ROOT/'temp/skirt-track.json')
    args=ap.parse_args()
    p=json.loads(read(args.candidate))
    report=dict(sha256=hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
        method='Offline proxy, same bidirectional input as motion_suite. Hem relative to the waist, excluding initial settling. No native self-contact, swept edges, drag or friction.',
        directions=[])
    for m in (1,-1):
        skin=sample(p,m,skin_frames=True)[-1]
        row,_=drive(p,skin,m,bake=True)
        if not np.allclose(np.linalg.det(skin[:,:,:,:3]),1,atol=1e-4):raise ValueError('Bad rotation')
        report['directions'].append(row)
        print(m,row,flush=True)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
