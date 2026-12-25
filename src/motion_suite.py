"""Articulated 60 Hz regression for the Lily tuning and reference long strands.

This is a reproducible sensitivity test, not a copy of the native engine.
Body motion is prescribed, including head counterrotation and arm swing.
All geometry uses metres. No game input or runtime writes.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from motion_check import world, unit, length
from preview import ROOT
from numba import njit

def read(p):
    return Path(p).read_text('utf-8-sig')

def easing(t):
    t=np.clip(t,0,1)
    return t**3*(10+t*(-15+6*t))

def track(nodes,bind,mirror):
    t=np.arange(720)/60
    run=easing((t-2)/.38)*(1-easing((t-7.6)/.34))
    p=2*np.pi*(t-2)*1.54
    yaw=mirror*(168*easing((t-4)/.42)-174*easing((t-4.85)/.39))
    spin=np.gradient(yaw)/13
    u=np.clip((t-6.1)/.74,0,1)
    air=np.sin(np.pi*u)
    crouch=np.exp(-((t-6.014)/.077)**2)+np.exp(-((t-6.915)/.079)**2)
    step=run*(1-air)
    velocity=4.65*run*(1-.72*np.abs(spin))
    path=np.c_[np.zeros_like(t),.024*(1-np.cos(2*p))*step+3.2*u*(1-u)-.082*crouch,
               -np.cumsum(velocity)/60]
    # Keep the trajectory continuous as the root changes direction.
    path[:,0]=-np.cumsum(velocity*np.sin(np.deg2rad(yaw)))/60
    path[:,2]=-np.cumsum(velocity*np.cos(np.deg2rad(yaw)))/60
    breathe=np.sin(1.74*t)*.68*(1-easing((t-8.3)/.5))
    a={'Spine':(-6*run-6*crouch+breathe,step*4*np.sin(p),0),
       'Spine2':(-5*run-4*crouch,step*7*np.sin(p)+12*spin,3*spin),
       'Head':(8*run-breathe,-6*step*np.sin(p)+23*spin+3*breathe,0)}
    for side,s in [('L',1),('R',-1)]:
        phase=s*np.sin(p)
        a[side+'_UpperArm']=(-31*step*phase-13*run+12*air,0,s*(-18+37*air))
        a[side+'_Forearm']=(8+44*run-20*air,0,-4*s)
        a[side+'_Thigh']=(step*(14+32*phase)+(36+16*s)*air+20*crouch,0,0)
        a[side+'_Calf']=(-step*(20+20*phase)-40*air-26*crouch,0,0)
    active=[i for i,n in enumerate(nodes) if n['name'] in a]
    angles=[np.array(np.broadcast_arrays(*a[nodes[i]['name']],t)[:3]).T for i in active]
    rotations=Rotation.from_euler('xyz',np.vstack(angles),degrees=True).as_matrix().reshape(len(active),len(t),3,3)
    return t,velocity,path,Rotation.from_euler('y',yaw[:,None],degrees=True).as_matrix(),np.array(active),rotations

@njit(cache=True)
def normal(v):
    return v/max(1e-12,np.sqrt(v@v))

@njit(cache=True)
def project_tip(point,base,axis,ln,cos_a,sin_a):
    v=normal(point-base)
    co=v@axis
    if co<cos_a:
        v=cos_a*axis+sin_a*normal(v-co*axis)
    return base+v*ln

@njit(cache=True)
def integrate(t,speed,path,root,active,rotations,parents,rest,ids,end,params,contact,capbones,caplocal,anchor,links,skin,external):
    # Integrate inertial displacement relative to the moving, kinematic tip.
    # Rotate offsets into the new frame, separately limit every chain link.
    count=len(ids)
    trace=np.empty((len(t),count,3))
    arm=np.empty((len(t),count,3))
    previous=np.zeros((count,3))
    older=np.zeros_like(previous)
    diff=np.zeros_like(previous)
    before=np.zeros_like(previous)
    identity=np.eye(3)
    index=np.full(len(rest),-1)
    for j,i in enumerate(active):index[i]=j
    R=np.empty((len(rest),3,3))
    P=np.empty_like(rest)
    caps=caplocal.copy()
    # The first two frames initialize acceleration history.
    for f in range(len(t)):
        for i in range(len(rest)):
            parent=parents[i]
            if parent<0:
                R[i]=root[f]
                P[i]=root[f]@rest[i]+path[f]
            else:
                P[i]=P[parent]+R[parent]@(rest[i]-rest[parent])
                R[i]=R[parent]
            if index[i]>=0:R[i]=R[i]@rotations[index[i],f]
        for j,b in enumerate(capbones):
            if b>=150 and len(external):
                # One-way contact on an already solved display joint. The
                # supplied skin matrices are relative to the moving torso.
                ext=external[f,b]
                R[b]=R[anchor]@np.ascontiguousarray(ext[:,:3])
                P[b]=P[anchor]+R[anchor]@(np.ascontiguousarray(ext[:,:3])@rest[b]+ext[:,3]-rest[anchor])
            caps[j,:3]=R[b]@caplocal[j,:3]+P[b]
            caps[j,3:6]=R[b]@caplocal[j,3:6]
        for k,i in enumerate(ids):
            pull,spring,stiff,gravity,immobile,radius,angle,wind,s0,s1,follow,runspring,vertical,weight,phase,amp,freq=params[k,:17]
            parent=parents[i]
            vector=end[k]-rest[i]
            ln=np.sqrt(vector@vector)
            virtual=R[i]@vector
            goal=P[i]+virtual
            accel=goal-2*previous[k]+older[k] if f>1 else np.zeros(3)
            older[k]=previous[k]
            previous[k]=goal
            factor=min(1.,max(0.,(speed[f]-s0)/(s1-s0)))
            imm=immobile+(follow-immobile)*factor
            retention=.45+.43*(spring+factor*(runspring-spring))
            attraction=.033+.24*pull+.1*stiff
            inertia=accel*(1-imm)
            inertia[1]=accel[1]*(1-vertical)
            free=(1-attraction)*diff[k]+retention*(diff[k]-before[k])-inertia
            free[1]-=gravity*9.81/3600.
            free[0]+=wind*np.sin(4.2*t[f]+phase)/520.+amp*ln*attraction*np.sin(freq*t[f]+phase)*(1-factor)
            free[2]+=wind*np.sin(3.35*t[f]+phase)/655.
            x=goal+free
            pos=P[parent]+R[parent]@(rest[i]-rest[parent])
            axis=normal((1-weight)*virtual+weight*(R[anchor]@vector))
            ca,sa=np.cos(angle),np.sin(angle)
            x=project_tip(x,pos,axis,ln,ca,sa)
            for rep in range(6):
                changed=False
                for idc in contact[k]:
                    if idc<0:break
                    d=x-caps[idc,:3]
                    n=caps[idc,3:6]
                    proj=d@n
                    if caps[idc,8]==2:
                        depth=radius-proj
                        direction=n.copy()
                    else:
                        d-=n*min(caps[idc,6],max(-caps[idc,6],proj))
                        depth=caps[idc,7]+radius-np.sqrt(d@d)
                        direction=normal(d)
                    if depth>1e-7:
                        x=project_tip(x+direction*depth,pos,axis,ln,ca,sa)
                        changed=True
                if not changed:break
            before[k]=diff[k]
            diff[k]=x-goal
            P[i]=pos
            # Swing from the animated/rest-drape axis. Keep rotation around
            # the strand continuous in the limit of a small correction.
            start=normal(virtual)
            dest=normal(x-pos)
            w=np.cross(start,dest)
            mat=np.array([[0.,-w[2],w[1]],[w[2],0.,-w[0]],[-w[1],w[0],0.]])
            R[i]=(identity+mat+mat@mat/max(1e-6,1+start@dest))@R[i]
            trace[f,k]=R[anchor].T@(x-P[anchor])+rest[anchor]
            arm[f,k]=root[f].T@(x-goal)
        # Transverse distance constraints between neighboring free ends.
        # Reproject onto fixed-length segments on each pass. The native
        # contact and velocity coupling order is not available to this test.
        for loop in range(3):
            prior_trace=trace[f].copy()
            for pair in links:
                left,right=int(pair[0]),int(pair[1])
                delta=trace[f,right]-trace[f,left]
                span=np.sqrt(delta@delta)
                target=min(pair[3],max(pair[2],span))
                if span>1e-8:
                    adjust=.5*pair[4]*(span-target)/span*delta
                    trace[f,left]+=adjust
                    trace[f,right]-=adjust
            for k in range(count):
                if params[k,17]<0:continue
                parent=int(params[k,17])
                start=trace[f,parent] if parent!=k else R[anchor].T@(P[ids[k]]-P[anchor])+rest[anchor]
                vec=end[k]-rest[ids[k]]
                trace[f,k]=start+normal(trace[f,k]-start)*np.sqrt(vec@vec)
                correction=R[anchor]@(trace[f,k]-prior_trace[k])
                arm[f,k]+=root[f].T@correction
                diff[k]+=correction
                before[k]+=(1-params[k,18])*correction
        if len(skin):
            # Capture skin matrices in the moving torso frame. Reconstruct
            # stitched columns from their final projected endpoints first.
            for k,i in enumerate(ids):
                if params[k,17]<0:continue
                parent=int(params[k,17])
                if parent!=k:P[i]=P[anchor]+R[anchor]@(trace[f,parent]-rest[anchor])
                src=normal(R[i]@(end[k]-rest[i]))
                dst=normal(P[anchor]+R[anchor]@(trace[f,k]-rest[anchor])-P[i])
                w=np.cross(src,dst)
                mat=np.array([[0.,-w[2],w[1]],[w[2],0.,-w[0]],[-w[1],w[0],0.]])
                R[i]=(identity+mat+mat@mat/max(1e-6,1+src@dst))@R[i]
            for i in range(len(rest)):
                delta=R[anchor].T@R[i]
                skin[f,i,:,:3]=delta
                skin[f,i,:,3]=R[anchor].T@(P[i]-P[anchor])+rest[anchor]-delta@rest[i]
    return trace,arm

def sample(profile,mirror,*,skin_frames=False,ticks=None,external=None,include_knots=False,with_veil=True,veil_stats=None):
    nodes=profile['target']
    m=profile['secondaryMotion']
    bind=world(nodes)
    rest=bind[:,:3,3].copy()
    lookup={n['name']:i for i,n in enumerate(nodes)}
    data,capbones=[],[]
    slots={}
    for c in m['colliders']:
        idx=lookup[c['bone']]
        if c['shapeType'] not in (0,1,2,3) or c['insideBounds']:continue
        if idx>=150 and (external is None or not c['bone'].startswith('Lily_Skirt_')):continue
        r=c['radius']
        rot=bind[idx,:3,:3]
        p=rot@c['position']
        axis=rot@Rotation.from_quat(c['rotation']).apply([0,1,0])
        half=max(c['height']*.5-r,0.)
        if c['shapeType']==3:
            segment=rot@c['pointB']-p
            p+=.5*segment
            axis=unit(segment)
            half=length(segment)/2
            r=max(r,c['radiusEnd'])
        slots[c['name']]=len(data)
        data.append([*p,*axis,half,r,c['shapeType']])
        capbones.append(idx)
    rows=[]
    for c in m['chains']:
        key=c['name']
        if key.startswith('Lily_'):
            tag='Rear' if key=='Lily_Hair_478' else key.split('_')[1]
        elif key.startswith(('hair_Bone_Hair031','hair_Bone_Hair041')):
            tag='ReferenceSideHair' if 'Hair031' in key else 'ReferenceRearHair'
        elif key.startswith('hair_Bone_Hair'):tag='ReferenceShortHair'
        elif key.startswith('ribbon_Bone_Piao031') and key.endswith('_free'):tag='ReferenceRibbon'
        elif include_knots and key.startswith('ribbon_Bone_Piao031') and key.endswith('_knot'):tag='ReferenceKnot'
        else:continue
        for j,n in enumerate(c['nodes']):
            idx=lookup[n['bone']]
            vector=bind[idx,:3,:3]@np.array(n['vector'])
            run=c.get('runResponse',{})
            drape=c.get('restDrape',{})
            idle=c.get('idleMotion',{})
            angle=min(n['maxAngle']) if c['limitType'] else 179
            par=[n[k] for k in ['pull','spring','stiffness','gravity','immobile','radiusEnd']]
            par.extend([np.deg2rad(angle),n.get('wind',0),run.get('startSpeed',1.),run.get('fullSpeed',4.),
                        run.get('horizontalFollow',n['immobile']),run.get('spring',n['spring']),
                        c.get('immobileVertical',n['immobile']),drape['weights'][j] if drape else 0.,
                        c.get('windPhase',0)+j*c.get('windNodePhase',0),np.deg2rad(idle.get('swayAmp',[0]*3)[2]),
                        np.pi*2*idle.get('swayHz',[0]*3)[2]])
            cols=[slots[k] for k in c['colliders'] if k in slots]
            rows.append((idx,tag,n['bone'],rest[idx]+vector,par,cols))
    rows.sort()
    ids,tags,names,end,params,cols=zip(*rows)
    cols=np.array([x+[-1]*(max(map(len,cols))+1-len(x)) for x in cols])
    links=[]
    params=np.column_stack((params,-np.ones(len(rows)),np.zeros(len(rows))))
    chainmap={c['name']:c for c in m['chains']}
    for group in m.get('slackLinks',[]):
        columns=[]
        for label in group['chains']:
            ks=[names.index(node['bone']) for node in chainmap[label]['nodes']]
            for j,k in enumerate(ks):
                # A sewn seam may separate two simulation chains without
                # breaking the line of physical joints at the split.
                parent=nodes[ids[k]]['parent']
                params[k,17]=ks[j-1] if j else (ids.index(parent) if parent in ids and
                    tags[ids.index(parent)]==tags[k] else k)
                params[k,18]=group['velBlend']
            columns.append(ks)
        for left,right in zip(columns,columns[1:]):
            for l,r in list(zip(left,right))[group['startNode']:]:
                width=length(end[l]-end[r])
                links.append([l,r,width*group['minRatio'],width*group['maxRatio'],group['strength']])
    if ticks is None:ticks=track(nodes,bind,mirror)
    bake=with_veil and any(c.get('name')=='lily-veil' for c in m.get('cloth',[]))
    skin=np.empty((len(ticks[0]) if skin_frames or bake else 0,len(nodes),3,4))
    if external is None:external=np.empty((0,len(nodes),3,4))
    if len(external) and external.shape!=(len(ticks[0]),len(nodes),3,4):raise ValueError('External skin shape')
    trace,delta=integrate(*ticks,np.array([n['parent']for n in nodes]),rest,np.array(ids),np.array(end),
                         np.array(params,float),cols,np.array(capbones),np.array(data),lookup['Spine2'],np.array(links,float).reshape(-1,5),skin,external)
    if len(skin) and len(external):
        skirt=[i for i,n in enumerate(nodes) if n['name'].startswith('Lily_Skirt_')]
        skin[:,skirt]=external[:,skirt]
    assert np.isfinite(trace).all() and np.isfinite(delta).all()
    data=trace,delta,tags,names,end,skin
    if bake:
        from dress_motion import solve_veil
        data=solve_veil(profile,data,mirror,ticks,veil_stats)
    return data

def evaluate(profile,mirror,*,skin_frames=False,ticks=None,external=None):
    data=sample(profile,mirror,skin_frames=skin_frames,ticks=ticks,external=external)
    return summarize(data,skin_frames=skin_frames)

def summarize(data,*,skin_frames=False):
    trace,delta,tags,names,end,skin=data
    result={}
    for tag in sorted(set(tags)):
        if tag not in ('Fringe','Hair','Braid','Rear','Lace','Sleeve','Train','Veil','Sash') and not tag.startswith('Reference'):continue
        group=delta[:,np.array(tags)==tag,:]
        dist=1000*length(group-group[75:120].mean(0))
        result[tag]={k:round(float(np.percentile(dist[i:j].max(1),95)),3) for k,i,j in
                     [('idle',70,120),('run',150,238),('turn',240,333),('jump',359,431),('recovered',660,720)]}
        result[tag]['idle_range']=round(float(1000*length(np.ptp(group[60:120],axis=0)).max()),3)
    if 'Braid' in tags:
        front=trace[:,[names.index('Lily_Braid_496_%02d'%i) for i in range(2,7)]]
        rear=trace[:,[names.index('Lily_Hair_478_%02d'%i) for i in range(1,7)]]
        result['sides']=dict(front_z_max_mm=float(1000*front[:,:,2].max()),rear_z_min_mm=float(1000*rear[:,:,2].min()),
                             front_cross_frames=int((front[:,:,2].max(1)>=0).sum()),
                             rear_cross_frames=int((rear[:,:,2].min(1)<=0).sum()))
        for kind,start,ncol,nrow in [('Sleeve',547,7,5),('Sleeve',659,7,5),('Lace',870,3,7),('Lace',909,3,7)]:
            grid=np.array([[names.index(f'Lily_{kind}_{start}_{c}_{r:02}') for c in range(ncol)]for r in range(nrow)])
            width=length(np.diff(trace[:,grid],axis=2))
            growth=width-length(np.diff(np.array(end)[grid],axis=1))
            result[kind+str(start)]=dict(width_growth_p99_mm=round(float(np.quantile(growth,.99)*1000),3),
                                         width_growth_max_mm=round(float(growth.max()*1000),3))
    if skin_frames:return result,skin
    return result

if __name__=='__main__':
    from dynamic_build import POSE,DEST
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidate',type=Path,default=DEST/'pose-retarget/Lily-7900.json')
    ap.add_argument('--output',type=Path,default=ROOT/'temp/sequence.json')
    args=ap.parse_args()
    files={'current':args.candidate,'reference':POSE/'Daniya-7840.json','baseline':ROOT/'backups/physics-baseline/Lily-7900.json'}
    report={'method':'Offline, 720 steps each at 60 Hz per direction. Values in mm are p95 of the largest tip displacement relative to animated rest, excluding initial settle.',
            'limits':'Sensitivity only. Approximate angular limits and inertia, static bind radii. Excludes skirt interaction, dynamic colliders, the native solver and pixel/mesh intersection claims.'}
    for k,path in files.items():
        if not path.exists() and k=='baseline':continue
        p=json.loads(read(path))
        report[k]=[evaluate(p,m)for m in [1,-1]]
        print(k,report[k][0])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')

