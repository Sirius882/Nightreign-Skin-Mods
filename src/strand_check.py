"""Measure actual weighted braid surfaces against the moving torso.

Use after decoding FLVERs from the same four-piece build. This projects each
braid vertex exactly against triangles along the front/back axis of Spine2.
A negative clearance is a silhouette overlap risk. This is a conservative
surface test, not a signed distance field or a native game collision log.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from motion_suite import evaluate, ROOT, read
from numba import njit

def extract(profile, decoded):
    names=[n['name'] for n in profile['target']]
    layers=[]
    braids={}
    for part in ('bd','lg','hd'):
        file=decoded/(part+'_m_5050.npz')
        if not file.exists():file=decoded/(part+'_m_'+profile['name'].split('-')[-1]+'.npz')
        order=json.loads(read(file.with_suffix('.order.json')))
        if order not in profile['partBoneOrders']:raise ValueError('Bone order mismatch '+part)
        with np.load(file) as m:
            p=m['pos'].astype(float)
            ids=np.array([names.index(n) for n in order])[m['bones']]
            weights=m['weights'].astype(float)/255.
            tri,mat=m['tri'],m['mat']
        if not np.allclose(weights.sum(1),1.):raise ValueError('Invalid vertex weights')
        dominant=ids[np.arange(len(ids)),np.argmax(weights,axis=1)]
        if part=='bd':
            actual=np.unique(tri[np.isin(mat,['Lily_Hair_D','Lily_Braid_D'])])
            for side,prefix in [('front','Lily_Braid_496_'),('rear','Lily_Hair_478_')]:
                levels=np.array([int(n.split('_')[-1]) if n.startswith(prefix) else -1 for n in names])
                # Exclude crown and over-shoulder transition. Report the
                # transition separately from the freely hanging strand.
                level=levels[dominant[actual]]
                selected=actual[level>=1]
                braids[side]=(p[selected],ids[selected],weights[selected],level[level>=1])
        if part=='lg':continue
        keep=[n in ('Spine','Spine1','Spine2','Pelvis','Neck','L_Clavicle','R_Clavicle') for n in names]
        mats=('Lily_Up_D','Lily_Down_D') if part=='bd' else ('Lily_Cloth_D',)
        for group in mats:
            torso=tri[(mat==group)&np.array(keep)[dominant[tri]].all(axis=1)]
            used,local=np.unique(torso.ravel(),return_inverse=True)
            layers.append((p[used],ids[used],weights[used],local.reshape(-1,3)))
    return braids,layers

@njit(cache=True)
def deform(p,ids,weights,pose):
    out=np.zeros_like(p)
    for i in range(len(p)):
        for j in range(4):
            if not weights[i,j]:continue
            m=pose[ids[i,j]]
            for d in range(3):
                out[i,d]+=weights[i,j]*(m[d,0]*p[i,0]+m[d,1]*p[i,1]+m[d,2]*p[i,2]+m[d,3])
    return out

@njit(cache=True)
def project(xyz,tri,points,side):
    # Bucket probe vertices in x-y; no raster quantization of z or barycentrics.
    start=np.full((160,170),-1)
    after=np.full(len(points),-1)
    for i,(x,y,z) in enumerate(points):
        ix,iy=int((x+.40)*200),int((y-.8)*200)
        if 0<=ix<160 and 0<=iy<170:
            after[i]=start[ix,iy]
            start[ix,iy]=i
    gap=np.full(len(points),np.inf)
    for a,b,c in tri:
        x,y,z=xyz[a]
        u,v,w=xyz[b]
        s,t,r=xyz[c]
        bx,by=u-x,v-y
        cx,cy=s-x,t-y
        area=bx*cy-by*cx
        if abs(area)<1.e-12:continue
        for ix in range(max(0,int((min(x,u,s)+.40)*200)),min(160,int((max(x,u,s)+.40)*200)+1)):
            for iy in range(max(0,int((min(y,v,t)-.8)*200)),min(170,int((max(y,v,t)-.8)*200)+1)):
                i=start[ix,iy]
                while i>=0:
                    dx,dy=points[i,0]-x,points[i,1]-y
                    l=(dx*cy-dy*cx)/area
                    m=(dy*bx-dx*by)/area
                    if l>=0. and m>=0. and l+m<=1.:
                        depth=z+l*(w-z)+m*(r-z)
                        gap[i]=min(gap[i],(points[i,2]-depth)*side)
                    i=after[i]
    return gap

def measurements(braids,layers,poses,indices):
    # layer order is skin, tunic and dress, all without outlines.
    out={}
    for label,(v,ids,w,level) in braids.items():
        sign=-1 if label=='front' else 1
        zones={'collar':level==1,'upper':(level>=2)&(level<=3),'lower':level>=4}
        rows={key:[] for key in zones}
        for frame in indices:
            pose=poses[frame]
            points=deform(v,ids,w,pose)
            cloth,skin,dress=[project(deform(p,k,a,pose),tri,points,sign) for p,k,a,tri in layers]
            over=np.minimum(cloth,dress)
            for key,mask in zones.items():
                b=skin[mask]
                c=over[mask]
                idx=np.argmin(np.where(mask,skin,np.inf))
                rows[key].append([frame,b.min(),c.min(),(b<-.001).sum(),(c<-.001).sum(),
                                  (points[mask,2]*sign).min(),*points[idx]])
        for key,mask in zones.items():
            r=np.array(rows[key])
            i=int(r[:,1].argmin())
            def mm(x):
                return round(float(x*1000),3) if np.isfinite(x) else None
            out[label+'_'+key]=dict(vertices=int(mask.sum()),min_skin_gap_mm=mm(r[i,1]),
                min_outfit_gap_mm=mm(r[:,2].min()),worst_skin_frame=int(r[i,0]),worst_skin_xyz_mm=list(map(mm,r[i,6:])),
                skin_overlap_frames=int((r[:,3]>0).sum()),outfit_overlap_frames=int((r[:,4]>0).sum()),
                peak_skin_vertices=int(r[:,3].max()),peak_outfit_vertices=int(r[:,4].max()),
                min_side_mm=mm(r[:,5].min()),crossing_frames=int((r[:,5]<=0).sum()))
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--decoded',type=Path,default=ROOT/'temp/dynamic/check5050')
    ap.add_argument('--candidate',type=Path,default=ROOT/'dist/dynamic/pose-retarget/Lily-7900.json')
    ap.add_argument('--output',type=Path,default=ROOT/'temp/strand.json')
    ap.add_argument('--stride',type=int,default=1)
    args=ap.parse_args()
    profile=json.loads(read(args.candidate))
    braids,layers=extract(profile,args.decoded)
    report={'sha256':hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
            'method':'Offline 60 Hz, actual FLVER weights and projected triangle surfaces. Overlap threshold 1 mm. Excludes crown and arms. Collar joint crosses over the shoulder by design. Torso local Z=0 is only a side sentinel.',
            'limits':'Ignores arm and skirt layers and secondary-to-secondary collision. An overlap can be occlusion and need not be penetration.',
            'stride':args.stride,'directions':[]}
    for mirror in (1,-1):
        metrics,skin=evaluate(profile,mirror,skin_frames=True)
        data=measurements(braids,layers,skin,range(0,len(skin),args.stride))
        report['directions'].append(data)
        print(mirror,data)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
