"""Intersect the actual braid triangles with skin, bodice and driven skirt.

Used after a projection warning. Only count non-coplanar triangle crossings.
No attempt to infer the inside of an open mesh. All geometry is from the
installed rig. Supplied poses are offline approximations, without overCloth.
"""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
from motion_suite import ROOT, read, world, track, sample
from motion_stress import fast_track
from dress_motion import coupled
from strand_check import deform
from numba import njit

REGIONS=['front_collar','front_upper','front_lower','rear_collar','rear_upper','rear_lower']
SURFACES=['torso','bodice','skirt','arms']

def geometry(profile,decoded,*,separate_sleeves=False):
    names=[b['name'] for b in profile['target']]
    groups={'strands':[],'surfaces':[]}
    torso={'Spine','Spine1','Spine2','Pelvis','Neck','L_Clavicle','R_Clavicle'}
    arms={s+'_'+b for s in ['L','R'] for b in ['UpperArm','Forearm','Hand','UpArmTwist','UpArmTwist1','ForeArmTwist','ForeArmTwist1']}
    for part in ('lg','hd','bd'):
        file=decoded/(part+'_m_5050.npz')
        if not file.exists():file=decoded/(part+'_m_'+profile['name'].split('-')[-1]+'.npz')
        order=json.loads(read(file.with_suffix('.order.json')))
        if order not in profile['partBoneOrders']:raise ValueError('Unknown bone order')
        with np.load(file) as m:
            p=m['pos'].astype(float)
            ids=np.array([names.index(n) for n in order])[m['bones']]
            w=m['weights'].astype(float)/255.
            tri,mat=m['tri'],m['mat']
        if not np.allclose(w.sum(1),1.):raise ValueError('Non-unit weight')
        dominant=ids[np.arange(len(ids)),w.argmax(1)]
        def add(key,faces,labels):
            sub,idx=np.unique(faces,return_inverse=True)
            groups[key].append((p[sub],ids[sub],w[sub],idx.reshape(-1,3),labels))
        if part=='bd':
            hair=tri[np.isin(mat,['Lily_Hair_D','Lily_Braid_D'])]
            for j,prefix in enumerate(['Lily_Braid_496_','Lily_Hair_478_']):
                level=np.array([int(n.split('_')[-1]) if n.startswith(prefix) else -1 for n in names])
                rank=np.sort(level[dominant[hair]],axis=1)[:,1]
                mask=rank>=1
                add('strands',hair[mask],3*j+np.searchsorted([1,3],rank[mask]))
        if part=='lg':continue
        if part=='bd':
            for atlas_name,is_torso in (('Lily_Up_D',1),('Lily_Down_D',0)):
                faces=tri[mat==atlas_name]
                surface=np.array([is_torso if k in torso else 2 if k.startswith('Lily_Skirt_') else
                                  3 if k in arms else 3+int(separate_sleeves) if k.startswith('Lily_Sleeve_')
                                  else -1 for k in names])
                face_labels=surface[dominant[faces]]
                labels=np.sort(face_labels,axis=1)[:,1]
                add('surfaces',faces[labels>=0],labels[labels>=0])
        else:
            faces=tri[mat=='Lily_Cloth_D']
            surface=np.array([1 if k in torso else 2 if k.startswith('Lily_Skirt_') else
                              3 if k in arms else 3+int(separate_sleeves) if k.startswith('Lily_Sleeve_')
                              else -1 for k in names])
            face_labels=surface[dominant[faces]]
            # Classify the adjoining triangles too, so both sides of a boundary
            # between a fixed garment and a cloth-driven hem remain in the test.
            labels=np.sort(face_labels,axis=1)[:,1]
            add('surfaces',faces[labels>=0],labels[labels>=0])
    def combine(items):
        sizes=[0]+[len(item[0]) for item in items]
        triangles=np.vstack([q[3]+i for i,q in zip(np.cumsum(sizes),items)])
        return (*(np.vstack([item[i] for item in items]) for i in range(3)),
                triangles,np.concatenate([q[4]for q in items]))
    return tuple(combine(groups[k]) for k in ['strands','surfaces'])

@njit(cache=True,inline='always')
def crosses(p,q,a,b,c):
    # Segment against the interior of a triangle in 3D.
    ux,uy,uz=b[0]-a[0],b[1]-a[1],b[2]-a[2]
    vx,vy,vz=c[0]-a[0],c[1]-a[1],c[2]-a[2]
    dx,dy,dz=q[0]-p[0],q[1]-p[1],q[2]-p[2]
    hx,hy,hz=dy*vz-dz*vy,dz*vx-dx*vz,dx*vy-dy*vx
    det=ux*hx+uy*hy+uz*hz
    if abs(det)<1e-15:return False
    sx,sy,sz=p[0]-a[0],p[1]-a[1],p[2]-a[2]
    u=(sx*hx+sy*hy+sz*hz)/det
    if not 0.<u<1.:return False
    rx,ry,rz=sy*uz-sz*uy,sz*ux-sx*uz,sx*uy-sy*ux
    v=(dx*rx+dy*ry+dz*rz)/det
    if v<=0. or u+v>=1.:return False
    t=(vx*rx+vy*ry+vz*rz)/det
    return 0.<t<1.

@njit(cache=True)
def transverse(a,b,c,i,j,k):
    return (crosses(a,b,i,j,k) or crosses(b,c,i,j,k) or crosses(c,a,i,j,k)
            or crosses(i,j,a,b,c) or crosses(j,k,a,b,c) or crosses(k,i,a,b,c))

@njit(cache=True)
def boxes(coords,faces):
    out=np.empty((len(faces),6))
    for n,(i,j,k) in enumerate(faces):
        for a in range(3):
            out[n,a]=min(coords[i,a],coords[j,a],coords[k,a])
            out[n,a+3]=max(coords[i,a],coords[j,a],coords[k,a])
    return out

@njit(cache=True)
def classify(p,hair,part,q,body,group,region_count=6,surface_count=4):
    # Bucket the body in X/Y. Use unrounded 3D boxes before the exact test.
    l=boxes(p,hair)
    r=boxes(q,body)
    origin=np.array([l[:,0].min(),l[:,1].min()])
    nx=1+int((l[:,3].max()-origin[0])*60)
    ny=1+int((l[:,4].max()-origin[1])*60)
    first=np.zeros(nx*ny+1,np.int64)
    limits=np.empty((len(body),4),np.int64)
    for i in range(len(body)):
        x0=max(0,int((r[i,0]-origin[0])*60))
        y0=max(0,int((r[i,1]-origin[1])*60))
        x1=min(nx-1,int((r[i,3]-origin[0])*60))
        y1=min(ny-1,int((r[i,4]-origin[1])*60))
        limits[i,:]=x0,y0,x1,y1
        for x in range(x0,x1+1):
            for y in range(y0,y1+1):
                first[x*ny+y+1]+=1
    first=np.cumsum(first)
    cursor=first.copy()
    lookup=np.empty(first[-1],np.int64)
    for i in range(len(body)):
        x0,y0,x1,y1=limits[i]
        for x in range(x0,x1+1):
            for y in range(y0,y1+1):
                k=x*ny+y
                lookup[cursor[k]]=i
                cursor[k]+=1
    seen=np.full(len(body),-1)
    hit=np.zeros((region_count,surface_count),np.int64)
    for h,(a,b,c) in enumerate(hair):
        for x in range(int((l[h,0]-origin[0])*60),1+int((l[h,3]-origin[0])*60)):
            for y in range(int((l[h,1]-origin[1])*60),1+int((l[h,4]-origin[1])*60)):
                cell=x*ny+y
                for pos in range(first[cell],first[cell+1]):
                    j=lookup[pos]
                    if seen[j]==h:continue
                    seen[j]=h
                    if (l[h,2]>r[j,5] or l[h,5]<r[j,2] or l[h,0]>r[j,3]
                            or l[h,3]<r[j,0] or l[h,1]>r[j,4] or l[h,4]<r[j,1]):continue
                    i,k,m=body[j]
                    if transverse(p[a],p[b],p[c],q[i],q[k],q[m]):
                        hit[part[h],group[j]]+=1
    return hit

def check(data,poses,indices,*,regions=REGIONS,surfaces=SURFACES):
    left,right=data
    for mesh,n in [(left,len(regions)),(right,len(surfaces))]:
        if not len(mesh[4]) or mesh[4].min()<0 or mesh[4].max()>=n:
            raise ValueError('Unexpected contact region')
    rows=[]
    for frame in indices:
        a,b=(deform(p,ids,w,poses[frame])for p,ids,w,*_ in data)
        rows.append(classify(a,*left[3:],b,*right[3:],len(regions),len(surfaces)))
    rows=np.array(rows)
    out={}
    for j,s in enumerate(surfaces):
        out[s]={}
        for i,region in enumerate(regions):
            pairs=rows[:,i,j]
            if not pairs.any():continue
            out[s][region]=dict(crossing_frames=int((pairs>0).sum()),peak_pairs=int(pairs.max()),
                worst_frame=int(indices[pairs.argmax()]),spans=spans(np.asarray(indices)[pairs>0],indices))
    return out

def spans(ids,indices):
    step=indices[1]-indices[0] if len(indices)>1 else 1
    return [[int(g[0]),int(g[-1])] for g in np.split(ids,np.flatnonzero(np.diff(ids)>step)+1)]

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidate',type=Path,default=ROOT/'dist/dynamic/pose-retarget/Lily-7900.json')
    ap.add_argument('--decoded',type=Path,default=ROOT/'temp/dynamic/check5050')
    ap.add_argument('--output',type=Path,default=ROOT/'temp/contacts.json')
    ap.add_argument('--stride',type=int,default=1)
    ap.add_argument('--only',choices=['standard','fast'])
    args=ap.parse_args()
    if args.stride<1:ap.error('stride must be positive')
    p=json.loads(read(args.candidate))
    bind=world(p['target'])
    data=geometry(p,args.decoded)
    out=dict(sha256=hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
        method='Transverse triangle crossings on FLVER-weighted braids and animated torso, garment, arms (including sleeves) and driven NROC skirt. 720 frames per direction, 60 Hz.',
        limits='Offline proxy only. Excludes coplanar/tangential touches, crown, hands beyond wrist bones, outlines, native overCloth and native solver. Moving skirt guards are included.',
        stride=args.stride,sequences=[])
    for name,path in [('standard',track),('fast',fast_track)]:
        if args.only and args.only!=name:continue
        for m in (1,-1):
            ticks=path(p['target'],bind,m)
            _,sampled=coupled(p,m,ticks=ticks)
            skin=sampled[-1]
            hits=check(data,skin,range(0,len(skin),args.stride))
            print(name,m,hits,flush=True)
            out['sequences'].append(dict(test=name,direction=m,hits=hits))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')

