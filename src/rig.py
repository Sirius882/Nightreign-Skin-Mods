"""Bind Lily 1.05 to the supplied Nightreign rest skeleton, in metres."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation

SCALE = .0926

def smooth(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3.-2.*t)

def fit_segment(p, q, a, b):
    """Map endpoints exactly while preserving the limb's cross section."""
    source, dest = np.subtract(q,p), np.subtract(b,a)
    sl, dl = np.linalg.norm(source), np.linalg.norm(dest)
    if min(sl,dl) < 1e-8:
        raise ValueError("Zero length bind segment")
    source, dest = source/sl, dest/dl
    axis = np.cross(source, dest)
    sine, cosine = np.linalg.norm(axis), source@dest
    if sine > 1e-9:
        mat = Rotation.from_rotvec(axis*np.arctan2(sine,cosine)/sine).as_matrix()
    elif cosine < 0:
        axis = np.cross(source,np.eye(3)[np.argmin(abs(source))])
        mat = Rotation.from_rotvec(unit(axis)*np.pi).as_matrix()
    else:
        mat = np.eye(3)
    mat += (dl/sl - 1)*np.outer(dest,source)
    return mat, a-mat@p

def unit(v):
    return v/np.maximum(1.e-9,np.linalg.norm(v,axis=-1,keepdims=True))

def bind(model, rig):
    bones = model.bones
    src = np.array([b.pos for b in bones],np.float64)*SCALE
    ref = np.array([b["p"] for b in rig])
    x,y,z = (model.pos.astype(np.float64)*SCALE).T
    n = len(x)
    # A zero matrix marks vertices following the shared torso/leg fit. Clothing
    # and hair must undergo this same deformation to stay aligned at seams.
    rot = np.zeros((len(src),3,3))
    offset = np.zeros_like(src)
    targets = {0:2,1:2,2:2,3:2,4:2,5:2,6:2,31:5,32:6,33:7,34:8,35:9}
    # Main limb axes differ even where both models are already in A pose.
    for side in (0,1):
        d = 35*side
        a = 12+side*4
        leg = 27-4*side
        foot = 21+18*side
        targets.update({leg:10+side, leg+1:foot-1,leg+2:foot,leg+3:foot+1})
        for i in range(3):
            targets[106+side*3+i] = 10+side
        upper = fit_segment(src[40+d],src[45+d],ref[a+1],ref[a+2])
        fore = fit_segment(src[45+d],src[50+d],ref[a+2],ref[a+3])
        for j in range(36+d,51+d):
            targets[j] = a if j<40+d else a+1 if j<45+d else a+2 if j<50+d else a+3
            if j >= 40+d:
                rot[j],offset[j] = upper if j<45+d else fore
        # Match each finger base and joint to a named target. Do not collapse the hand.
        digits=[23,24,25,25,15,26,27,34,15,28,29,35,15,30,31,36,15,32,33,37]
        for j,v in enumerate(digits):
            targets[51+d+j] = a+3 if v==15 else v+side*18
        # Estimate one overall scale from wrist to fingertips. The thumb's PMX
        # base is proximal to the wrist, so omit it from palm alignment.
        hand=np.array([50,56,57,58,60,61,62,64,65,66,68,69,70])+d
        desired=ref[[targets[t] for t in hand]]
        left=src[hand]-src[hand[0]]
        right=desired-desired[0]
        r=Rotation.align_vectors(right,left)[0].as_matrix()
        r*=np.sum(right*(left@r.T))/np.sum(left**2)
        t=desired[0]-r@src[hand[0]]
        for j in range(50+d,71+d):
            rot[j],offset[j] = r,t
        # A common correction per digit avoids pulling individual knuckles
        # apart when the target has different phalanx lengths.
        for first in (51,56,60,64,68):
            ids=np.arange(first+d,first+d+3)
            delta=ref[[targets[j] for j in ids]]-src[ids]@r.T-t
            offset[ids]+=.52*delta.mean(axis=0)+.22*delta
            if first==51:
                offset[ids[0]]=t+.22*delta[0]
        for j in range(547+112*side,659+112*side):
            # Loose sleeves must follow the forearm even when they extend beyond the hand.
            targets[j]=a+2
            rot[j],offset[j]=fore
        if side:
            for j in range(117,121):
                targets[j]=a+2
                rot[j],offset[j]=fore

    # Inherit rigid links for ornaments, eyes and strands from their PMX chain.
    def assign(i):
        if i in targets: return
        parent=bones[i].parent
        assert parent>=0
        assign(parent)
        targets[i]=targets[parent]
        rot[i]=rot[parent]
        offset[i]=offset[parent]
    for i in range(len(bones)): assign(i)
    mapping=np.array([targets[i] for i in range(len(bones))])
    b=np.maximum(0,model.bone_ids)
    w=model.weights.astype(np.float64)
    weights=np.zeros((n,56),np.float32)
    np.add.at(weights,(np.arange(n)[:,None],mapping[b]),w)
    def amount(lo,hi):
        return (w*((b>=lo)&(b<=hi))).sum(1)
    def distribute(mask,links):
        weights[mask] = 0
        for link,strength in links.items():
            weights[mask,link]=np.broadcast_to(strength,n)[mask]

    # A height-dependent fit keeps the soles flat, both knees on their pivots
    # and the upper head rigid. PMX's lower-body pivot is at the waist, so use
    # the midpoint of the two thighs as the source pelvis instead.
    body=np.stack((x,y,z),axis=1)
    anchors=src[[29,28,27,31,33,40,34,35]]
    target=ref[[21,20,10,5,7,13,8,9]]
    heights=np.r_[0.,anchors[:,1]]
    heights[-1]=min(heights[-1],1.531)  # extend the neck below the chin
    delta=np.r_[0.,target[:,1]-anchors[:,1]]
    body[:,1]+=np.interp(y,heights,delta)
    # Preserve the relative depth of the chest, neck and veil. The standard
    # rig places its spine inside the back instead of the centre of the torso.
    body[:,2]+=np.interp(y,anchors[[0,1,2,5,7],1],
                         (target-anchors)[[0,1,2,5,7],2])
    sign=np.sign(x)
    hips=np.interp(y,anchors[:3,1],(target-anchors)[:3,0])
    body[:,0]+=sign*hips*smooth(abs(x)/src[27,0])*(1-smooth((y-src[27,1])/.25))
    # Extend the clavicles towards the new shoulders, fading to zero at the
    # neck. Keep the hair, floral ornaments and braids at their original width.
    torso=[]
    for i in (11,15,16,17):
        material=model.materials[i]
        torso.append(model.tri[material.start:material.start+material.count])
    torso=np.unique(np.concatenate(torso))
    shoulders=smooth((abs(x)-.035)/.11)*smooth((y-1.235)/.13)
    shoulders*=1-smooth((y-1.465)/.07)
    body[torso,0]+=(ref[13,0]-src[40,0])*sign[torso]*shoulders[torso]

    # Blend transforms using the authored PMX skin weights. Rigid accessories
    # tied to the arm use the same segment fit as their parent.
    limb=np.any(rot!=0,axis=(1,2))
    share=np.sum(w*limb[b],axis=1)
    pos=body
    norm=model.norm.astype(np.float64)
    use=share>0
    linear=np.einsum("ni,nijk->njk",w[use],rot[b[use]])
    trans=np.einsum("ni,nij->nj",w[use],offset[b[use]])
    rest=model.pos[use].astype(np.float64)*SCALE
    pos[use]=np.einsum("nij,nj->ni",linear,rest)+trans+(1-share[use,None])*body[use]
    linear+=(1-share[use,None,None])*np.eye(3)
    norm[use]=np.linalg.solve(linear.transpose(0,2,1),norm[use,:,None])[:,:,0]
    norm=unit(norm)

    # Weight wrist decorations and the cuffs to the forearm, not the fingers.
    for side in (0,1):
        a=13+side*4
        sleeve=amount(547+112*side,658+112*side)>.01
        bend=smooth((np.abs(x)*.8+(1.432-y)*.6-.25)/.16)
        # Fit the fabric continuously through the elbow, even for the vertices
        # which PMX originally attached to independent sleeve physics chains.
        d=side*35
        sleeve_ids=np.flatnonzero(sleeve)
        coords=model.pos[sleeve_ids]*SCALE
        upper=coords@rot[d+40].T+offset[d+40]
        fore=coords@rot[d+45].T+offset[d+45]
        pos[sleeve_ids]=upper+(fore-upper)*bend[sleeve_ids,None]
        distribute(sleeve, {a:1-bend,a+1:bend})
        fix=(amount(106+3*side,108+3*side))
        weights[:,10+side]-=fix*.35
        weights[:,2]+=fix*.35
    # Soft support at the waist. Blend the skirt across the centre line.
    skirt=amount(121,386)>.005
    l=smooth(.5+x/.20)
    waist=smooth((y-1.00)/.22)
    stride=smooth((1.055-y)/.285)*(.77-.50*smooth((z-.01)/.23))
    distribute(skirt,{2:(1-stride)*(1-waist),5:waist,10:stride*(1-waist)*l,11:stride*(1-waist)*(1-l)})
    # Hair tips and veil follow the upper body as the head turns.
    strands=(amount(458,505)+amount(771,947)>.001)
    for idx in (10,18,21,23):
        mat=model.materials[idx]
        strands[model.tri[mat.start:mat.start+mat.count].ravel()]=True
    head=smooth((y-1.255)/.325)
    neck=(1-head)*smooth((y-1.255)/.185)*.65
    distribute(strands,{9:head,8:neck,7:1-head-neck})
    center=(amount(962,963)>.5)
    distribute(center,{14:1.})
    if not np.allclose(weights.sum(1),1,atol=.0001) or weights.min() < -0.0001:
        raise ValueError("invalid bones")
    return pos,norm,weights

def quantize(w):
    # Four 8-bit weights per vertex. Largest remainder keeps their sum exactly 255.
    idx=np.argpartition(-w,3,axis=1)[:,:4]
    w=np.take_along_axis(w,idx,1).clip(0,1)
    order=np.argsort(-w,axis=1)
    idx=np.take_along_axis(idx,order,1)
    w=np.take_along_axis(w,order,1)
    raw=w/w.sum(1,keepdims=True)*255.
    small=np.floor(raw).astype(np.int32)
    order=np.argsort(small-raw,axis=1)
    extra=255-small.sum(1)
    for i in range(4):
        small[np.arange(len(w)),order[:,i]]+=(extra>i)
    idx[small==0]=0
    assert (small.sum(1)==255).all()
    return idx.astype('u1'),small.astype('u1')

def tangent_space(pos,norm,uv,tri):
    p=pos[tri]
    u=uv[tri]
    a,b=p[:,1]-p[:,0],p[:,2]-p[:,0]
    x,y=u[:,1]-u[:,0],u[:,2]-u[:,0]
    det=x[:,0]*y[:,1]-x[:,1]*y[:,0]
    sign=np.sign(det)[:,None]
    tu=(a*y[:,1:]-b*x[:,1:])*sign
    tv=(b*x[:,:1]-a*y[:,:1])*sign
    s=np.zeros_like(pos)
    t=np.zeros_like(pos)
    for i in range(3):
        np.add.at(s,tri[:,i],tu)
        np.add.at(t,tri[:,i],tv)
    s-=norm*(norm*s).sum(1,keepdims=True)
    weak=np.linalg.norm(s,axis=1)<1e-8
    s[weak]=np.cross(norm[weak],np.eye(3)[np.argmin(abs(norm[weak]),axis=1)])
    s=unit(s)
    # Nightreign reconstructs the other axis from the sign on the packed tangent.
    return np.c_[s,np.where((np.cross(norm,s)*t).sum(1)>0,1.,-1.)]

# One atlas per exported material. The numbers are PMX material indices.
GROUPS=[
    ('bd','Bangs',[21]),('bd','Hair',[23]),('bd','Face',[4,5,6,7,8,9]),
    ('bd','Up',[17,18,19,20]),('bd','Braid',[10]),('bd','Eye',[0,1,3]),
    ('hd','Cloth',[11,12,13,14]),('hd','Veil',[29]),
    ('lg','Down',[15]),('am','Gold',[25]),('am','Liquid',[26,27]),('am','Star',[16])
]

def prepare(model,folder,ref):
    if len(model.bones)!=964 or len(model.materials)!=34: raise ValueError('Expected Lily 1.05')
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    rig=json.loads((Path(ref)/"base.json").read_text('utf-8'))
    p,n,w=bind(model,rig)
    print("Bind", p.min(0).round(4),p.max(0).round(4))
    manifest=[]
    for part,name,materials in GROUPS:
        mats=[model.materials[i] for i in materials]
        f=np.concatenate([model.tri[a.start:a.start+a.count] for a in mats])
        if materials[0] in (16,29):
            from cutout import cutout
            ids,bary,f=cutout(model.uv,f,mats[0].texture)
            def resample(data):
                return np.einsum('ijk,ij->ik',data[ids],bary)
            pos,norm,uv,weight=resample(p),unit(resample(n)),resample(model.uv),resample(w)
        else:
            ids,inv=np.unique(f.ravel(),return_inverse=True)
            f=inv.reshape(-1,3)
            pos,norm,uv,weight=p[ids],n[ids],model.uv[ids],w[ids]
        tangents=tangent_space(pos,norm,uv,f)
        inds,weights=quantize(weight)
        assert len(pos)<65535 and len(f)>0 and f.min()>=0 and f.max()<len(pos)
        data=np.c_[pos,norm,uv,tangents].astype('<f4')
        assert np.isfinite(data).all()
        with (folder/(name+'.mesh')).open('wb') as file:
            np.array([len(pos),len(f)],'<i4').tofile(file)
            data.tofile(file)
            inds.tofile(file)
            weights.tofile(file)
            f.astype('<i4').tofile(file)
        midx=sum(s['Part']==part for s in manifest)
        manifest.append(dict(Part=part,Atlas=name,Material=midx,Vertices=len(pos),Faces=len(f)))
        print(part,name,len(pos),len(f),len(np.unique(inds)))
    (folder/'mesh.json').write_text(json.dumps(manifest,indent=2))
    return manifest


