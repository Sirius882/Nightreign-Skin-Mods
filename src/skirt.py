"""A local NROC v2 cloth for the Lily 1.05 dress. All distances in metres."""
import base64
import struct
from io import BytesIO
import numpy as np
from scipy.spatial.transform import Rotation
from secondary import world_matrices

ROWS=(1,4,7,10,11)
COLS=40

def surface(world):
    rings=np.array([[world[f'Lily_Skirt_121_{c}_{r:02}'][:3,3] for c in range(20)] for r in range(5)])
    sections=np.empty((12,20,3))
    sections[0]=rings[0]+.42*(rings[0]-rings[1])
    for a,b,u,v in zip(ROWS,ROWS[1:],rings,rings[1:]):
        sections[a:b+1]=np.linspace(u,v,b-a+1)
    points=np.empty((12,COLS,3))
    points[:,::2]=sections
    points[:,1::2]=(sections+np.roll(sections,-1,axis=1))*.5
    # Alternating diagonals keep the front and back equally flexible.
    tris=[]
    for r in range(11):
        for c in range(COLS):
            a=r*COLS+c
            b=r*COLS+(c+1)%COLS
            d,e=a+COLS,b+COLS
            tris.extend([(a,b,d),(d,b,e)] if (r+c)%2 else [(a,b,e),(a,e,d)])
    pos=points.reshape(-1,3).astype('<f4')
    faces=np.array(tris,'<u2')
    tri=pos[faces].astype(float)
    centers=tri.mean(axis=1)
    x,y,_=(tri-centers[:,None,:]).transpose(1,0,2)
    normal=np.cross(x,y)
    assert (np.sum(normal[:,[0,2]]*centers[:,[0,2]],axis=1)>0).all()
    frames=np.stack([x,y,normal],axis=1)
    return pos,faces,centers,frames

def attach(profile):
    phy=profile['secondaryMotion']
    target=profile['target']
    world=world_matrices(target)
    ids={b['name']:i for i,b in enumerate(target)}
    pos,tri,centers,basis=surface(world)
    # One solver per bone. The cloth replaces the independent skirt chains.
    phy['chains']=[c for c in phy['chains'] if not c['name'].startswith('Lily_Skirt_')]
    skirt=[(f'Lily_Skirt_121_{c}_{i:02}',COLS*r+2*c) for c in range(20) for i,r in enumerate(ROWS)]
    cols={c['name']:c for c in phy['colliders']}
    # Dedicated dressed arm and hand volumes so the skirt clears hands, wrists,
    # fingers, and flared sleeves across narrow-stance heroes like Duchess
    # (the outer hd skirt flares ~7-9 cm outside the proxy bone ring).
    arm_names=[]
    for side in ('L','R'):
        for part,extra in (('UpperArm',.016),('Forearm',.023),('Palm',.032)):
            src_name=side+part
            dst_name=src_name+'Skirt'
            base=cols[src_name]
            padded=dict(base,name=dst_name,radius=base['radius']+extra,height=base['height']+2*extra)
            phy['colliders'].append(padded)
            cols[dst_name]=padded
            arm_names.append(dst_name)
        hand_name=side+'_Hand'
        a=world[hand_name]
        p1=world[side+'_Finger02'][:3,3]
        p2=world[side+'_Finger22'][:3,3]
        v=a[:3,:3].T@(p2-p1)
        seg=float(np.linalg.norm(v))
        rf=.038
        f_name=side+'FingersSkirt'
        f_col=dict(name=f_name,bone=hand_name,shapeType=1,
                   position=(a[:3,:3].T@((p1+p2)*.5-a[:3,3])).tolist(),
                   rotation=Rotation.align_vectors(v/seg,[0,1,0])[0].as_quat().tolist(),
                   radius=rf,height=seg+2*rf,insideBounds=False,bonesAsSpheres=False)
        phy['colliders'].append(f_col)
        cols[f_name]=f_col
        arm_names.append(f_name)
    names=[*arm_names,
           *['Section'+str(i) for i in range(8)],
           *[side+key for side in ('L','R') for key in ('Leg0','Leg1','Leg2','Leg3','Calf')]]
    colliders=[cols[k] for k in names]
    rest=sorted({c['bone'] for c in colliders},key=ids.get)
    out=BytesIO()
    def record(fmt,*args):
        out.write(struct.pack('<'+fmt,*args))
    record('4s8I',b'NROC',2,len(target),ids['Pelvis'],len(pos),len(tri),COLS,len(skirt),len(rest))
    out.write(pos.tobytes())
    t=np.repeat(np.linspace(0,1,12),COLS)
    radius=.012
    out.write((.004+.005*t).astype('<f4').tobytes())
    mask=np.full(len(pos),(1<<len(names))-1,dtype='<u4')
    for k,key in enumerate(names):
        if key[1:].startswith(('Leg','Calf')):
            mask[(1 if key[0]=='L' else -1)*pos[:,0]<-.041]&=np.uint32(0xffffffff^(1<<k))
    mask[:COLS]=0
    out.write(mask.tobytes())
    out.write(tri.tobytes())
    out.write(np.arange(COLS,dtype='<u2').tobytes())
    # All display bones share the first skin's single parent.
    assert all(target[ids[name]]['parent']==ids['Spine'] for name,_ in skirt)
    for walking in (False,True):
        influence=[]
        for point,height in zip(pos,t):
            weight=.38*height**1.35 if walking else 0.
            side=float(np.clip(.5+point[0]/.16,0,1))
            influence.append([(bone,w) for bone,w in [('Spine',1-weight),('L_Thigh',weight*side),
                  ('R_Thigh',weight*(1-side))] if w>1e-8])
        out.write(bytes(map(len,influence)))
        for point,links in zip(pos,influence):
            for bone,w in links:
                b=world[bone]
                local=(point-b[:3,3])@b[:3,:3]
                record('H4f',ids[bone],w,*local)
    for bone,vert in skirt:
        incident=np.flatnonzero((tri==vert).any(axis=1))
        assert 1<=len(incident)<=8 and np.allclose(world[bone][:3,:3],np.eye(3))
        record('HH',ids[bone],len(incident))
        areas=np.linalg.norm(basis[incident,2],axis=1)
        for index,weight in zip(incident,areas/areas.sum()):
            inv=np.linalg.inv(basis[index])
            loc=(world[bone][:3,3]-centers[index])@inv
            assert np.linalg.norm(loc@basis[index]+centers[index]-pos[vert])<1e-6
            record('H13f',index,weight,*inv.flatten(),*loc)
    for bone in rest:
        record('H16f',ids[bone],*world[bone].T.flatten())
    # Do not force the waist away from the bind pose on the first step.
    limits=[]
    for k,c in enumerate(colliders):
        b=world[c['bone']]
        delta=pos-b[:3,3]-b[:3,:3]@c['position']
        axis=b[:3,:3]@Rotation.from_quat(c['rotation']).apply([0,1,0])
        height=max(0.,.5*c['height']-c['radius'])
        dist=np.linalg.norm(delta-np.clip(delta@axis,-height,height)[:,None]*axis,axis=1)
        for i in np.flatnonzero((mask&(1<<k)!=0)&(dist<c['radius']+radius)):
            limits.append((i,k,float(dist[i])))
    record('I',len(limits))
    for row in limits:record('HHf',*row)
    settings=dict(allGroups=3,bendCompliance=.0035,compressCompliance=.00022,damping=.205,
        followDamping=.155,friction=.19,gravity=8.6,groupMargin=[0.]*5,groupMask=31,
        inertiaCarry=.32,keepSide=True,legFollow=.74,maxDt=.05,radius=radius,
        rangeRoot=.036,rangeTip=.58,restSide=10,shapeRoot=.955,shapeTip=.046,shell=1.,
        shellMargin=.009,stretchCompliance=.00000014,substeps=3,teleport=1.5,tetherSlack=.048,
        torsoAll=True,torsoDepth=.32,torsoSpine=False,edgeCollision=True,shapePower=4.35,
        carryRelative=True,inwardRoot=.012,inwardTip=.058,inwardFacing=.3,followVertical=.44,
        airDrag=2.55,relSpeedMax=6.0,jumpRelSpeedMax=3.8,ambientWind=0.0,windFlutter=0.0)
    phy['cloth']=[dict(name='lily-skirt',colliders=names,
              asset=base64.b64encode(out.getvalue()).decode('ascii'),params=settings)]
    from drape import weave
    weave(phy)
    result=dict(name='lily-skirt',vertices=len(pos),triangles=len(tri),pinned=COLS,bones=len(skirt),
                colliders=names,restLimits=len(limits))
    import veil_cloth
    if veil_cloth.active(profile):
        result['veil']=veil_cloth.attach(profile)
        import hair_response, fabric_response
        hair_response.apply(profile)
        fabric_response.apply(profile)
    return result
