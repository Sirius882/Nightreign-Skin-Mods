"""A forked, continuous NROC v2 surface for Lily's original veil.

The proxy is hidden. Drive the existing 42 shoulder and 42 panel joints
with area-weighted triangle frames. Their bind matrices are unchanged.
All dimensions are in metres in the target skeleton's bind space.
"""
import base64
import struct
from io import BytesIO
import numpy as np
from scipy.spatial.transform import Rotation
from secondary import world_matrices,quat

PREFIX=('Lily_Veil_771_','Lily_Lace_870_','Lily_Lace_909_')
NAME='lily-veil'
PARENT='Spine2'
TURN_SPAN=.302
COLS=13
FORK=8
TAIL=18

def active(profile):
    nodes=profile['target']
    return all(nodes[n['parent']]['name']==PARENT for n in nodes if n['name'].startswith(PREFIX))

def flatten(rig):
    # A serial chain would accumulate the rotation of every mapped triangle.
    # All display transforms are absolute relative to the same upper spine.
    for n in rig.N:
        if n['name'].startswith(PREFIX):parent=PARENT
        elif n['name'].startswith('Lily_Flowers_') and n['name'].endswith('_00'):parent='Head'
        else:continue
        inv=rig.world[parent][:3,:3].T
        loc=inv@(rig.world[n['name']][:3,3]-rig.world[parent][:3,3])
        n.update(parent=rig.index[parent],translation=loc.tolist(),rotation=quat(inv))
    rig.chains[:]=[c for c in rig.chains if not c['name'].startswith(PREFIX)]
    # Dedicated rounded shoulder and sleeve volumes, in the same moving
    # skeleton as the cloth. Do not change the guards used by either braid.
    for side in ('L','R'):
        for arm,extra in [('UpperArm',.044),('Forearm',.040),('Palm',.018)]:
            key=side+arm
            c=next(x for x in rig.colliders if x['name']==key)
            rig.colliders.append(dict(c,name=key+'Veil',radius=c['radius']+extra,
                                      height=c['height']+2*extra))
        sign=1. if side=='L' else -1.
        rig.capsule('VeilYoke'+side,'Spine2',[.153*sign,1.446,.0836],
                    [.224*sign,1.302,.1508],.034)
        # Smoothly ease over the back of the upper arm and sleeve cuff without
        # pinching the bind veil or trapping a warped panel forward of the arm.
        rig.capsule('VeilWing'+side,'Spine2',[.211*sign,1.298,.138],
                    [.296*sign,1.024,.185],.048)
        rig.capsule('VeilCuff'+side,side+'_Forearm',[.304*sign,1.082,.064],
                    [.340*sign,.836,.145],.072)

def interpolate(rows):
    # Each source interval is split into two. The solver has independent
    # warp and weft detail even where the visible mesh uses three columns.
    q=np.empty((len(rows)*2-1,3))
    q[::2]=rows
    q[1::2]=(rows[:-1]+rows[1:])*.5
    return q

def surface(world):
    crown=np.array([[world[f'Lily_Veil_771_{c}_{j:02}'][:3,3] for c in range(7)] for j in range(6)])
    panels=np.array([[[world[f'Lily_Lace_{p}_{c}_{j:02}'][:3,3] for c in range(3)]
                     for j in range(7)] for p in (870,909)])
    # Approach the two seams from the crown. Maintain the scooped shape at
    # the neck but blend the last row into the two trailing pieces.
    last=crown[4].copy()
    for s in range(2):
        indices=[0,1,2] if s==0 else [6,5,4]
        last[indices]=.20*panels[s,0]+.80*last[indices]
    upper=np.array([interpolate(row) for row in [*crown[:4],last]])
    grid=np.stack([interpolate(col) for col in upper.transpose(1,0,2)],axis=1)
    positions=list(grid.reshape(-1,3))
    rows=[list(range(c*COLS,(c+1)*COLS))for c in range(FORK+1)]
    faces=[]
    def stitch(a,b,offset):
        for j in range(len(a)-1):
            x,y,u,v=a[j],a[j+1],b[j],b[j+1]
            faces.extend([(x,u,y),(y,u,v)] if (j+offset)%2 else [(x,u,v),(x,v,y)])
    for i in range(FORK):stitch(rows[i],rows[i+1],i)
    # The two strips leave opposite outer sides of the same row. The
    # middle four edges are a free boundary. No zip or bridge down the slit.
    tailrows=[]
    bind={}
    for c in range(7):
        for j,r in enumerate((0,2,4,6,8,8)):
            bind[f'Lily_Veil_771_{c}_{j:02}']=rows[r][2*c]
    width=5
    row_index=(0,3,6,9,12,14,16)
    for s,panel in enumerate((870,909)):
        take=rows[-1][:width] if s==0 else rows[-1][-width:]
        a=panels[s].copy()
        # The authored rest links run inside the folds. The centre of the
        # material is up to 13 cm farther back. Follow a low-pass fit to
        # the weighted vertices, preserving the opening between the panels.
        shape=np.array([
            [[.227,1.353,.192],[.167,1.351,.240],[.075,1.35,.276]],
            [[.254,1.231,.315],[.168,1.219,.327],[.088,1.209,.314]],
            [[.267,1.100,.408],[.190,1.078,.419],[.105,1.068,.374]],
            [[.288,.945,.451],[.215,.929,.444],[.134,.915,.406]],
            [[.310,.775,.456],[.238,.760,.455],[.162,.742,.443]],
            [[.350,.602,.469],[.256,.583,.477],[.178,.559,.483]],
            [[.362,.505,.448],[.269,.477,.461],[.187,.461,.470]]])
        shape[:,:,0]*=1 if s else -1
        a=.10*a+.90*shape
        if s:a=a[:,::-1]
        a=np.stack([interpolate(q)for q in a])
        a[0]=np.array(positions)[take]
        a=np.concatenate((a,[a[-1]+.83*(a[-1]-a[-2])]))
        r0=0
        block=[take]
        for j,r1 in enumerate([*row_index[1:],TAIL]):
            for q in np.linspace(a[j],a[j+1],r1-r0+1)[1:]:
                prev=block[-1]
                nex=list(range(len(positions),len(positions)+width))
                positions.extend(q)
                stitch(prev,nex,len(block)-1+FORK)
                block.append(nex)
            r0=r1
        tailrows.append(block)
        for c in range(3):
            col=4-2*c if s else 2*c
            bind[f'Lily_Veil_771_{6-c if s else c}_05']=block[1][col]
            for j,r in enumerate(row_index):
                bind[f'Lily_Lace_{panel}_{c}_{j:02}']=block[max(1,r)][col]
    pos=np.array(positions,'<f4')
    tri=np.array(faces,'<u2')
    corners=pos[tri].astype(float)
    center=corners.mean(1)
    x,y,_=(corners-center[:,None]).transpose(1,0,2)
    normal=np.cross(x,y)
    assert (normal[:,2]>0).all()
    assert len(bind)==84 and len(pos)==297 and len(tri)==480
    return pos,tri,center,np.stack([x,y,normal],axis=1),bind,np.array(tailrows)

def settings():
    return dict(allGroups=3,bendCompliance=0.00030,compressCompliance=2.4e-05,
        stretchCompliance=.00000018,tetherSlack=.040,damping=0.275,followDamping=0.125,
        gravity=11.00,friction=.110,inertiaCarry=0.07,carryRelative=True,followVertical=0.84,
        shapeRoot=0.70,shapeTip=0.009,shapePower=3.35,rangeRoot=.036,rangeTip=0.72,
        radius=.0193,substeps=5,edgeCollision=True,groupMargin=[0.]*5,groupMask=31,
        keepSide=False,restSide=10,shell=1.,shellMargin=.008,legFollow=0.,
        maxDt=.05,teleport=1.5,torsoSpine=False,torsoAll=True,torsoDepth=.25,
        airDrag=3.6,relSpeedMax=4.6,airFront=0.74,ambientWind=0.0,windFlutter=0.0,
        jumpRelSpeedMax=0.25,backShapeScale=.24,backShapeTip=.006,
        backFollowDamping=.060,backCarry=.02,
        # Keep the lower veil hanging straight under gravity in yawed idle
        # poses, preserve horizontal sprint lift, decouple landing damping, and
        # avoid spine-plane keepSide vaulting during 180-degree crouch turns.
        trainAir=dict(lift=13.5,cycles=0.80,sag=1.95,drag=2.55,descentDrag=0.0,
                      descentLoad=0.,descentFollow=1.0,depthPower=1.38),
        turnChain=dict(frequency=4.4,damping=.97,gain=.25,pull=32.0,velocity=.030,
                       extraRange=.05,speed=6.4,angleLimit=20.,release=.34,
                       carry=.06,start=.22,stationary=.50),
        materialFlex=dict(rootHz=8.6,tipHz=3.25,damping=.96,transmit=.32,reach=.50,
                          stiffness=.125,carry=.08,cross=.070,masterFrame=True,
                          contact=1.,depthBias=.57,freedom=.50,seam=.46,plunge=.0))

def attach(profile):
    target=profile['target']
    motion=profile['secondaryMotion']
    world=world_matrices(target)
    ids={n['name']:i for i,n in enumerate(target)}
    assert active(profile)
    assert not any(c['name'].startswith(PREFIX)for c in motion['chains'])
    pos,tri,centers,basis,bindings,halves=surface(world)
    colliders={c['name']:c for c in motion['colliders']}
    names=[s+k+'Veil' for s in ('L','R')for k in ('UpperArm','Forearm','Palm')]
    names+=['Section'+str(i)for i in range(8)]+['NeckBase','Scalp']
    names+=[s+k for s in ('L','R')for k in ('Leg0','Leg1','Leg2','Leg3','Calf')]
    names.extend(k for k in colliders if k.startswith(('VeilYoke','VeilWing','VeilCuff')))
    if len(names)>32:raise ValueError('Veil collision mask too wide')
    rest=sorted({colliders[k]['bone'] for k in names},key=ids.get)
    opts=settings()
    out=BytesIO()
    def put(fmt,*args):out.write(struct.pack('<'+fmt,*args))
    put('4s8I',b'NROC',2,len(target),ids['Pelvis'],len(pos),len(tri),COLS,len(bindings),len(rest))
    out.write(pos.tobytes())
    depth=np.clip((pos[:,1].max()-pos[:,1])/np.ptp(pos[:,1]),0.,1.)
    out.write((.0025+.0075*depth).astype('<f4').tobytes())
    mask=np.full(len(pos),(1<<len(names))-1,dtype='<u4')
    mask[:COLS]=0
    for k,key in enumerate(names):
        if key[1:].startswith(('Leg','Calf')):
            mask[(1 if key[0]=='L' else -1)*pos[:,0]<-.06]&=np.uint32(0xffffffff^(1<<k))
    out.write(mask.tobytes())
    out.write(tri.tobytes())
    out.write(np.arange(COLS,dtype='<u2').tobytes())
    # Only the sewn edge follows head rotation exactly. A gradual transfer
    # prevents a downward glance from steering a metre of loose fabric.
    height=np.clip((pos[0,1]-pos[:,1])/TURN_SPAN,0,1)
    torso=height**2*(3.-2.*height)
    for _ in range(2):
        skin=[[(k,w) for k,w in [('Head',1.-u),(PARENT,u)] if w>1e-7]for u in torso]
        out.write(bytes(map(len,skin)))
        for x,row in zip(pos,skin):
            for bone,w in row:
                a=world[bone]
                put('H4f',ids[bone],w,*((x-a[:3,3])@a[:3,:3]))
    for name,vert in sorted(bindings.items(),key=lambda item:ids[item[0]]):
        hit=np.flatnonzero((tri==vert).any(1))
        assert 0<len(hit)<=8 and np.allclose(world[name][:3,:3],np.eye(3))
        areas=np.linalg.norm(basis[hit,2],axis=1)
        put('HH',ids[name],len(hit))
        for face,w in zip(hit,areas/areas.sum()):
            inv=np.linalg.inv(basis[face])
            loc=(world[name][:3,3]-centers[face])@inv
            put('H13f',face,w,*inv.ravel(),*loc)
    for bone in rest:put('H16f',ids[bone],*world[bone].T.flatten())
    limits=[]
    for k,key in enumerate(names):
        c=colliders[key]
        m=world[c['bone']]
        d=pos-m[:3,3]-m[:3,:3]@c['position']
        axis=m[:3,:3]@Rotation.from_quat(c['rotation']).apply([0,1,0])
        h=max(0.,.5*c['height']-c['radius'])
        dist=np.linalg.norm(d-np.clip(d@axis,-h,h)[:,None]*axis,axis=1)
        for i in np.flatnonzero(((mask&(1<<k))!=0)&(dist<c['radius']+opts['radius'])):
            limits.append((i,k,dist[i]))
    put('I',len(limits))
    for row in limits:put('HHf',*row)
    shell=dict(cloth='lily-skirt',margin=.014,shell=.77,backMargin=.022,backShell=.88,
               depth=.165,reach=.40,borderPad=.011,hemBorderPad=.026,maxPush=.016)
    motion['cloth'].append(dict(name=NAME,colliders=names,params=opts,overCloth=shell,
                               asset=base64.b64encode(out.getvalue()).decode('ascii')))
    return dict(name=NAME,vertices=len(pos),triangles=len(tri),pinned=COLS,bones=len(bindings),
                colliders=names,restLimits=len(limits),freePanels=2,freeRows=TAIL)

def view(profile):
    m=profile['secondaryMotion']
    c=next(c for c in m['cloth'] if c['name']==NAME)
    return dict(profile,secondaryMotion=dict(m,cloth=[c]))


def paint(points,weights,order,world):
    """Re-skin only veil-dominated cloth at/below the shoulders.

    Parameterize each side across its folded width and down its length.
    Inside the original head seam, fade back to the authored weights. The
    common cutout and outline passes then use the very same physical field.
    """
    pos,_,_,_,bnd,_=surface(world)
    mask=np.array([k.startswith(PREFIX) for k in order[:weights.shape[1]]])
    mass=weights[:,mask].sum(1)
    valid=np.flatnonzero((mass>.875)&(points[:,1]<1.482))
    result=weights.copy()
    for side,panel in enumerate((870,909)):
        sign=side*2-1
        idx=valid[sign*points[valid,0]>0]
        x,y=points[idx,:2].T
        # A shared centre under the clasp is part of the short veil.
        blend=np.clip((1.482-y)/.12,0.,1.)*np.clip((abs(x)-.040)/.035,0.,1.)
        keep=blend>0.
        idx,y,blend=idx[keep],y[keep],blend[keep]
        columns=[0,1,2] if side==0 else [6,5,4]
        keys=[[f'Lily_Veil_771_{c}_{i:02}'for c in columns] for i in range(5)]
        keys+=[[f'Lily_Lace_{panel}_{c}_{i:02}'for c in range(3)]for i in range(7)]
        table=np.array([[order.index(k) for k in row]for row in keys])
        assert table.max()<weights.shape[1]
        proxy=np.array([[pos[bnd[k]] for k in row]for row in keys])
        bones=np.array([[world[k][:3,3]for k in row]for row in keys])
        anchors=.56*proxy+.44*bones
        heights=anchors[:,:,1].mean(1)
        heights[5:]-=.44*np.array([.038,.022,.012,.006,0.,0.,0.])
        heights[5]=1.327
        assert np.all(np.diff(heights)<0)
        row=np.interp(-y,-heights,np.arange(len(heights)))
        j=np.minimum(row.astype(int),len(heights)-2)
        t=row-j
        cross=anchors[j]*(1.-t)[:,None,None]+anchors[j+1]*t[:,None,None]
        span=cross[:,0]-cross[:,2]
        metric=span*np.array([1.,.13,.52])
        u=((points[idx]-cross[:,2])*metric).sum(1)/np.maximum(1.e-8,(span*metric).sum(1))
        col=np.clip((1.02-2.*u)*.60+1.05,0,2)
        i=np.minimum(col.astype(int),1)
        s=col-i
        result[idx]*=(1-blend)[:,None]
        for dc,dcw in [(0,1-s),(1,s)]:
            for dr,drw in [(0,1-t),(1,t)]:
                result[idx,table[j+dr,i+dc]]+=blend*drw*dcw
    assert np.allclose(result.sum(1),weights.sum(1),atol=2.e-6)
    assert np.array_equal(result[mass<=.875],weights[mass<=.875])
    return result

