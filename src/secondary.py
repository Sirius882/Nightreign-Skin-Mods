"""Build Lily's secondary skeleton and event-driven pose profile from Lily 1.05."""
from pathlib import Path
from dataclasses import replace
import json
import numpy as np
from scipy.spatial.transform import Rotation
import rig

# Numbers are tuned for the PMX model in metres. Columns control the
# root, spring, stiffness, gravity, inertial filtering, cone, radius, wind.
TUNING = {
    "Fringe":  (.52,.39,.18,.04,.86,10,.005,.013),
    "Hair":    (.28,.55,.07,.10,.76,28,.012,.065),
    "Braid":   (.32,.53,.09,.10,.77,25,.014,.050),
    # A lace strip continues the upper veil. Their bends accumulate in a turn.
    "Veil":    (.59,.30,.23,.04,.90,6,.009,.022),
    "Lace":    (.50,.31,.19,.06,.84,10,.009,.048),
    "Flowers": (.48,.40,.13,.03,.75,12,.006,.025),
    "Skirt":   (.49,.34,.18,.07,.76,21,.008,.022),
    "Train":   (.38,.42,.11,.11,.71,20,.009,.040),
    "Sash":    (.38,.42,.12,.10,.73,17,.007,.035),
    "Ribbon":  (.43,.44,.13,.07,.76,17,.006,.03),
    "Sleeve":  (.49,.37,.14,.09,.78,17,.007,.016),
    "Charm":   (.32,.47,.065,.18,.64,23,.005,.02),
    "Buckle":  (.49,.42,.10,.10,.73,14,.004,.01),
    "Corset":  (.69,.38,.24,.014,.9,5,.006,0),
}

def write_json(file,obj):
    Path(file).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding="utf-8")

def fitted(model,base):
    # Run unweighted bone markers through exactly the same rest-pose adjustment
    # as the exported dress. This also accounts for the changed shoulder width.
    n=len(model.bones)
    bt=np.zeros((n,4),dtype=model.bone_ids.dtype)
    bt[:,0]=np.arange(n)
    wt=np.zeros((n,4),dtype=model.weights.dtype)
    wt[:,0]=1
    bp=np.array([b.pos for b in model.bones])
    proxy=replace(model, pos=np.vstack((model.pos,bp)),norm=np.vstack((model.norm,np.tile([0,0,1],(n,1)))),
        bone_ids=np.vstack((model.bone_ids,bt)),weights=np.vstack((model.weights,wt)))
    x,norm,w=rig.bind(proxy,base)
    return x[:-n],norm[:-n],w[:-n],x[-n:]

def world_matrices(nodes):
    table={}
    for i,b in enumerate(nodes):
        A=np.eye(4)
        A[:3,:3]=Rotation.from_quat(b['rotation']).as_matrix()
        A[:3,3]=b['translation']
        if b['parent']>=0:
            A=table[nodes[b['parent']]['name']]@A
        table[b['name']]=A
    return table

def unit(x):
    x=np.asarray(x,float)
    assert np.linalg.norm(x)>1e-6
    return x/np.linalg.norm(x)

def quat(R):
    return Rotation.from_matrix(R).as_quat().tolist()

def chain_axes(v):
    u=unit(v)
    x=unit(np.cross(u,np.eye(3)[np.argmin(abs(u))]))
    # The type-1 cone is centered on its local Y axis at rest.
    return x.tolist(),u.tolist()

class Physics:
    def __init__(self,src,model,extra,base,markers,target=None):
        self.source=src
        self.N=[dict(b,scale=[1.,1.,1.]) for b in (target or src)]
        self.index={n['name']:i for i,n in enumerate(self.N)}
        self.world=world_matrices(self.N)
        self.model=model
        self.m=markers
        self.base=[n['Name'] for n in base]
        for n in base:
            assert np.linalg.norm(self.world[n['Name']][:3,3]-n['p'])<.0001,n['Name']
        self.assign={}
        self.chains=[]
        self.colliders=[]
        self.bodies={x.bone:x for x in extra.bodies if x.mode}
        self.setup_colliders()
        self.make_chains()
        from drape import apply
        apply(self)
        for name in ('LilyMeshCarrier','LilyHead','LilyRegistration'):
            parent="Master" if name=="LilyMeshCarrier" else "Spine2"
            self.add(name,parent,self.world[parent][:3,3])

    def add(self,name,parent,pos):
        assert name not in self.index
        a=self.world[parent]
        local=a[:3,:3].T@(pos-a[:3,3])
        self.index[name]=len(self.N)
        self.N.append(dict(name=name,parent=self.index[parent],translation=local.tolist(),
                           rotation=quat(a[:3,:3].T),scale=[1.,1.,1.]))
        self.world[name]=np.eye(4)
        self.world[name][:3,3]=pos

    def setup_colliders(self):
        def capsule(name,bone,p1,p2,r):
            a=self.world[bone]
            pos=a[:3,:3].T@((np.array(p1)+p2)/2-a[:3,3])
            v=a[:3,:3].T@(np.subtract(p2,p1))
            h=np.linalg.norm(v)
            q=Rotation.align_vectors(unit(v),[0,1,0])[0].as_quat().tolist() if h>1e-6 else [0.,0.,0.,1.]
            self.colliders.append(dict(name=name,bone=bone,shapeType=int(h>1e-6),
                position=pos.tolist(),rotation=q,radius=r,height=float(h+2*r) if h else 0.,
                insideBounds=False,bonesAsSpheres=False))
            return name
        self.capsule=capsule
        self.head=[capsule('Scalp','Head',[0,1.586,.048],[0,1.652,.048],.076)]
        self.torso=[capsule('NeckBase','Neck',[0,1.438,.056],[0,1.514,.056],.041),
                    capsule('Shoulders','Spine2',[-.092,1.403,.045],[.092,1.403,.045],.058),
                    capsule('Ribs','Spine2',[-.04,1.306,.012],[.04,1.306,.012],.072),
                    capsule('Waist','Spine1',[0,1.127,.016],[0,1.234,.016],.073),
                    capsule('Hip','Pelvis',[-.06,1.036,.033],[.06,1.036,.033],.081)]
        self.legs=[];self.arms=[]
        for side in ['L','R']:
            for a,b,r,bucket in [('Thigh','Calf',.064,self.legs),('Calf','Foot',.042,self.legs),
                                 ('UpperArm','Forearm',.033,self.arms),('Forearm','Hand',.026,self.arms)]:
                bone=side+'_'+a
                x=self.world[bone][:3,3]
                y=self.world[side+'_'+b][:3,3]
                bucket.append(capsule(side+a,bone,x+.055*(y-x),x+.87*(y-x),r))
            hand=side+'_Hand'
            x=self.world[hand][:3,3]
            self.arms.append(capsule(side+'Palm',hand,x,self.world[side+'_Finger2'][:3,3],.028))

    def chain(self,category,label,indices,parent,colliders=(),alpha=1.,tip=None,points=None):
        indices=list(indices)
        prefix='Lily_'+category+'_'+str(label)
        ps=np.array([self.m[i] for i in indices]) if points is None else np.array(points)
        if tip is None:
            tip=ps[-1]+(ps[-1]-ps[-2])*.78
        vs=np.diff(np.vstack((ps,tip)),axis=0)
        names=[prefix+'_%02d'%j for j in range(len(ps))]
        nodes=[]
        for j,(i,pos,v,name) in enumerate(zip(indices,ps,vs,names)):
            self.add(name,parent if j==0 or category=='Skirt' else names[j-1],pos)
            assert i not in self.assign,i
            self.assign[i]=[(name,alpha)]
            t=j/max(1,len(ps)-1)
            pull,spring,stiff,g,immob,angle,r,wind=TUNING[category]
            if category=='Lace':
                # Support the root of the long panel, keep the trailing hem free.
                angle=round(angle*(.7+.4*t),3)
            if i in self.bodies:
                b=self.bodies[i]
                spring*=float(np.clip(1.09-b.angular_damping*.16,.93,1.09))
                r=float(np.clip(b.size[0]*rig.SCALE,.65*r,1.4*r))
            ax,ay=chain_axes(v)
            nodes.append(dict(bone=name,child=names[j+1] if j+1<len(ps) else None,vector=v.tolist(),
                pull=pull*(1-.2*t),spring=spring,stiffness=stiff,gravity=g,gravityFalloff=.08,
                immobile=immob-.09*t,radiusBegin=r,radiusEnd=r,maxAngle=[angle,angle],
                limitAxisX=ax,limitAxisY=ay,maxStretch=0.,maxSquish=0.,stretchMotion=0.,
                boneRatio=t,transformRatio=t,wind=wind*(.4+.6*t)))
        self.chains.append(dict(name=prefix,version=1,integrationType=1,immobileType=1,
            collisionIterations=3,isAnimated=False,limitType=1,colliders=list(colliders),nodes=nodes))
        return names

    def grid(self,category,start,rows,cols,keep,parent,colsToUse=None,colliders=(),blend=None):
        # Simplify the vertical chains, interpolating onto adjacent simulated
        # joints. Preserve the lateral interpolation from the PMX surface.
        for c in (range(cols) if colsToUse is None else colsToUse):
            ids=[start+row*cols+c for row in keep]
            names=self.chain(category,str(start)+'_'+str(c),ids,parent,colliders)
            for row in range(rows):
                if row<keep[0]:continue
                w=1. if blend is None else blend(row)
                t=np.interp(row,keep,range(len(keep)))
                j=int(t);f=t-j
                self.assign[start+row*cols+c]=[(names[j],float(w*(1-f)))]
                if f>0:self.assign[start+row*cols+c].append((names[j+1],float(w*f)))

    def sash_colliders(self):
        # The two front ties lie on top of the raised pleats, several cm
        # outside the cloth solver mesh. Follow its display bones without
        # feeding these contacts back into the skirt or the other chains.
        axis=unit([0.,1.,.218])
        rotation=Rotation.align_vectors(axis,[0,1,0])[0].as_quat().tolist()
        names=[]
        for col in (19,0,1):
            # Offsets in the skirt joints' bind axes, measured in metres.
            # Leave an air gap around both ties at rest, including the tips.
            offsets=(.014,.007,0.,-.008) if col==0 else (.009,0.,-.009,-.019)
            for row,z in enumerate(offsets):
                bone=f'Lily_Skirt_121_{col}_{row:02}'
                assert bone in self.world
                name=f'SashGuard_{col}_{row}'
                self.colliders.append(dict(name=name,bone=bone,shapeType=1,
                    position=[0.,0.,z],rotation=rotation,radius=.050,height=.158,
                    insideBounds=False,bonesAsSpheres=False))
                names.append(name)
        return names

    def make_chains(self):
        soft=self.torso+self.legs+self.arms
        for i in range(458,506):
            if self.model.bones[i].parent!=35:continue
            stop=i+1
            while stop<506 and self.model.bones[stop].parent==stop-1:stop+=1
            cat='Braid' if i==496 else 'Hair' if i>=478 and i<494 else 'Fringe'
            # The braid and long hair have fixed roots inside the scalp.
            self.chain(cat,i,range(i,stop),'Head',self.torso+self.arms if cat!='Fringe' else self.head,.88 if cat=='Fringe' else .96)
        self.grid('Veil',771,11,7,[1,3,5,7,9,10],'Head',colliders=self.torso+self.arms+self.head,
                  blend=lambda r:min(.97,.25+r*.14))
        for start in (870,909):
            for c in range(3):
                pc=c if start==870 else 6-c
                parent=self.assign[771+7*8+pc][0][0]
                self.grid('Lace',start,13,3,[0,2,4,6,8,10,11],parent,[c],soft)
        for i,n in [(848,6),(855,3),(859,6),(866,3)]:
            self.chain('Flowers',i,range(i,i+n),self.assign[781][0][0],self.torso,.9)
        self.grid('Skirt',121,12,20,[3,5,7,9,10],'Spine',colliders=self.legs+self.torso[-1:],
                  blend=lambda r:min(.86,.20+(r-3)*.14))
        for i in (361,374):
            self.chain('Train',i,range(i,i+12),'Spine',soft,.89)
        front=soft+self.sash_colliders()
        for i in (394,399):
            self.chain('Sash',i,range(i,i+5),'Spine2',front,.9)
        for i in (404,410):
            self.chain('Ribbon',i,range(i,i+6),'Spine2',(),.72)
        self.chain('Charm',387,range(387,393),'Spine2',self.torso,.85)
        self.chain('Buckle',416,[416,417],'Spine2',(),.7)
        for side in (0,1):
            tag=('L','R')[side]
            for root in range(515+16*side,531+16*side,4):
                self.chain('Ribbon',root,[root,root+2],tag+'_UpperArm',(),.72,self.m[root+3])
                self.assign[root+1]=[(self.assign[k][0][0],.36) for k in (root,root+2)]
                self.assign[root+3]=self.assign[root+2]
            self.grid('Sleeve',547+112*side,16,7,[5,7,9,11,14],tag+'_Forearm',
                      colliders=self.torso+[tag+'Forearm',tag+'Palm'],
                      blend=lambda r:min(.9,.14+.135*(r-5)))
            i=449+side*5
            self.chain('Corset',i,[i],'Spine2',(),.44,self.m[i+1])
            root=948+5*side
            for i in (root+1,root+3):
                self.chain('Ribbon',i,[i,i+1],tag+'_Calf',(),.92)
        for i in (958,960,962):
            self.chain('Charm',i,[i],'Spine1' if i!=962 else 'L_Forearm',(),1.,self.m[i+1])

    def order(self,ids):
        used=set(self.base)
        for i in ids:
            for label,_ in self.assign.get(int(i),[]):
                k=self.index[label]
                while k>=0 and self.N[k]['name'] not in used:
                    used.add(self.N[k]['name'])
                    k=self.N[k]['parent']
        order=self.base+[b['name'] for b in self.N if b['name'] in used and b['name'] not in self.base]
        assert len(order)<=255, ('8-bit FLVER palette overflow',len(order))
        return order+[b['name'] for b in self.N if b['name'] not in used],len(order)

    def weights(self,vertices,basew,order,size):
        # Accumulate PMX weights into a local FLVER palette before taking the
        # four strongest influences. Preserve a gentle body-follow component.
        n=len(vertices)
        out=np.zeros((n,size),np.float32)
        b=self.model.bone_ids[vertices];w=self.model.weights[vertices]
        names={name:i for i,name in enumerate(order)}
        matrix=np.zeros((len(self.model.bones)+1,2,2),np.float32)
        for i,links in self.assign.items():
            for k,(name,value) in enumerate(links):
                if names[name]<size:matrix[i,k]=names[name],value
        for j in range(4):
            for k in range(2):
                link=matrix[b[:,j],k]
                np.add.at(out,(np.arange(n),link[:,0].astype(int)),link[:,1]*w[:,j])
        out[:,:56]=basew[vertices]*np.clip(1-out.sum(1,keepdims=True),0,1)
        assert np.allclose(out.sum(1),1.,atol=1e-5)
        return out

    def profile(self,orders,slot):
        unique=[]
        for k in ['bd','hd','am','lg']:
            if orders[k] not in unique:unique.append(orders[k])
        parents=[]
        for names in unique:
            mapping={self.index[name]:j for j,name in enumerate(names)}
            parents.append([mapping.get(self.N[self.index[name]]['parent'],-1) for name in names])
            assert all(-1<=j<i for i,j in enumerate(parents[-1]))
        return dict(schema='EldenNR.PoseRetarget.Profile.v1',name=f'Lily-{slot}',
             source=self.source,target=self.N,skinIds=[1720001+slot-7900+100*i for i in range(10)],
             partBoneOrders=unique,partBoneParents=parents,skinBlendDrivers=[],
             secondaryMotion=dict(engine='native-physbone-v1',schema='EldenNR.NativePhysBone.v1',
               sourceScale=1.,originJumpContinuity=10.,chains=self.chains,colliders=self.colliders,
               constraints=[],cloth=[]),nativeAxesOutput=True,
             facial=dict(enabled=True,profileAsset='expressions/lily-morph.bin',
                eventAsset='expressions/events.tsv',hotkey='Ctrl+Shift+F4'),
             bodyShape=dict(shoulder=0.,arm=3.),secondaryInputPartOrder=0)

