"""Re-pose the FLVER vertices for a local stress test, without launching the game."""
import numpy as np
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial.transform import Rotation
from preview import load,render

def test(folder,skeleton,output,pattern='*_5050.npz'):
    nodes=json.loads(Path(skeleton).read_text('utf-8'))[:56]
    parts,maps=load(folder,pattern)
    offsets=[]
    for p in sorted(folder.glob(pattern)):
        with np.load(p) as f:
            offsets.append((f['bones'],f['weights']/255.))
    samples=[
        (0,{9:(0,30,0),13:(5,0,-24),17:(-12,0,22),14:(68,0,-16),18:(30,0,15)}),
        (-50,{7:(0,-10,0),9:(0,-26,0),13:(-16,0,-20),17:(32,0,28),14:(15,0,0),18:(48,0,0),10:(36,0,0),11:(-17,0,0),20:(-41,0,0),38:(-16,0,0)}),
        (166,{7:(2,-12,0),9:(0,-20,0),13:(22,0,-30),17:(-24,0,14),14:(52,0,0),18:(13,0,0),10:(-15,0,0),11:(32,0,0),20:(-14,0,0),38:(-34,0,0)})
    ]
    frame=Image.new('RGB',(1800,1080),'#191a2a')
    for panel,(angle,pose) in enumerate(samples):
        matrices=[]
        for i,node in enumerate(nodes):
            parent=node['ParentIndex']
            mat=np.eye(4)
            if i in pose:
                pivot=np.array(node['p'])
                r=Rotation.from_euler('xyz',pose[i],degrees=True).as_matrix()
                mat[:3,:3]=r
                mat[:3,3]=pivot-r@pivot
            matrices.append(matrices[parent]@mat if parent>=0 else mat)
        updated=[]
        for (p,n,uv,groups),(ids,w) in zip(parts,offsets):
            assert np.max(abs(w.sum(1)-1))<1e-5
            x=np.einsum('ni,nijk->njk',w,np.array(matrices)[ids])
            pn=np.einsum('nij,nj->ni',x[:,:3,:3],p)+x[:,:3,3]
            normal=np.einsum('nij,nj->ni',x[:,:3,:3],n)
            normal/=np.maximum(1e-8,np.linalg.norm(normal,axis=1,keepdims=True))
            assert np.isfinite(pn).all()
            for name,t in groups.items():
                d0=np.linalg.norm(p[t[:,0]]-p[t[:,1]],axis=1)
                d=np.linalg.norm(pn[t[:,0]]-pn[t[:,1]],axis=1)
                extreme=(d-d0).max()
                if extreme>.018: print('pose',panel,name,'max edge growth', round(extreme*1000,1),'mm')
            updated.append((pn.astype('f'),normal.astype('f'),uv,groups))
        frame.paste(render(updated,maps,(600,1000),angle,2),(600*panel,0))
    draw=ImageDraw.Draw(frame)
    draw.text((38,1040),"Lily    /    莉莉     ·     鸣潮 / 1010浣",font=ImageFont.truetype('msyh.ttc',24),anchor='lm',fill='#eedce8')
    draw.text((1760,1040),"NIGHTREIGN    /    离线蒙皮测试    ·    自定义姿势",font=ImageFont.truetype('msyh.ttc',22),anchor='rm',fill='#bdbcd6')
    frame.save(output)

if __name__=='__main__':
    test(Path('temp/verify'),'temp/ref/base.json','temp/pose.png')

