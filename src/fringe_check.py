"""Check the loose hair against the authored face and eye surfaces.

Separate the fixed-in-place base triangles from the rest of each strand.
Contact at a root can come from the fitted model even in the bind pose.
All input positions, weights and triangles are read back from the FLVER.
"""
import json
import numpy as np
from contact_check import check
from motion_suite import read

def facial_meshes(profile,decoded):
    file=decoded/'bd_m_5050.npz'
    if not file.is_file():file=decoded/('bd_m_'+profile['name'].split('-')[-1]+'.npz')
    order=json.loads(read(file.with_suffix('.order.json')))
    if order not in profile['partBoneOrders']:raise ValueError('Unrecognized head skeleton')
    names=[n['name'] for n in profile['target']]
    groups=[c['name'] for c in profile['secondaryMotion']['chains']
            if c['name'].startswith(('Lily_Fringe_','Lily_Hair_')) and c['name']!='Lily_Hair_478']
    with np.load(file) as m:
        p=m['pos'].astype(float)
        ids=np.array([names.index(n) for n in order])[m['bones']]
        w=m['weights'].astype(float)/255.
        tri,mat=m['tri'],m['mat']
    if not np.allclose(w.sum(1),1.):raise ValueError('Non-unit weight')
    dominant=ids[np.arange(len(ids)),w.argmax(1)]
    def part(faces,labels):
        vertices,indices=np.unique(faces,return_inverse=True)
        return p[vertices],ids[vertices],w[vertices],indices.reshape(-1,3),labels
    group=np.array([next((i for i,g in enumerate(groups) if name.startswith(g+'_')),-1) for name in names])
    level=np.array([int(n.rsplit('_',1)[1]) if g>=0 else -1 for n,g in zip(names,group)])
    hair=tri[np.isin(mat,['Lily_Bangs_D','Lily_Hair_D'])]
    k=np.sort(group[dominant[hair]],axis=1)[:,1]
    tip=np.sort(level[dominant[hair]],axis=1)[:,1]>0
    if set(k[k>=0])!=set(range(len(groups))):raise ValueError('Missing side hair')
    strands=part(hair[k>=0],k[k>=0]*2+tip[k>=0])
    mask=np.isin(mat,['Lily_Face_D','Lily_Eye_D'])
    skin=part(tri[mask],(mat[mask]=='Lily_Eye_D').astype(int))
    labels=[name.removeprefix('Lily_')+'_'+zone for name in groups for zone in ('root','free')]
    return (strands,skin),labels

def contacts(profile,decoded,poses):
    meshes,labels=facial_meshes(profile,decoded)
    bind=np.zeros((1,len(profile['target']),3,4))
    bind[0,:,:,:3]=np.eye(3)
    return dict(bind=check(meshes,bind,range(1),regions=labels,surfaces=('face','eyes')),
                moving=check(meshes,poses,range(len(poses)),regions=labels,surfaces=('face','eyes')))

