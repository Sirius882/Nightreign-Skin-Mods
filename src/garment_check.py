"""Separate the veil and hanging ties from the other faces in the AM atlas.

Counts are diagnostic. The waist attachment shares a sewn seam with the
bodice. Split it out and report it, including the first two weighted joints.
Arm and cuff intersections have different visual and physical costs.
"""
import json
import numpy as np
from motion_suite import read
from contact_check import check, SURFACES

REGIONS=('Sash_394','Sash_399','Train_seam','Train_free','Veil','Lace_870','Lace_909')

def contour(profile,decoded):
    file=decoded/'am_m_5050.npz'
    if not file.is_file():file=decoded/('am_m_'+profile['name'].split('-')[-1]+'.npz')
    order=json.loads(read(file.with_suffix('.order.json')))
    if order not in profile['partBoneOrders']:raise ValueError('Unknown AM bone order')
    names=[b['name'] for b in profile['target']]
    with np.load(file) as m:
        pos=m['pos'].astype(float)
        ids=np.array([names.index(n) for n in order])[m['bones']]
        w=m['weights'].astype(float)/255.
        tri=m['tri'][m['mat']=='Lily_Veil_D']
    if not np.allclose(w.sum(1),1.):raise ValueError('Non-unit weight')
    def region(bone):
        if bone.startswith('Lily_Train_'):return 2+int(int(bone.rsplit('_',1)[1])>=2)
        return next((i for i,name in enumerate(REGIONS) if bone.startswith('Lily_'+name+'_')),-1)
    levels=np.array([region(n) for n in names])
    dominant=ids[np.arange(len(pos)),w.argmax(1)]
    labels=np.sort(levels[dominant[tri]],axis=1)[:,1]
    keep=labels>=0
    if set(labels[keep])!=set(range(len(REGIONS))):raise ValueError('Missing garment panel')
    sub,faces=np.unique(tri[keep],return_inverse=True)
    return pos[sub],ids[sub],w[sub],faces.reshape(-1,3),labels[keep]

def contacts(profile,decoded,body,poses):
    return check((contour(profile,decoded),body),poses,range(len(poses)),
                 regions=REGIONS,surfaces=[*SURFACES,'sleeves'])
