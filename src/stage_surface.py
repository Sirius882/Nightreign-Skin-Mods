"""Check the staged Lily export and promote just its validated files.

This utility never writes to the launcher or any game directory. Use
dynamic_install for pose data after importing the new four-part folder.
"""
from pathlib import Path
from dynamic_build import WORK,DEST,EXPORT,digest
from secondary import world_matrices
from cloth_check import solve,decode
from veil_cloth import view,PREFIX
from motion_check import solve as solve_chains
from drape import weave
from retune import load
import os,tomllib,tempfile
import numpy as np
import argparse

STAGE=WORK/'surface-build'
NEW=STAGE/'dist'

def check_roll(o,p,a,b,source):
    """A roll update may change only helper pivots and parent-to-helper shares."""
    from limb_weights import HELPERS
    from limb_check import export
    skip={'partBoneOrders','partBoneParents','secondaryMotion','target'}
    assert {k:v for k,v in o.items() if k not in skip}=={k:v for k,v in p.items() if k not in skip}
    for old,new in zip(o['target'],p['target'],strict=True):
        if old!=new:
            assert old['name'] in HELPERS and dict(old,translation=new['translation'])==new
    names=[n['name'] for n in p['target']]
    base=np.array([n['parent'] if n['name'] in HELPERS else i for i,n in enumerate(p['target'])])
    def original(path,m):
        order=load(path.with_suffix('.order.json'))
        assert len(order)==len(names)==len(set(order))==556
        ids=np.asarray([names.index(n) for n in order])[m['bones']]
        w=np.zeros((len(ids),len(names)),np.uint8)
        np.add.at(w,(np.arange(len(w))[:,None],base[ids]),m['weights'])
        assert np.all(w.sum(1)==255)
        return w
    assert len(list(b.glob('*.npz')))==4
    for path in b.glob('*.npz'):
        old=a/path.name
        with np.load(path) as B,np.load(old) as A:
            for k in ('pos','norm','tri','uv','mat'):assert np.array_equal(A[k],B[k])
            assert np.array_equal(original(old,A),original(path,B)),path
            if path.name[:2] not in ('lg','hd'):
                assert np.array_equal(A['bones'],B['bones']) and np.array_equal(A['weights'],B['weights'])
    assert len(export(source,b,None)['parts']['lg']['helpers'])==16
    print('Equivalent parent weights and 16 aligned twist helpers verified')

def check(report,roll=False):
    import json
    source=STAGE/'profile.json' if roll else WORK/'surface.json'
    p=load(source)
    o=load(DEST/'pose-retarget/Lily-7900.json')
    m=load(NEW/'build.json')
    test=load(report)
    assert test['sha256']==digest(source) and test['frames']==2880
    for q in test['sequences']:
        assert not any(q['crossings'].values())
        assert not any(q['chain']['sides'][k+'_cross_frames']for k in ('front','rear'))
        assert q['skirt']['veil']['max_pin_error_mm']<.01
        print(q['test'],q['mirror'],[(k,h,v['crossing_frames'])for k,val in q['garment_contacts'].items()
                                    for h,v in val.items()if h.startswith(('Veil','Lace'))])
    a,b=WORK/'check5050',STAGE/'decoded'
    for name,h in test['geometry'].items():assert digest(b/name)==h
    for x,h in m['sha256'].items():assert digest(NEW/EXPORT.relative_to(DEST)/x)==h
    assert len(m['sha256'])==4
    original=load(DEST/'build.json')
    assert all(digest(EXPORT/x)==h for x,h in original['sha256'].items())
    dds=lambda f:{x.name:digest(x) for x in f.glob('*.dds')}
    assert len(dds(a))==61 and dds(a)==dds(b)
    if roll:check_roll(o,p,a,b,source)
    else:assert o['partBoneOrders']==p['partBoneOrders']
    rest=world_matrices(o['target'])
    after=world_matrices(p['target'])
    assert list(rest)==list(after) and len(after)==556
    if not roll:assert all(np.allclose(after[k],v,atol=1e-6)for k,v in rest.items())
    assert roll or all(i==j or i['name'].startswith((*PREFIX,'Lily_Flowers_'))
               for i,j in zip(o['target'],p['target']))
    staged=load(NEW/'pose-retarget/Lily-7900.json')
    assert {k:v for k,v in p.items() if k!='secondaryMotion'}=={k:v for k,v in staged.items() if k!='secondaryMotion'}
    for f in (NEW/'pose-retarget/expressions').glob('*'):
        assert digest(f)==digest(DEST/f.relative_to(NEW))
    for file in (() if roll else b.glob('*.npz')):
        with np.load(file)as B,np.load(a/file.name)as A:
            for k in ('pos','norm','tri','uv','mat'):assert np.array_equal(A[k],B[k])
            changed=(A['bones']!=B['bones']).any(1)|(A['weights']!=B['weights']).any(1)
            if file.stem.startswith('am_'):
                assert set(B['mat'][changed[B['tri']].any(1)])=={'Lily_InkVeil_D','Lily_Veil_D'}
                order=load(file.with_suffix('.order.json'))
                old=np.array([k.startswith(PREFIX)for k in order])
                assert np.all((old[A['bones']]*A['weights']).sum(1)[changed]>215)
            else:assert not changed.any()
            assert np.all(B['weights'].sum(1)==255)
            print(file.stem,'changed weights',int(changed.sum()))
    sm=p['secondaryMotion']
    assert weave(sm)==60 and sm==load(source)['secondaryMotion']
    bindings={}
    stats=decode(view(p),binding_data=bindings)[0]
    assert stats['bindings']==84 and not stats['chain_overlap']
    assert {p['target'][j]['name']for j in bindings['bone_ids']}=={k for k in after if k.startswith(PREFIX)}
    assert len(sm['cloth'])==2 and len(sm['chains'])==58
    assert len({n['bone']for c in sm['chains']for n in c['nodes']})==219
    for key,q in [('Lily-veil-cloth',view(p)),('Lily-cloth',p)]:
        result=solve(q)
        assert result['last_10_frames_drift_mm']<2. and result['max_pin_error_mm']<.01
        result['expanded_capsule_stress']=solve(q,expanded=True)
        (NEW/(key+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    check=solve_chains(p)[3]
    assert check['max_length_error_mm']<.01 and check['last_10_frames_drift_mm']<2.
    m.update(colliders=len(sm['colliders']),chains=len(sm['chains']),chainNodes=219)
    m['cloth']['veil'].update(colliders=sm['cloth'][1]['colliders'],restLimits=stats['exceptions'])
    (NEW/'build.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf8')
    pf=NEW/'pose-retarget/Lily-7900.json'
    pf.write_bytes(source.read_bytes())
    (pf.parent/'lily-profile.toml').write_text(f'[[profiles]]\nfile = "{pf.name}"\nsha256 = "{digest(pf)}"\n',encoding='utf-8')
    print('Staged',m['nodes'],m['chains'],m['chainNodes'],m['colliders'],digest(pf))
    print('Validation OK')
    return p

def promote():
    files=sorted(f.relative_to(NEW)for f in NEW.rglob('*')if f.is_file())
    allowed={EXPORT.relative_to(DEST)/k for k in load(NEW/'build.json')['sha256']}
    allowed.update(f.relative_to(NEW)for f in (NEW/'pose-retarget').rglob('*')if f.is_file())
    allowed.update(map(Path,['Lily-preview.png','Lily-veil-cloth.json','Lily-cloth.json','build.json']))
    assert set(files)==allowed
    before={k:(DEST/k).read_bytes()if (DEST/k).exists()else None for k in files}
    done=[]
    def replace(k,data):
        with tempfile.NamedTemporaryFile(dir=WORK,delete=False)as tmp:
            tmp.write(data)
        os.replace(tmp.name,DEST/k)
    try:
        for k in files:
            if before[k]==(NEW/k).read_bytes():continue
            assert ((DEST/k).read_bytes()if (DEST/k).exists()else None)==before[k]
            replace(k,(NEW/k).read_bytes())
            done.append(k)
        assert all(digest(DEST/k)==digest(NEW/k)for k in files)
    except BaseException:
        for k in reversed(done):
            if before[k] is None:(DEST/k).unlink()
            else:replace(k,before[k])
        raise
    print('Published to project only',len(done))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('report',type=Path)
    ap.add_argument('--publish-local',action='store_true')
    ap.add_argument('--limb-roll',action='store_true',help='Verify reweighted limbs against the installed surface rig')
    args=ap.parse_args()
    check(args.report,args.limb_roll)
    if args.publish_local:promote()

