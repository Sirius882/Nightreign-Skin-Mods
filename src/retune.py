"""Rebuild only Lily's native physics on the verified 556-bone skin.

Candidates stay in temp. No cached PMX, decoded mesh or earlier run required.
"""
import argparse
from secondary import world_matrices
import json
from dynamic_build import (MODEL,DEST,WORK,POSE,read_pmx,read_extra,
    fit_body,fitted,Physics,skirt,write_json,digest)

def load(p):
    return json.loads(p.read_text('utf-8-sig'))

def build(*,surface=None,preview=False):
    manifest=load(DEST/'build.json')
    pf=DEST/'pose-retarget'/(manifest['skin']+'.json')
    profile=load(pf)
    if profile['source']!=load(POSE/'Daniya-7840.json')['source']:
        raise ValueError('Changed runtime input skeleton')
    model=read_pmx(MODEL)
    world=world_matrices(profile['target'])
    base=[dict(Name=n,p=world[n][:3,3].tolist()) for n in profile['partBoneOrders'][0][:56]]
    base,target=fit_body(model,base,profile['source'])
    # A motion-only install may still have the earlier unweighted leaf pivots.
    # Never transfer new roll pivots to a mesh with the old part palettes.
    from limb_weights import HELPERS
    for i,source in enumerate(profile['source']):
        if source['name'] in HELPERS and profile['target'][i]['translation']==source['translation']:
            target[i]['translation']=source['translation']
    markers=fitted(model,base)[-1]
    rig=Physics(profile['source'],model,read_extra(MODEL),base,markers,target)
    import veil_cloth
    if surface is None:surface=veil_cloth.active(profile)
    if surface:veil_cloth.flatten(rig)
    if rig.N!=profile['target']:
        if not preview:raise ValueError('Full geometry rebuild required')
        if [n['name'] for n in rig.N]!=[n['name'] for n in profile['target']]:
            raise ValueError('Skeleton order mismatch')
        orders=dict(zip(('bd','hd','am','lg'),profile['partBoneOrders']))
        profile.update(target=rig.N,partBoneParents=rig.profile(orders,manifest['model'])['partBoneParents'])
    m=profile['secondaryMotion']
    m.update(chains=rig.chains,colliders=rig.colliders)
    cloth=skirt.attach(profile)
    manifest.update(chains=len(m['chains']),chainNodes=sum(len(c['nodes']) for c in m['chains']),
                    colliders=len(m['colliders']),cloth=cloth)
    WORK.mkdir(exist_ok=True,parents=True)
    out=WORK/('surface.json' if preview else 'candidate.json')
    write_json(out,profile)
    return out,pf,manifest

def publish(out,pf,manifest):
    candidate=load(out)
    prior=load(pf)
    for data in [candidate,prior]:data.pop('secondaryMotion')
    if candidate!=prior: raise ValueError('Profile changed during build')
    pf.write_bytes(out.read_bytes())
    (pf.parent/'lily-profile.toml').write_text(f'[[profiles]]\nfile = "{pf.name}"\nsha256 = "{digest(pf)}"\n',encoding='utf-8')
    (DEST/'build.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--publish-local',action='store_true',help='update dist only after checks')
    ap.add_argument('--surface-preview',action='store_true',help='reparent the veil for offline tests only')
    args=ap.parse_args()
    if args.publish_local and args.surface_preview:ap.error('A surface preview may not replace the current skeleton')
    out,pf,manifest=build(surface=True if args.surface_preview else None,preview=args.surface_preview)
    print(out,digest(out))
    if args.publish_local:
        from motion_check import solve
        from cloth_check import solve as test_cloth
        p=load(out)
        metrics=solve(p)[3]
        cloth=test_cloth(p)
        assert metrics['max_length_error_mm']<.01 and metrics['last_10_frames_drift_mm']<2
        assert cloth['max_pin_error_mm']<.01 and cloth['last_10_frames_drift_mm']<2
        if 'veil' in manifest['cloth']:
            from veil_cloth import view
            veil=test_cloth(view(p))
            assert veil['max_pin_error_mm']<.01 and veil['last_10_frames_drift_mm']<2
        publish(out,pf,manifest)
        print('Local profile updated. Runtime unchanged.')
