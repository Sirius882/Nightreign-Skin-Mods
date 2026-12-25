"""Stage a three-texture veil update for the existing Lily slot. Never writes the launcher."""
import argparse, json, os, shutil, tempfile
from PIL import Image
from dynamic_build import (MODEL, ROOT, WORK, EXPORT, DEST, ART, PARTS, run, read_pmx,
                           digest, verify_materials, lighting_settings)
from maps import build_maps
from veil_fabric import islands
import numpy as np

PART='am_m_5050.partsbnd.dcx'
STAGE=WORK/'veil-stage'/EXPORT.parent.name/'parts'
TEX=WORK/'veil-maps'
CHECK=WORK/'veil-verify'
OLD=WORK/'veil-before'
MANIFEST=DEST/'build.json'

def load(path):
    return json.loads(path.read_text('utf-8-sig'))

def compare(model,prev,out):
    raw,others=islands(model,(2048,2048))
    stats={}
    for suffix in 'DEN':
        name='Lily_Veil_'+suffix+'.dds'
        assert digest(TEX/name)==digest(out/name)
        with Image.open(prev/name) as a,Image.open(out/name) as b:
            old,new=[np.array(v) for v in (a,b)]
            assert a.size==b.size==(2048,2048) and np.all(new[...,3]==255)
        diff=np.any(old!=new,axis=2)
        shared=int(np.count_nonzero(diff & (others!=0)))
        if shared:raise ValueError('Shared non-veil pixels modified: '+name)
        stats[name]=dict(sha256=digest(out/name),changedOnVeil=int(np.count_nonzero(diff & (raw!=0))),
                         changedOnOtherIslands=shared,mips=12)
        if suffix=='N':
            for img,key in [(old,'from'),(new,'to')]:
                stats[name][key]=np.percentile(img[raw!=0,2],[1,50,99]).tolist()
    return stats

def stage():
    build=load(MANIFEST)
    if len(build['sha256'])!=4:raise ValueError('Expected four source files')
    for k,v in build['sha256'].items():
        if v!=digest(EXPORT/k):raise ValueError('Local export changed: '+k)
    run('build',ROOT/'src/Parts','--artifacts-path',ART,'-v:q')
    run(PARTS,'verify-dynamic',EXPORT,OLD,5050)
    model=read_pmx(MODEL)
    build_maps(model,TEX,dynamic=True,veil_only=True)
    run(PARTS,'veil-maps',EXPORT,TEX,STAGE)
    for k in build['sha256']:
        if k!=PART:shutil.copy2(EXPORT/k,STAGE/k)
    if set(f.name for f in STAGE.iterdir())!=set(build['sha256']):raise ValueError('Unexpected stage contents')
    run(PARTS,'verify-dynamic',STAGE,CHECK,5050)
    verify_materials(CHECK,5050,lighting_settings())
    for src in OLD.iterdir():
        if src.suffix=='.dds' and src.name.startswith('Lily_Veil_'):continue
        if src.name=='am_m_5050.hashes.json':
            old,new=load(src),load(CHECK/src.name)
            for v in (old,new):del v['100']
            if old!=new:raise ValueError('Non-texture am content changed')
        elif src.suffix in ('.dds','.decoded','.hkx','.json') and digest(src)!=digest(CHECK/src.name):
            raise ValueError('Non-veil object changed: '+src.name)
    result=dict(source=build['sha256'][PART],updated=digest(STAGE/PART),lighting=lighting_settings(),
                model=build['model'],textures=compare(model,OLD,CHECK),scope='Alpha1 Head / Veil / Lace, top mip comparison')
    (WORK/'veil-stage.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    return result

def atomic(path,content):
    t=tempfile.NamedTemporaryFile(dir=WORK,delete=False)
    with t:t.write(content)
    os.replace(t.name,path)

def publish(result):
    before=MANIFEST.read_bytes()
    m=load(MANIFEST)
    if (m['sha256'][PART]!=result['source'] or digest(STAGE/PART)!=result['updated']
        or any(digest(EXPORT/k)!=v for k,v in m['sha256'].items())):
        raise ValueError('Concurrent change. Restage.')
    old=(EXPORT/PART).read_bytes()
    m['sha256'][PART]=result['updated']
    m['lighting']=result['lighting']
    try:
        atomic(EXPORT/PART,(STAGE/PART).read_bytes())
        atomic(MANIFEST,json.dumps(m,ensure_ascii=False,indent=2).encode())
        if digest(EXPORT/PART)!=load(MANIFEST)['sha256'][PART]:raise ValueError('Publication mismatch')
    except BaseException:
        atomic(EXPORT/PART,old)
        atomic(MANIFEST,before)
        raise

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish-local',action='store_true',help='Rebuild and update only local dist')
    args=parser.parse_args()
    result=stage()
    print(json.dumps(result['textures']))
    if args.publish_local:publish(result)
    print('Staged',result['updated'],'local export updated' if args.publish_local else 'without publishing')
