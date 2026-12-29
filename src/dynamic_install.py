"""Install or remove only Lily's local pose data. The launcher owns the DCX files."""
from dynamic_build import ROOT,DEST,EXPORT,ART,WORK,POSE,PARTS,NATIVE,BASE,run,digest,SMITH
from datetime import datetime
from verify_install import require
from lily_face import EXPRESSIONS
from lighting import verify_materials
import argparse, os, hashlib, struct, json, tomllib, tempfile, base64
import numpy as np
U=NATIVE.parents[1]/'Skins/_user'
A=DEST/'pose-retarget'
CFG='config.toml'
FACE='expressions/faces.tsv'
BIN='expressions/lily-morph.bin'
BACK=ROOT/'backups'
def load(path):
    return json.loads(path.read_text('utf-8-sig'))
def reading(path):
    return path.read_bytes() if path.exists() else None
def sha(b):
    return hashlib.sha256(b).hexdigest() if b is not None else None
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf8')
def check_files():
    build=load(DEST/'build.json')
    n=build['model']
    require(7900<=n<=7909,'Invalid custom model')
    index=load(U/'user-skins.json')
    # The launcher uses the chosen folder's name, which is also editable.
    # Identity is checked below by slot, all four payloads and bone order.
    candidates=[s for s in index['skins'] if s['model']==n and s['source']==5050]
    require(len(candidates)==1, f'Expected one imported 5050 set in slot {n}')
    skin=candidates[0]
    parts=['bd','hd','am','lg']
    require(n==7900+skin['slot'] and sorted(parts)==sorted(skin['parts']),'Slot changed')
    expected={f'{k}_m_{n}{l}.partsbnd.dcx' for k in parts for l in ('','_l')}
    require({f['name'] for f in skin['files']}==expected,'Unexpected installed list')
    installed=U/'content/parts'
    def matches(path,row):
        require(path.stat().st_size==row['length'] and digest(path)==row['sha256'].lower(),str(path))
    for row in skin['files']:matches(installed/row['name'],row)
    for k in parts:
        fn=f'{k}_m_5050.partsbnd.dcx'
        require(digest(EXPORT/fn)==build['sha256'][fn],fn)
        require(digest(installed/f'{k}_m_{n}.partsbnd.dcx')==digest(installed/f'{k}_m_{n}_l.partsbnd.dcx'),k)
    mtd_map={}
    if build.get('materials'):
        mat_dir=EXPORT.parent/'material'
        require(len(build['materials'])<=64,'Too many custom materials')
        installed_mats=skin.get('materials',[])
        require(len(installed_mats)==len(build['materials']),'Installed material count mismatch')
        require(skin.get('glow') is True,'Expected glow=true in user-skins.json')
        by_sha={row['sha256'].lower():row for row in installed_mats}
        for fn,expected_sha in build['materials'].items():
            mp=mat_dir/fn
            require(mp.is_file() and mp.stat().st_size<=1024*1024 and 6<=len(mp.stem)<=96 and digest(mp)==expected_sha,str(mp))
            row=by_sha.get(expected_sha.lower())
            require(row is not None and row.get('shader')=='C[AMSN]_Glow',f'Missing registered material for {fn}')
            im=U/'materials'/f"{row['key']}.matbin"
            require(im.is_file() and im.stat().st_size<=1024*1024 and digest(im)==expected_sha,str(im))
            mtd_map[mp.stem+'.matxml']=row['key']+'.matxml'
    skin_json=EXPORT.parent/'skin.json'
    if skin_json.is_file():
        meta=load(skin_json)
        require(len(meta.get('name',''))<=40,'skin.json name exceeds 40 chars')
        part_info=skin.get('partInfo',{})
        for k,v in meta.get('parts',{}).items():
            require(k in parts and len(v.get('name',''))<=16,f'Invalid skin.json part: {k}')
            require(not (k=='bd' and v.get('removable')),'bd cannot be removable')
            require(part_info.get(k,{}).get('name')==v.get('name'),f'partInfo mismatch for {k}')
            if v.get('removable') is True:
                require(part_info.get(k,{}).get('hide') is True,f'partInfo hide mismatch for {k}')
        if build.get('skinJson'):
            require(digest(skin_json)==build['skinJson'],'skin.json hash mismatch')
    daniya=U.parent/'daniya'
    for row in load(daniya/'skin.json')['files']:matches(daniya/row['path'],row)
    run('build',ROOT/'src/Parts','--artifacts-path',ART,'-v:q')
    pre,post=WORK/'check5050',WORK/f'check{n}'
    run(PARTS,'verify-dynamic',EXPORT,pre,5050)
    if mtd_map and build.get('lighting'):
        light=build['lighting']
        hair_src=next(iter(light.get('overrides',{}).values()),light['material'])
        run(PARTS,'verify-dynamic',installed,post,n,mtd_map[light['material']],mtd_map[hair_src])
    else:
        run(PARTS,'verify-dynamic',installed,post,n)
    if build.get('lighting'):
        verify_materials(pre,5050,build['lighting'])
        verify_materials(post,n,build['lighting'],mtd_map or None)
    pf=f'Lily-{n}.json'
    profile=load(A/pf)
    ids=[1720001+n-7900+100*i for i in range(10)]
    require(profile['name']==pf[:-5] and profile['skinIds']==ids and profile['source']==load(POSE/'Daniya-7840.json')['source'],'Rig or ID mismatch')
    bones=profile['target']
    lookup={b['name']:b for b in bones}
    hashes={}
    for i,k in enumerate(parts):
        x,y=f'{k}_m_5050',f'{k}_m_{n}'
        one,two=load(pre/(x+'.hashes.json')),load(post/(y+'.hashes.json'))
        meta=load(post/(y+'.anibnd.json'))
        require(two['400'] and meta['normalizedHash']==one['400'],'Animation path normalization failed')
        two['400']=meta['normalizedHash']
        if mtd_map:
            require({id_k:v for id_k,v in one.items() if id_k!='200'}=={id_k:v for id_k,v in two.items() if id_k!='200'}
                    and digest(pre/(x+'.decoded'))==digest(post/(y+'.decoded'))
                    and digest(pre/(x+'.skeleton.hkx'))==digest(post/(y+'.skeleton.hkx')),k+' content mismatch')
        else:
            require(one==two and digest(pre/(x+'.skeleton.hkx'))==digest(post/(y+'.skeleton.hkx')),k+' content mismatch')
        hashes[k]=dict(entries=two,anibnd=meta)
        order=load(post/(y+'.order.json'))
        require(order==profile['partBoneOrders'][i] and len(order)==len(set(order))==len(bones),'Bone order mismatch')
        pp=[lookup[b]['parent'] for b in order]
        require(profile['partBoneParents'][i]==[order.index(bones[j]['name']) if j>=0 else -1 for j in pp],'Bone parent mismatch')
    binary=(A/BIN).read_bytes()
    require(binary[:8]==b'NRMORPH2' and list(struct.unpack_from('<10i',binary,144))==ids,'Expression IDs mismatch')
    require(struct.unpack_from('<10i',binary,184)==(12,6663,0,6,-1,30,1188,6663,6,-1),
            'Unexpected face and eye vertex streams')
    rows=(A/'expressions/lily-faces.tsv').read_text('utf-8-sig').splitlines()
    require(len(set(x.split('\t')[1] for x in rows))==len(rows)==27 and
            {name.split('*')[0] for x in rows for name in x.split('\t')[2:]}==set(EXPRESSIONS),'Expression set incomplete')
    phy=profile['secondaryMotion']
    havok_mode=build.get('physicsEngine')=='havok-cloth-hk2018-bone-driven'
    if havok_mode:
        require(len(phy.get('chains',[]))==0 and len(phy.get('cloth',[]))==0
                and len(phy.get('colliders',[]))==0 and len(phy.get('slackLinks',[]))==0,
                'SponsorPose secondaryMotion must be empty in Havok Cloth mode to avoid double-driving')
        for k in parts:
            require((post/f'{k}_m_{n}_c.hkx').is_file() and (post/f'{k}_m_{n}_c.hkx').stat().st_size>65536,
                    f'Missing real Havok Cloth HKX for {k}')
        regulation=digest(BASE.parent/'regulation.bin')
        run(PARTS,'slots',BASE.parent/'regulation.bin',SMITH/'Assets/PARAM/NR/Defs',WORK/'slots.json')
        table=load(WORK/'slots.json')
        require(all(table.get(str(1720001+100*h+s))==[7900+s]*4 for h in range(10) for s in range(10)),
                'A CharaInitParam custom slot no longer matches its four protector models')
        require(all(table.get(str(1710080+100*h))==[7840]*4 for h in range(10)), 'Reference costume ID changed')
        r=dict(model=n,skinIds=ids,physicsEngine=build['physicsEngine'],heroTableMatchesCheckedVersion=True,
               verifiedCustomPartMappings=400,regulationSHA256=regulation,installed=skin,
               verifiedPayloadsAfterRenaming=hashes,expressions=list(EXPRESSIONS),situations=len(rows),
               chainCount=0,alignedConeLinks=0,cloth=build['cloth'],referenceFilesMatch=True,
               shared='share_all 1' in (NATIVE/'WardrobePanel/WardrobePanel/selections.txt').read_text('utf-8-sig').splitlines())
        selections=(NATIVE/'WardrobePanel/WardrobePanel/selections.txt').read_text('utf-8-sig').splitlines()
        r['sharedModel']=next((int(l.split()[2]) for l in selections if l.startswith('10 ')),None)
        if mtd_map:r['installedMaterials']=mtd_map
        r['lighting']=build.get('lighting')
        return pf,r
    c=phy['cloth'][0]
    head=struct.unpack_from('<4s8I',base64.b64decode(c['asset'],validate=True))
    require(head[:3]==(b'NROC',2,len(bones)) and head[4:8]==(480,880,40,100),'Cloth counts')
    from veil_cloth import active,view,PREFIX
    surface=active(profile)
    require(surface==('veil' in build['cloth']) and len(phy['cloth'])==1+int(surface),'Cloth layer mismatch')
    require(len(phy['chains'])==build['chains'] and not any('Skirt_' in x['name'] for x in phy['chains']),'Chain conflict')
    if surface:
        from cloth_check import decode
        shell=phy['cloth'][1]
        require(shell['name']=='lily-veil' and shell['overCloth']['cloth']==c['name'],'Wrong cloth order')
        bindings={}
        info=decode(view(profile),binding_data=bindings)[0]
        require([info[k] for k in ('vertices','faces','pins','bindings')]==[297,480,13,84],'Veil counts')
        driven_veil={bones[i]['name'] for i in bindings['bone_ids']}
        require(driven_veil=={b['name']for b in bones if b['name'].startswith(PREFIX)},'Missing veil binding')
        require(all(lookup[b]['parent']==next(i for i,n in enumerate(bones) if n['name']=='Spine2')
                    for b in driven_veil),'Serial veil parents')
    colliders={x['name']:x for x in phy['colliders']}
    require(len(colliders)==len(phy['colliders'])==build['colliders'],'Duplicate or missing collider')
    for chain in phy['chains']:
        require(set(chain['colliders'])<=colliders.keys(),'Missing collider on '+chain['name'])
        if 'restDrape' in chain:
            drape=chain['restDrape']
            weights=np.asarray(drape['weights'],float)
            require(len(weights)==len(chain['nodes'])==len(drape['bindRotationOffsets']),'Drape length mismatch')
            require(np.all((weights>=0)&(weights<=1)) and np.all(np.diff(weights)>=0)
                    and 0<=drape['gravityAlignment']<=1,'Invalid restDrape weights/alignment on '+chain['name'])
        require(chain.get('overCloth',{}).get('cloth',c['name'])==c['name'],'Unknown cloth')
        require(not ('overCloth' in chain and (chain.get('fixedStepContact') or 'verticalInertia' in chain)),
                'Use the tested contact path for '+chain['name'])
    links=[node for chain in phy['chains'] if chain['limitType']==1 for node in chain['nodes']]
    if 'slackLinks' in phy:
        import copy
        from drape import weave
        ref=copy.deepcopy(phy)
        require(weave(ref)==(60 if surface else 124) and ref['slackLinks']==phy['slackLinks'],'Detached or misordered cloth strips')
    driven={b['name'] for b in bones[150:] if b['name'].startswith('Lily_') and not b['name'].startswith('Lily_Skirt_')}
    require(len(driven)==303,'Unexpected total physics bone count')
    if surface:driven-=driven_veil
    require(len(links)==len(driven)==build['chainNodes'] and {node['bone'] for node in links}==driven,'Missing or duplicate cone links')
    axes=np.array([n['limitAxisY'] for n in links])
    directions=np.array([n['vector'] for n in links])
    require(np.allclose(axes,directions/np.linalg.norm(directions,axis=1,keepdims=True),atol=1e-6),
            'Rest cone does not match link direction')
    regulation=digest(BASE.parent/'regulation.bin')
    run(PARTS,'slots',BASE.parent/'regulation.bin',SMITH/'Assets/PARAM/NR/Defs',WORK/'slots.json')
    table=load(WORK/'slots.json')
    require(all(table.get(str(1720001+100*h+s))==[7900+s]*4 for h in range(10) for s in range(10)),
            'A CharaInitParam custom slot no longer matches its four protector models')
    require(all(table.get(str(1710080+100*h))==[7840]*4 for h in range(10)), 'Reference costume ID changed')
    r=dict(model=n,skinIds=ids,heroTableMatchesCheckedVersion=True,verifiedCustomPartMappings=400,
           regulationSHA256=regulation,installed=skin,verifiedPayloadsAfterRenaming=hashes,
           expressions=list(EXPRESSIONS),situations=len(rows),chainCount=len(phy['chains']),alignedConeLinks=len(links),cloth=build['cloth'],
           referenceFilesMatch=True,shared='share_all 1' in (NATIVE/'WardrobePanel/WardrobePanel/selections.txt').read_text('utf-8-sig').splitlines())
    selections=(NATIVE/'WardrobePanel/WardrobePanel/selections.txt').read_text('utf-8-sig').splitlines()
    r['sharedModel']=next((int(l.split()[2]) for l in selections if l.startswith('10 ')),None)
    if mtd_map:r['installedMaterials']=mtd_map
    r['lighting']=build.get('lighting')
    return pf,r

def put(path,before,after):
    require(not path.is_symlink() and reading(path)==before,'Concurrent change at '+str(path))
    if after is None:
        path.unlink()
    else:
        with tempfile.NamedTemporaryFile(delete=False,dir=WORK) as f:
            f.write(after)
        if before is None:os.rename(f.name,path)
        else:os.replace(f.name,path)

def transaction(before,after):
    changes=[k for k in after if after[k]!=before[k]]
    if not changes:return None
    import subprocess
    status=subprocess.check_output(['tasklist','/FI','IMAGENAME eq nightreign.exe','/FO','CSV','/NH'])
    require(b'nightreign.exe' not in status.lower(),'Exit the game before installing motion')
    backup=BACK/'physics-baseline'
    # Keep one immutable pre-tuning snapshot. Each individual transaction
    # still rolls back to its immediate prior state in memory on failure.
    if not (backup/'manifest.json').exists():
        for k,v in before.items():
            if v is not None:
                path=backup/k
                path.parent.mkdir(exist_ok=True,parents=True)
                path.write_bytes(v)
        save(backup/'manifest.json',{k:sha(v) for k,v in before.items()})
    else:
        for k,expected in load(backup/'manifest.json').items():
            require(sha(reading(backup/k))==expected,'Damaged baseline backup: '+k)
    applied=[]
    try:
        for k in changes:
            put(POSE/k,before[k],after[k])
            applied.append(k)
        require(all(reading(POSE/k)==after[k] for k in after),'Post-write mismatch')
    except BaseException:
        for k in reversed(applied):
            put(POSE/k,after[k],before[k])
        raise
    print('Local backup:',backup)
    return str(backup)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['install','check','remove','plan','update-motion'],default='check',nargs='?')
    args=parser.parse_args()
    delete=args.action=='remove'
    if delete:pf='Lily-'+str(int(load(DEST/'build.json')['model']))+'.json'
    else:pf,report=check_files()
    old={k:reading(POSE/k) for k in (pf,BIN,FACE,CFG)}
    new=old.copy()
    updating=args.action=='update-motion'
    if updating:
        record=load(DEST/'installation.json')
        require(all(old[k] and sha(old[k])==record['installed'].get(k) for k in (pf,BIN)),
                'Previous installation changed. Refusing to overwrite it.')
        before=json.loads(old[pf])
        after=load(A/pf)
        before.pop('secondaryMotion')
        after.pop('secondaryMotion')
        require(before==after,'Only secondary motion may change')
    cfg=tomllib.loads(old[CFG].decode('utf-8-sig'))
    require(cfg['schema']=='EldenNR.PoseRetarget.Config.v1' and cfg['enabled'],'Runtime unavailable')
    files=[x['file'] for x in cfg['profiles']]
    require(len(set(files))==len(files),'Duplicate profile')
    ids=set(load(A/pf)['skinIds'])
    for row in cfg['profiles']:
        f=POSE/row['file']
        if row['file']==pf:continue
        require(digest(f)==row['sha256'].lower(),'Unrelated profile changed '+str(f))
        require(not ids.intersection(load(f)['skinIds']),'Occupied ID in '+str(f))
    for k in [pf,BIN]:
        data=(A/k).read_bytes()
        require((updating and k==pf) or old[k] in (None,data),'Existing file differs, no changes: '+k)
        new[k]=None if delete else data
    data=(A/'lily-profile.toml').read_text('utf-8-sig').encode()
    require(tomllib.loads(data.decode())['profiles']==[{'file':pf,'sha256':digest(A/pf)}],'Invalid manifest')
    block=b'\n'+data
    if updating and pf in files:
        prev=block.replace(digest(A/pf).encode(),sha(old[pf]).encode())
        require(pf in files and old[CFG].count(prev)==1,'Previous motion profile does not match manifest')
        new[CFG]=old[CFG].replace(prev,block,1)
    if pf in files:
        require(new[CFG].count(block)==1,'Profile differs on disk')
        if delete:new[CFG]=old[CFG].replace(block,b'',1)
    elif not delete:
        require(old[CFG].endswith(b'\n'),'Missing config newline')
        new[CFG]+=block
    rows=(A/'expressions/lily-faces.tsv').read_text('utf-8-sig').replace('\n','\r\n').encode()
    found=[line for line in old[FACE].splitlines() if b'lily' in line.split(b'\t')[0].split(b',')]
    if found:
        require(found==rows.splitlines() and old[FACE].count(rows)==1,'Existing face mapping differs')
        if delete:new[FACE]=old[FACE].replace(rows,b'',1)
    elif not delete:
        require(old[FACE].endswith(b'\n'),'Missing TSV newline')
        new[FACE]+=rows
    final=tomllib.loads(new[CFG].decode('utf-8-sig'))
    require((pf in [row['file'] for row in final['profiles']])!=delete,'TOML readback failed')
    diffs=[k for k in new if old[k]!=new[k]]
    if updating:require(set(diffs)<={pf,CFG,FACE} and (FACE not in diffs or not found),'Unexpected change outside Lily motion or missing registration')
    print('Pending:',diffs)
    if args.action=='plan':return
    if delete:
        transaction(old,dict(reversed(list(new.items()))))
        return
    if args.action=='check':require(not diffs,'Profile incomplete. Verify the slot before re-installing.')
    backup=transaction(old,new)
    report.update(verified=datetime.now().astimezone().isoformat(),profileCount=len(final['profiles']),
                  dataFolder=str(POSE),runtimeFiles={k:digest(POSE/k) for k in [*new,'expressions/events.tsv']},
                  scope='Static readback only. Does not verify in-game plugin activation.')
    if backup:
        info=dict(backup=backup,installed=report['runtimeFiles'])
        info['originalBackup']=str(BACK/'physics-baseline')
        save(DEST/'installation.json',info)
    save(DEST/'verification.json',report)
    print('Verified',report['model'],len(report['skinIds']),'heroes,',len(report['expressions']),'expressions, profiles:',report['profileCount'])

if __name__=='__main__':main()
