"""Pack one original-colour Lily skin and the matching local animation assets."""
from pathlib import Path
from dataclasses import replace
import argparse,hashlib,json,subprocess,shutil
from build import ROOT,TEMP
from pmx import read_pmx
from pmx_extra import read_extra
from maps import build_maps
from lighting import settings as lighting_settings, verify_materials
from matbin import write_lily_materials
from secondary import Physics,write_json,fitted,chain_axes
from cutout import cutout
from morphbin import write_morph
from preview import sheet
from decode import unpack
import rig
import limb_weights
import lily_feet
import skirt
import outline
from fit_lily import fit_body
import numpy as np

WORK=TEMP/'dynamic'
ART=WORK/'artifacts'
GEO=WORK/'geo'
CHECK=WORK/'decoded'
DEST=ROOT/'dist/dynamic'
EXPORT=DEST/'莉莉/parts'
NATIVE=Path(r'E:\NRChimi\Launcher\App\Data\Runtime\Native')
POSE=NATIVE/'SponsorPose/pose-retarget'
BASE=Path(r'E:\NRChimi\Launcher\App\Data\Mods\d1874da9dbf5d910c45c906665239c00\payload\mod\parts')
SDK=Path(r'F:\smithboxCLI\.cache\sdk\dotnet10\dotnet.exe')
if not SDK.is_file():
    SDK=next((p for p in (ROOT/'tools/dotnet10/dotnet.exe',Path(r'D:\Backup\smithboxCLI\.cache\sdk\dotnet10\dotnet.exe'))
              if p.exists()),Path(shutil.which('dotnet') or 'dotnet'))
SMITH=Path(r'F:\smithboxCLI\Smithbox\Smithbox.Release\Output')
MODEL=ROOT/'model_materials/莉莉/莉莉.pmx'
SKIN_META={
    'name':'莉莉',
    'parts':{
        'hd':{'name':'裙装与双袖','removable':False},
        'bd':{'name':'面容发辫与身体'},
        'am':{'name':'头纱裙片与星饰','removable':False},
        'lg':{'name':'短靴','removable':True},
    },
}
PARTS=ART/'bin/Parts/debug/Parts.dll'
HAVOK=ART/'bin/Havok/debug/Havok.dll'

def run(*params):
    if params[0]=='build' and (SMITH/'Andre.SoulsFormats.dll').is_file():
        params=(*params,'-p:SmithRoot='+str(SMITH))
    subprocess.run([str(SDK),*map(str,params)],check=True)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def geometry(model,extra,slot,*,surface=False):
    # Only the shared 150-node game input rig is used from the local runtime.
    # Lily's own pose, geometry, chains, and collision volumes are built here.
    src=json.loads((POSE/'Daniya-7840.json').read_text('utf-8-sig'))['source']
    assert len(src)==150
    base=json.loads((WORK/'ref/base.json').read_text('utf-8-sig'))
    base,target=fit_body(model,base,src)
    _,__,___,markers=fitted(model,base)
    phy=Physics(src,model,extra,base,markers,target)
    if surface:
        import veil_cloth
        veil_cloth.flatten(phy)
    # Split MI_Down1: keep body, arms, hands, thighs, stockings in bd (Down) with repaired
    # calf cuff normals, append thin-instep sheer-stocking 5-toed feet (StockingFoot)
    # directly into bd, and fit the removable boots (lg / Shoes) completely over the feet
    # (lengthened toe-box + exact SDF containment, matching 8722's single-card approach).
    # Both Down and StockingFoot sit after Eye so morph streams [12, 30] stay fixed.
    down_body_tris, boot_tris = lily_feet.split_down_tris(model, 15)
    repaired_norm = lily_feet.repair_calf_ring_normals(model, down_body_tris)
    n_orig = len(model.pos)
    sf_p, sf_n, sf_u, sf_b, sf_w, sf_t, _ = lily_feet.build_stocking_feet(
        model, boot_tris, tex_out_dir=WORK / 'stocking_tex',
    )
    boot_pos, boot_report = lily_feet.fit_boots_over_feet(
        model, boot_tris, sf_p, toe_extend=0.14, margin=0.036,
    )
    print('Boot containment report:', json.dumps(boot_report, ensure_ascii=False))
    footwear = lily_feet.compute_footwear_params(
        sf_p, boot_pos[np.unique(boot_tris.ravel())], model, rig.SCALE,
    )
    print('Computed footwear params:', json.dumps(footwear, ensure_ascii=False))
    aug_model = replace(
        model,
        pos=np.vstack((model.pos, sf_p)),
        norm=np.vstack((repaired_norm, sf_n)),
        uv=np.vstack((model.uv, sf_u)),
        bone_ids=np.vstack((model.bone_ids, sf_b)),
        weights=np.vstack((model.weights, sf_w)),
    )
    points, norm, basew = rig.bind(aug_model, base)
    boot_points, boot_norm, _ = rig.bind(replace(model, pos=boot_pos), base)
    uv_all = aug_model.uv
    groups = []
    for p, a, ms in rig.GROUPS:
        if a == 'Veil':
            groups.append(('am', a, ms))
        elif a == 'Down':
            groups.append(('bd', 'Down', ms))
            groups.append(('bd', 'StockingFoot', ms))
            groups.append(('lg', 'Shoes', ms))
        else:
            groups.append((p, a, ms))
    def faces(atlas, indices):
        if atlas == 'Down':
            return down_body_tris
        if atlas == 'StockingFoot':
            return sf_t + n_orig
        if atlas == 'Shoes':
            return boot_tris
        return np.concatenate([model.tri[m.start:m.start+m.count] for m in [model.materials[i] for i in indices]])
    orders={}
    sections=[]
    for part in ('bd','hd','am','lg'):
        vertices=np.unique(np.concatenate([faces(a,ms).ravel() for k,a,ms in groups if k==part]))
        orig_vertices=vertices[vertices<n_orig]
        order,size=phy.order(np.unique(model.bone_ids[orig_vertices][model.weights[orig_vertices]>0]))
        # Preserve the previous active palette and put fitted leaf bones in
        # its free byte range. Appending after their parents preserves order.
        roll=[]
        if part in ('bd','hd','lg'):
            roll=[name for name in limb_weights.HELPERS if name not in order[:size]]
            order=order[:size]+roll+[name for name in order[size:] if name not in roll]
            assert size+len(roll)<=256 and len(set(order))==len(phy.N)
        orders[part]=order
        print(part,'palette',size+len(roll),'of',len(order))
        for key,atlas,ms in groups:
            if part!=key: continue
            f=faces(atlas,ms)
            verts,inv=np.unique(f.ravel(),return_inverse=True)
            is_orig=verts<n_orig
            w=np.zeros((len(verts),size),np.float32)
            if is_orig.any():
                w[is_orig]=phy.weights(verts[is_orig],basew[:n_orig],order,size)
            if (~is_orig).any():
                w[~is_orig,:56]=basew[verts[~is_orig]]
            if ms[0] in (16,29):
                ids,bary,tri=cutout(uv_all,f,model.materials[ms[0]].texture)
                def sample(v):
                    return np.einsum('ijk,ij->ik',v,bary)
                p=sample(points[ids])
                n=rig.unit(sample(norm[ids]))
                uv=sample(uv_all[ids])
                w=sample(w[np.searchsorted(verts,ids)])
            else:
                tri=inv.reshape(-1,3)
                if atlas == 'Shoes':
                    p,n,uv=boot_points[verts],boot_norm[verts],uv_all[verts]
                else:
                    p,n,uv=points[verts],norm[verts],uv_all[verts]
            tangents=rig.tangent_space(p,n,uv,tri)
            if surface and atlas=='Veil':w=veil_cloth.paint(p,w,order,phy.world)
            bones,weights=rig.quantize(w)
            if (part,atlas) in (('hd','Cloth'),('bd','Down'),('bd','StockingFoot'),('lg','Shoes')):
                # Only re-quantize edited vertices. Preserve ties at unchanged
                # seams and the exact stored weights on physics joints.
                pad=np.zeros((len(w),256),np.float32)
                np.add.at(pad,(np.arange(len(w))[:,None],bones),weights/255.)
                painted=limb_weights.apply(part,atlas,p,pad,order,phy.world)
                changed=np.flatnonzero((painted!=pad).any(1))
                bones[changed],weights[changed]=rig.quantize(painted[changed])
                print(part,atlas,'arm and leg roll',len(changed),'base vertices')
            assert len(p)<65535 and tri.min()>=0 and tri.max()<len(p)
            streams=np.c_[p,n,uv,tangents].astype('<f4')
            assert np.isfinite(streams).all() and int(bones.max())<size+len(roll)
            with (GEO/(atlas+'.mesh')).open('wb') as out:
                np.array([len(p),len(tri)],'<i4').tofile(out)
                streams.tofile(out)
                bones.tofile(out)
                weights.tofile(out)
                tri.astype('<i4').tofile(out)
            sections.append(dict(Part=part,Atlas=atlas,Material=sum(s['Part']==part for s in sections),
                                 Vertices=len(p),Faces=len(tri)))
    # Create ink from PMX winding, then reverse only the visible base faces.
    ink_sections=outline.append(GEO,sections)
    for section in sections:
        with (GEO/(section['Atlas']+'.mesh')).open('r+b') as f:
            size=12*section['Faces']
            f.seek(-size,2)
            idx=np.frombuffer(f.read(size),'<i4').reshape(-1,3)
            f.seek(-size,2)
            f.write(idx[:,[0,2,1]].tobytes())
    sections=ink_sections
    write_json(GEO/'mesh.json',sections)
    write_json(GEO/'skeleton.json',phy.N)
    write_json(GEO/'orders.json',orders)
    profile=phy.profile(orders,slot)
    profile['footwear']=footwear
    write_json(WORK/'profile.json',profile)
    return profile,orders,sections

def runtime(profile,model,extra,slot):
    out=DEST/'pose-retarget'
    (out/'expressions').mkdir(parents=True,exist_ok=True)
    profile['skinIds']=[1720001+slot-7900+i*100 for i in range(10)]
    profile['name']=f'Lily-{slot}'
    pf=out/(profile['name']+'.json')
    write_json(pf,profile)
    stats=write_morph(out/'expressions/lily-morph.bin',model,extra,CHECK,profile['skinIds'])
    print(stats)
    rows=[]
    for line in (POSE/'expressions/faces.tsv').read_text('utf-8-sig').splitlines():
        fields=line.split('\t')
        if 'daniya-white' in fields[0].split(','):
            rows.append('lily\t'+'\t'.join(fields[1:]))
    assert len(rows)==27 and len(set(line.split('\t')[1] for line in rows))==27
    (out/'expressions/lily-faces.tsv').write_text('\n'.join(rows)+'\n',encoding='utf-8')
    (out/'lily-profile.toml').write_text(f'[[profiles]]\nfile = "{pf.name}"\nsha256 = "{digest(pf)}"\n',encoding='utf8')
    return stats

def build():
    global DEST,EXPORT,WORK,CHECK,GEO
    parser=argparse.ArgumentParser()
    parser.add_argument('--slot',type=int,default=7900,choices=range(7900,7910))
    parser.add_argument('--use-maps',type=Path)
    parser.add_argument('--runtime-only',action='store_true')
    parser.add_argument('--geometry-only',action='store_true')
    parser.add_argument('--stage-veil',action='store_true',help='stage a complete two-layer build under temp only')
    parser.add_argument('--havok-cloth',action='store_true',help='build real Havok hk_2018.1.0-r1 pure bone-driven cloth and strip SponsorPose secondaryMotion')
    args=parser.parse_args()
    manifest=DEST/'build.json'
    current=json.loads(manifest.read_text('utf8')) if manifest.exists() else {}
    havok_mode=args.havok_cloth or (not args.stage_veil and current.get('physicsEngine')=='havok-cloth-hk2018-bone-driven')
    # A clean source build must default to the released surface rig even
    # when there is no dist manifest. Respect an existing legacy rig.
    surface=args.stage_veil or not current or 'veil' in current.get('cloth',{}) or havok_mode
    if args.stage_veil:
        if args.runtime_only:parser.error('Staging the veil needs a full skeleton rebuild')
        WORK=WORK/'surface-build'
        GEO=WORK/'geo'
        CHECK=WORK/'decoded'
        DEST=WORK/'dist'
        EXPORT=DEST/'莉莉/parts'
    GEO.mkdir(parents=True,exist_ok=True)
    DEST.mkdir(parents=True,exist_ok=True)
    path=MODEL
    model=read_pmx(path)
    extra=read_extra(path)
    if not args.runtime_only:
        for project in ['Parts','Havok']:
            run('build',ROOT/'src'/project,'--artifacts-path',ART,'-v:q')
        run(PARTS,'rig',BASE,WORK/'ref')
        profile,orders,sections=geometry(model,extra,args.slot,surface=surface)
        if args.geometry_only:return
        if havok_mode:
            import havok_cloth
            _,cloth_summary=havok_cloth.build_spec(profile['target'],GEO/'cloth-spec.json')
            run(HAVOK,GEO/'skeleton.json',GEO/'hkx','--cloth',GEO/'cloth-spec.json')
        else:
            cloth_summary=None
            run(HAVOK,GEO/'skeleton.json',GEO/'hkx','LilyRegistration','LilyHead')
        maps=args.use_maps
        if not maps:
            maps=WORK/'maps'
            build_maps(model,maps,dynamic=True,stocking_dir=WORK/'stocking_tex')
        out=WORK/'export'
        mat_dir=DEST/'莉莉/material'
        mat_files=write_lily_materials(mat_dir)
        run(PARTS,'dynamic',BASE,GEO,maps,out,5050,mat_dir)
        run(PARTS,'verify-dynamic',out,CHECK,5050)
        verify_materials(CHECK,5050,lighting_settings())
        total=unpack(CHECK,GEO)
        assert total==sum(s['Faces'] for s in sections)
        for part,order in orders.items():
            assert json.loads((CHECK/f'{part}_m_5050.order.json').read_text())==order
        EXPORT.mkdir(parents=True,exist_ok=True)
        for file in out.glob('*_5050.partsbnd.dcx'):
            shutil.copy2(file,EXPORT/file.name)
        skin_json=DEST/'莉莉/skin.json'
        skin_json.write_text(json.dumps(SKIN_META,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        sheet(CHECK,DEST/'Lily-preview.png',pattern='*_5050.npz',height=1600,ss=2)
    else:
        profile=json.loads((WORK/'profile.json').read_text('utf8'))
        sections=json.loads((GEO/'mesh.json').read_text('utf8'))
        # Re-evaluate dynamics from the PMX even when retaining exported meshes.
        # A different skeleton requires a full build and a new export.
        base=json.loads((WORK/'ref/base.json').read_text('utf-8-sig'))
        base,target=fit_body(model,base,profile['source'])
        markers=fitted(model,base)[-1]
        physics=Physics(profile['source'],model,extra,base,markers,target)
        if surface:
            import veil_cloth
            veil_cloth.flatten(physics)
        if physics.N!=profile['target']:
            raise ValueError('Rig changed. Run a full build.')
        profile['secondaryMotion']['chains']=physics.chains
        profile['secondaryMotion']['colliders']=physics.colliders
    # Regenerate the constraints even when reusing a previous geometry export.
    existing_pf=DEST/'pose-retarget'/f'Lily-{args.slot}.json'
    preserved_motion=False
    if not args.runtime_only and existing_pf.is_file():
        old_p=json.loads(existing_pf.read_text('utf8'))
        if old_p.get('target')==profile['target'] and old_p.get('source')==profile['source']:
            profile['secondaryMotion']=old_p['secondaryMotion']
            preserved_motion=True
            print('Preserved existing secondaryMotion verbatim from',existing_pf.name)
    if havok_mode:
        # Real Havok Cloth owns all 400 movable Lily_* bones. Keep SponsorPose strictly
        # for 150->556 pose retargeting and NRMORPH2 expressions (zero double-driving).
        if cloth_summary is None:
            import havok_cloth
            _,cloth_summary=havok_cloth.build_spec(profile['target'],GEO/'cloth-spec.json')
        profile['secondaryMotion']=dict(
            engine='native-physbone-v1',schema='EldenNR.NativePhysBone.v1',
            sourceScale=1.,originJumpContinuity=10.,
            chains=[],colliders=[],constraints=[],cloth=[],slackLinks=[])
        cloth=cloth_summary
    elif not preserved_motion:
        chains=profile['secondaryMotion']['chains']
        for chain in chains:
            if chain['limitType']==1:
                for node in chain['nodes']:
                    node['limitAxisX'],node['limitAxisY']=chain_axes(node['vector'])
        cloth=skirt.attach(profile)
    else:
        cloth=current.get('cloth',{})
        if not cloth:
            cloth=skirt.attach(profile)
    write_json(WORK/'profile.json',profile)
    face=runtime(profile,model,extra,args.slot)
    previous=json.loads((DEST/'build.json').read_text('utf8')) if args.runtime_only else {}
    report=dict(skin=profile['name'],model=args.slot,heroSkinIds=profile['skinIds'],source=5050,
                credit='鸣潮 / 1010浣',meshes=sections,triangles=sum(s['Faces'] for s in sections),
                nodes=len(profile['target']),
                physicsEngine='havok-cloth-hk2018-bone-driven' if havok_mode else 'sponsor-pose-secondary-motion',
                chains=len(profile['secondaryMotion']['chains']),
                chainNodes=sum(len(x['nodes']) for x in profile['secondaryMotion']['chains']),
                colliders=len(profile['secondaryMotion']['colliders']),cloth=cloth,expressions=face,
                sha256={f.name:digest(f) for f in sorted(EXPORT.glob('*_5050.partsbnd.dcx'))})
    mat_dir=DEST/'莉莉/material'
    if mat_dir.is_dir():
        report['materials']={f.name:digest(f) for f in sorted(mat_dir.glob('*.matbin'))}
    skin_json=DEST/'莉莉/skin.json'
    if skin_json.is_file():
        report['skinJson']=digest(skin_json)
    light=previous.get('lighting') if args.runtime_only else lighting_settings()
    if light:report['lighting']=light
    (DEST/'build.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    from face_preview import sheet as face_sheet
    from motion_check import check as motion_check
    from gesture_check import check as gesture_check
    from cloth_check import run as cloth_check
    if args.stage_veil:
        from veil_cloth import view
        from cloth_check import solve
        veil=solve(view(profile))
        (DEST/'Lily-veil-cloth.json').write_text(json.dumps(veil,indent=2),encoding='utf8')
        print('Staged veil',report['cloth']['veil'],digest(WORK/'profile.json'))
        return
    if havok_mode:
        from havok_verify import run_all as verify_havok
        verify_havok(GEO/'cloth-spec.json',GEO/'skeleton.json',DEST/'Lily-havok-cloth.json')
        return
    face_sheet()
    motion_check(WORK/'profile.json',CHECK,GEO/'orders.json',DEST/'Lily-motion.png')
    gesture_check()
    checked=cloth_check(WORK/'profile.json',DEST/'Lily-cloth.json')
    if 'veil' in checked:
        (DEST/'Lily-veil-cloth.json').write_text(json.dumps(checked['veil'],indent=2),encoding='utf8')

if __name__=='__main__':
    build()

