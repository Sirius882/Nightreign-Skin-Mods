"""Repeatable 60 Hz test of one Lily build on its own FLVER geometry.

Run dynamic_install.py check first to unpack the matching FLVERs under temp.
Keeps the native runtime check independent. All reports carry the input hash.
"""
import argparse
import hashlib
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from motion_suite import ROOT,read,summarize,evaluate,track,world,length
from motion_stress import fast_track
from panel_check import meshes,measure
from strand_check import extract,measurements
from contact_check import geometry,check,SURFACES
from garment_check import contacts as garment_contacts
from fringe_check import contacts as hair_contacts
from dress_motion import coupled
from dynamic_build import DEST,POSE

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def probe(task):
    source,decoded,mode,mirror=task
    profile=json.loads(read(source))
    ticks=(fast_track if mode=='fast' else track)(profile['target'],world(profile['target']),mirror)
    dress,frames=coupled(profile,mirror,ticks=ticks)
    tr,d,tags,names,end,skin=frames
    if not np.isfinite(skin).all() or not np.allclose(np.linalg.det(skin[:,:,:,:3]),1.,atol=1e-4):
        raise ValueError('Invalid or flipped skin matrix')
    sequence=summarize(frames)
    panels=measure(dict(meshes(profile,decoded)),skin)
    braids,layers=extract(profile,decoded)
    projections=measurements(braids,layers,skin,range(len(skin)))
    strands,body=geometry(profile,decoded,separate_sleeves=True)
    contacts=check((strands,body),skin,range(len(skin)),surfaces=[*SURFACES,'sleeves'])
    garment=garment_contacts(profile,decoded,body,skin)
    fringe=hair_contacts(profile,decoded,skin)
    kinematics={}
    for label in ['Fringe','Hair','Braid','Rear','Veil','Lace','Sleeve','Train','Sash']:
        # Moving torso coordinates. Step statistics exclude initial settling.
        series=tr[45:,np.array(tags)==label]
        step=length(np.diff(series,axis=0))
        accel=length(np.diff(series,n=2,axis=0))
        kinematics[label]=dict(step_p99_mm=round(float(np.quantile(step,.99)*1000),3),
              max_step_mm=round(float(step.max()*1000),3),
              max_step_frame=int(step.max(1).argmax()+46),
              max_second_difference_mm=round(float(accel.max()*1000),3))
    print(mode,mirror,'transverse',contacts,'hem peaks',[(k,v['edge_growth_peak_mm']) for k,v in panels.items() if 'edge_growth_peak_mm' in v],flush=True)
    return dict(test=mode,mirror=mirror,frames=len(skin),chain=sequence,panels=panels,skirt=dress,
                projected=projections,crossings=contacts,steps=kinematics,garment_contacts=garment,fringe_contacts=fringe)

def verify(source,decoded,output,workers):
    from decode import unpack
    h=digest(source)
    # check only unpacks the FLVER .decoded buffers. A clean temp directory
    # must not require a PMX geometry rebuild or arrays from an earlier run.
    model=json.loads(read(source))['name'].rsplit('-',1)[-1]
    files=sorted(decoded.glob('*.decoded'))
    if files:
        if len(files)!=4 or not all(f.stem.endswith(('_5050','_'+model)) for f in files):
            raise ValueError('Expected a single four-part export in '+str(decoded))
        unpack(decoded)
    if len(list(decoded.glob('*.npz')))!=4:
        raise FileNotFoundError('Run dynamic_install.py check to unpack all four parts first.')
    reference=POSE/'Daniya-7840.json'
    baseline=ROOT/'backups/physics-baseline/Lily-7900.json'
    tasks=[(source,decoded,mode,direction)for mode in ('standard','fast')for direction in (1,-1)]
    if workers==1:rows=list(map(probe,tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers)as pool:
            rows=list(pool.map(probe,tasks))
    report=dict(sha256=h,reference_sha256=digest(reference),geometry={f.name:digest(f) for f in files},
        method='Two 720-frame tracks mirrored at 60 Hz. Target speeds 4.65 and 6.85 m/s. Kinematic controls and fitted skirt poses drive the chains in the second pass. '
            'Chain values in mm are P95 of the largest moving-rest offset. Hem values in mm are P95 of per-vertex motion relative to head or forearm. '
            'Transverse tests include mixed seams, arms, sleeves, torso and driven skirt. The first two joints of the sewn train are reported separately. '
            'Short hair is checked on the face and eyes, including a neutral pose. The first weighted bone is reported separately. '
            'Projected gaps use a smaller torso subset, with a 1 mm overlap threshold.',
        limits='Offline sensitivity and geometry only. No native overCloth, air drag, material flex, exact friction, swept or self-contacts. No coplanar contact or root embedded in scalp. '
            'Collar passes over the shoulder. A projection overlap alone is not proof of penetration. Fast idle includes looking around.',
        frames=sum(q['frames']for q in rows),sequences=rows)
    for name,f in [('reference',reference),('baseline',baseline)]:
        if f.is_file():
            p=json.loads(read(f))
            report[name]=[evaluate(p,m) for m in (1,-1)]
    if digest(source)!=h:raise RuntimeError('Candidate changed during test')
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidate',type=Path,default=DEST/'pose-retarget/Lily-7900.json')
    ap.add_argument('--decoded',type=Path,default=ROOT/'temp/dynamic/check7900')
    ap.add_argument('--output',type=Path,default=ROOT/'temp/drape-report.json')
    ap.add_argument('--workers',type=int,choices=range(1,5),default=2)
    args=ap.parse_args()
    if args.output.resolve()==args.candidate.resolve() or args.output.suffix.lower()!='.json':
        ap.error('Choose a separate JSON report')
    report=verify(args.candidate,args.decoded,args.output,args.workers)
    for row in report['sequences']:
        veil_hits=[(part,group,m['spans']) for part,regions in row['garment_contacts'].items()
                   for group,m in regions.items() if group in ('Veil','Lace_870','Lace_909')]
        if veil_hits:
            print(row['test'],row['mirror'],'veil crossings',veil_hits)
        # Judge brief veil brushes from the full motion, without blocking a trial.
        if any(row['crossings'].values()) or any(row['chain']['sides'][k] for k in ('front_cross_frames','rear_cross_frames')):
            raise SystemExit('Review contact frames in '+str(args.output))
    print('Verified',report['sha256'],report['frames'],'frames')

