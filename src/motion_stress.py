"""Alternate 60 Hz input for testing rapid direction changes and low landings.

No game animation data is needed. The three phases exercise slow head turns,
high-speed changes in direction and a leaping stop with counterrotation.
Use motion_suite for the original reference run.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from motion_suite import ROOT, read, easing, sample, track, world, length
from strand_check import extract,measurements
from panel_check import RANGES, meshes, measure
from dress_motion import coupled

def fast_track(nodes,bind,mirror):
    t=np.arange(720)/60
    def step(a,b):
        return easing((t-a)/b)
    def peak(at,width):
        return np.exp(-((t-at)/width)**2)
    high=step(1.95,.43)*(1-step(7.55,.38))
    yaw=mirror*(161*step(4.0,.34)-179*step(4.66,.34)+95*step(5.26,.31)-77*step(7.18,.39))
    spin=np.gradient(yaw)/16.5
    u=np.clip((t-6.06)/.74,0,1)
    lift=np.sin(np.pi*u)
    crouch=.55*peak(5.987,.076)+peak(6.885,.078)
    v=6.85*high*(1-.75*np.abs(spin))
    p=2*np.pi*1.79*(t-2)+.35
    run=high*(1-lift)
    x=-np.cumsum(v*np.sin(np.deg2rad(yaw)))/60
    z=-np.cumsum(v*np.cos(np.deg2rad(yaw)))/60
    path=np.c_[x,.031*(1-np.cos(2*p))*run+3.7*u*(1-u)-.135*crouch,z]
    look=mirror*(step(.35,.45)-2*step(.90,.52)+step(1.57,.40))
    settle=mirror*(step(8.05,.58)-1.85*step(8.87,.64)+.85*step(9.87,.7))
    tilt=mirror*(peak(.81,.29)-peak(1.65,.35))
    angles={'Spine':(-9*high-12*crouch,run*5*np.sin(p)+9*settle,3*tilt),
            'Spine2':(-7*high-11*crouch,run*10*np.sin(p)+16*spin+10*settle,6*spin),
            'Head':(10*high-6*look+4*crouch,33*look+27*spin-9*run*np.sin(p)+25*settle,6*tilt)}
    for side,s in [('L',1),('R',-1)]:
        phase=s*np.sin(p)
        angles[side+'_UpperArm']=(-42*run*phase-14*high+18*lift,0,s*(-18+42*lift+18*crouch))
        angles[side+'_Forearm']=(9+51*high-32*lift,0,-4*s)
        angles[side+'_Thigh']=(run*(17+38*phase)+(43+22*s*mirror)*lift+31*crouch,0,s*5*lift)
        angles[side+'_Calf']=(-run*(25+26*phase)-48*lift-36*crouch,0,0)
    active=np.array([i for i,n in enumerate(nodes) if n['name'] in angles])
    a=[np.array(np.broadcast_arrays(*angles[nodes[i]['name']],t)[:3]).T for i in active]
    r=Rotation.from_euler('xyz',np.vstack(a),degrees=True).as_matrix().reshape(len(active),len(t),3,3)
    return t,v,path,Rotation.from_euler('y',yaw[:,None],degrees=True).as_matrix(),active,r

def compare(profile,decoded,*,stride=1,fast=True,skirt=True):
    bind=world(profile['target'])
    braids,layers=extract(profile,decoded)
    panels=dict(meshes(profile,decoded))
    for mirror in (1,-1):
        ticks=(fast_track if fast else track)(profile['target'],bind,mirror)
        if skirt:dress,frame_data=coupled(profile,mirror,ticks=ticks)
        else:dress,frame_data=None,sample(profile,mirror,skin_frames=True,ticks=ticks)
        skin=frame_data[-1]
        q=measure(panels,skin)
        b=measurements(braids,layers,skin,range(0,len(skin),stride))
        print(mirror,'gaps in mm',[(name,x['min_skin_gap_mm'],x['min_outfit_gap_mm'],x['skin_overlap_frames'],x['outfit_overlap_frames']) for name,x in b.items()],flush=True)
        print('panel edge peaks',[(k,v['edge_growth_peak_mm'])for k,v in q.items()if k in panels],flush=True)
        if dress:print('skirt',dress['max_edge_growth_mm'],dress['max_residual_overlap_mm'],flush=True)
        yield dict(direction=mirror,braids=b,skirt=dress,panels=q)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidate',type=Path,default=ROOT/'dist/dynamic/pose-retarget/Lily-7900.json')
    ap.add_argument('--decoded',type=Path,default=ROOT/'temp/dynamic/check5050')
    ap.add_argument('--output',type=Path,default=ROOT/'temp/stress.json')
    ap.add_argument('--stride',type=int,default=1)
    ap.add_argument('--skip-skirt',action='store_true')
    args=ap.parse_args()
    if args.stride<1:ap.error('stride must be positive')
    report=dict(sha256=hashlib.sha256(args.candidate.read_bytes()).hexdigest(),stride=args.stride,
        method='Alternate 720 frames per direction at 60 Hz. 6.85 m/s, three rapid turns, running jump, shoulder and head counter-rotation. Idle window includes head turn.',
        limits='Offline test, including weighted braid projection against torso and bodice only. No arm, overCloth correction or self-collision in chain proxy. Not a native runtime measurement.',
        directions=list(compare(json.loads(read(args.candidate)),args.decoded,stride=args.stride,skirt=not args.skip_skirt)))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')

