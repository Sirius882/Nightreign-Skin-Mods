"""Compare root, middle and lower-hem timing in external coordinates.

Only an offline change detector. No inference about native collision ordering,
run wind, verticalInertia or drag from the size of these simulated distances.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from motion_suite import track,world,sample,length,ROOT,read

def select(p):
    m=p['secondaryMotion']
    if any(c.get('name')=='lily-veil' for c in m.get('cloth',[])):return p
    keep=('Lily_Lace_','Lily_Veil_','ribbon_Bone_Piao031')
    chains=[c for c in m['chains'] if c['name'].startswith(keep)]
    links=[g for g in m.get('slackLinks',[]) if g['chains'][0].startswith(keep)]
    return dict(p,secondaryMotion=dict(m,chains=chains,slackLinks=links))

def cross(t,v,centre,sign):
    # Last zero crossing closest to the rotation midpoint, with subframe interpolation.
    ix=np.flatnonzero((np.abs(t[:-1]-centre)<.26)&(sign*v[:-1]<=0)&(sign*v[1:]>0))
    if not len(ix):return np.nan
    i=ix[np.argmin(np.abs(t[ix]-centre))]
    return (t[i]-centre-v[i]/(v[i+1]-v[i])/60)*1000

def traces(profile,mirror):
    p=select(profile)
    nodes=p['target']
    ticks=track(nodes,world(nodes),mirror)
    t,speed,path,root,*_=ticks
    trace,offset,tags,names,end,skin=sample(p,mirror,skin_frames=True,ticks=ticks,include_knots=True)
    assert nodes[0]['name']=='Master'
    # Remove camera-independent path translation. Keep world heading intact.
    local=np.einsum('fji,fnj->fni',skin[:,0,:,:3],trace-skin[:,0,None,:,3])
    actual=np.einsum('fij,fnj->fni',root,local)
    goal=np.einsum('fij,fnj->fni',root,local-offset)
    if 'Lace' in tags:
        indices=np.array([[[names.index(f'Lily_Lace_{panel}_{c}_{j:02}') for j in range(7)]
               for c in range(3)] for panel in (870,909)])
    else:
        indices=np.array([[[names.index(f'Bone_Piao03{j}_{s}') for j in range(1,7)]]
                         for s in ('R','L')])
    return t,root,path,actual[:,indices].mean(2),goal[:,indices].mean(2),local[:,indices].mean(2)

def summarize(data):
    t,root,path,actual,goal,local=data
    d=actual-goal
    v=actual.mean(1)
    g=goal.mean(1)
    # The back axis passes the old broadside at the half angle.
    delays=[]
    for a,b,deg in [(4.,4.42,84.),(4.85,5.24,81.)]:
        rad=np.deg2rad(deg)*np.sign(root[265,0,2])
        axis=np.array([np.cos(rad),0.,-np.sin(rad)])
        sign=np.sign(root[265,0,2])*(1 if a==4 else -1)
        centre=(a+b)/2
        ca,ck=v@axis,g@axis
        delays.append([(cross(t,ca[:,j],centre,sign),cross(t,ck[:,j],centre,sign)) for j in (0,3,-1)])
    # World velocity and out-of-plane curvature. Use the upper panel as a
    # reference; a flat translated plank has little chord deflection.
    stride=slice(156,237)
    turn=slice(240,333)
    leap=slice(364,423)
    segment=actual[:,:,-1]-actual[:,:,0]
    middle=actual[:,:,3]-actual[:,:,0]
    curvature=length(np.cross(middle,segment))/length(segment)
    velocity=np.diff(actual[:,:,-1]+path[:,None],axis=0)*60
    acceleration=length(np.diff(velocity,axis=0))*60
    mm=lambda a:round(float(a*1000),2)
    delay=np.array(delays)
    return dict(turn_ms=np.round(delay[:,:,0],1).tolist(),
        delay_from_kinematic_ms=np.round(delay[:,:,0]-delay[:,:,1],1).tolist(),
        start_lag_mm=mm(d[120:160,:,-1,2].mean(1).max()),
        run_depth_range_mm=mm(np.ptp(local[stride,:,-1,2],axis=0).mean()),
        run_bend_mm=mm(np.percentile(curvature[stride],90)),
        turn_bend_mm=mm(np.percentile(curvature[turn],90)),
        turn_tip_max_m_s=round(float(length(velocity[turn]).max()),3),
        turn_tip_max_m_s2=round(float(acceleration[turn].max()),2),
        jump_height_range_mm=mm(np.ptp(d[leap,:,-1,1],axis=0).mean()),
        jump_bend_mm=mm(np.percentile(curvature[leap],90)),
        stop_forward_mm=mm(-d[456:486,:,-1,2].mean(1).min()),
        stop_bend_mm=mm(np.percentile(curvature[456:486],90)),
        settled_speed_mm_s=mm(length(velocity[555:600]).mean()))

def report(p):
    return [summarize(traces(p,m)) for m in (1,-1)]

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('profiles',type=Path,nargs='+')
    ap.add_argument('--out',type=Path,default=ROOT/'temp/inertia.json')
    args=ap.parse_args()
    rows=[]
    for f in args.profiles:
        r=report(json.loads(read(f)))
        print(f.stem,r[0])
        rows.append(dict(name=f.stem,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),motions=r))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(dict(method=__doc__,profiles=rows),indent=2,allow_nan=False),encoding='utf8')

