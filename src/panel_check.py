"""Sample the actual FLVER hem in its moving attachment frame.

Tracks the hem relative to the head or forearm, rather than counting an
animated arm swing as fabric motion. Includes transverse drift and edge growth
in the skinned mesh. This is the same offline approximation as motion_suite.
"""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
from motion_suite import sample,ROOT,read,length
from strand_check import deform
from numba import njit

PANELS={'Lace_870':('am','Head'),'Lace_909':('am','Head'),
        'Sleeve_547':('hd','L_Forearm'),'Sleeve_659':('hd','R_Forearm'),
        'Veil_771':('am','Head')}
RANGES={'idle':(60,120),'run':(150,238),'turn':(240,333),'jump':(359,431),'rest':(660,720)}

def meshes(profile,decoded):
    nodes=[n['name'] for n in profile['target']]
    arrays={}
    for panel,(part,parent) in PANELS.items():
        if part not in arrays:
            path=decoded/(part+'_m_5050.npz')
            if not path.exists():path=decoded/(part+'_m_'+profile['name'].split('-')[-1]+'.npz')
            order=json.loads(read(path.with_suffix('.order.json')))
            if order not in profile['partBoneOrders']:raise ValueError('Unrecognized bone order')
            with np.load(path) as m:
                ids=np.array([nodes.index(n) for n in order])[m['bones']]
                weights=m['weights'].astype(float)/255.
                tri=m['tri'][~np.char.startswith(m['mat'],'Lily_Ink')]
                arrays[part]=m['pos'].astype(float),ids,weights,tri
        v,ids,weights,tri=arrays[part]
        mask=np.array([n.startswith('Lily_'+panel+'_') for n in nodes])
        amount=(mask[ids]*weights).sum(1)
        tri=tri[(amount[tri]>.1).any(1)]
        selected,idx=np.unique(tri.ravel(),return_inverse=True)
        t=idx.reshape(-1,3)
        edges=np.unique(np.sort(np.vstack((t[:,:2],t[:,1:],t[:,[0,2]])),axis=1),axis=0)
        # Exclude a few tiny cutout triangles from relative stretch estimates.
        p=v[selected]
        hem=(amount[selected]>.55)&(p[:,1]<=np.quantile(p[amount[selected]>.55,1],.20))
        assert hem.any()
        yield panel,(p,ids[selected],weights[selected],edges,nodes.index(parent),hem)

@njit(cache=True)
def local_positions(poses,p,ids,w,anchor):
    out=np.empty((len(poses),len(p),3))
    for f in range(len(poses)):
        a=poses[f,anchor]
        out[f]=(deform(p,ids,w,poses[f])-a[:,3])@np.ascontiguousarray(a[:,:3])
    return out

def mm(value):
    return round(float(value)*1000.,3)

def measure(data,skin):
    results,paths={},{}
    for label,(p,ids,w,edges,parent,hem) in data.items():
        current=local_positions(skin,p,ids,w,parent)
        a,b=edges.T
        natural=length(p[b]-p[a])
        growth=length(current[:,a]-current[:,b])-natural
        tips=current[:,hem]
        # Averages of physical hem vertices, measured in local anchor space.
        center=tips.mean(1)
        paths[label]=center
        d=length(center-center[75:120].mean(0))
        relative=length(tips-tips[75:120].mean(0))
        steps=length(np.diff(center,axis=0))
        acceleration=length(np.diff(center,n=2,axis=0))
        result=dict(vertices=len(p),hem_vertices=int(hem.sum()),
            edge_growth_p999_mm=mm(np.percentile(growth,99.9)),edge_growth_peak_mm=mm(growth.max()),
            edge_peak_frame=int(growth.max(1).argmax()),max_step_mm=mm(steps[60:].max()),
            max_second_difference_mm=mm(acceleration[60:].max()),
            peak_acceleration_frame=int(acceleration[60:].argmax()+61))
        for state,(i,j) in RANGES.items():
            result[state]=dict(center_p95_mm=mm(np.percentile(d[i:j],95)),
                hem_p95_mm=mm(np.percentile(relative[i:j],95)),
                range_mm=mm(length(np.ptp(center[i:j],axis=0))),
                step_p95_mm=mm(np.percentile(steps[i:j-1],95)))
        results[label]=result
    for a,b in [('Lace_870','Lace_909'),('Sleeve_547','Sleeve_659')]:
        # Common translation is removed before measuring independent movement.
        if a not in paths or b not in paths:continue
        delta=paths[a]-paths[b]
        results[a.split('_')[0]+'_relative_range_mm']={k:mm(length(np.ptp(delta[i:j],axis=0))) for k,(i,j) in RANGES.items()}
    return results

def check(file,decoded):
    profile=json.loads(read(file))
    data=dict(meshes(profile,decoded))
    out=[]
    for mirror in (1,-1):
        skin=sample(profile,mirror,skin_frames=True)[-1]
        out.append(measure(data,skin))
    return dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        method='FLVER skin, 60 Hz offline approximation relative to the animated head or forearm. '
            'Hem = bottom fifth of panel-dominant vertices. The ranges are diagonals of motion bounds.',
        limits='No native plugin, skirt reactions or self-contacts. Edges include seam and cutout vertices. '
            'Relative motion of paired panels also includes changes in their separation during bends.',directions=out)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--decoded',type=Path,default=ROOT/'temp/dynamic/check5050')
    ap.add_argument('--candidate',type=Path,default=ROOT/'dist/dynamic/pose-retarget/Lily-7900.json')
    ap.add_argument('--output',type=Path,default=ROOT/'temp/panels.json')
    args=ap.parse_args()
    result=check(args.candidate,args.decoded)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    for row in result['directions']:
        print('attachment-space p95 mm (idle/run/turn/jump/rest), edge growth p99.9/peak, peak acceleration')
        for name in PANELS:
            q=row[name]
            print(name,*[q[s]['hem_p95_mm'] for s in RANGES],q['edge_growth_p999_mm'],q['edge_growth_peak_mm'],
                  q['max_second_difference_mm'],q['peak_acceleration_frame'])
