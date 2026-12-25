"""Measure idle fabric, hair or braid movement in a fixed game-window crop.

Supply a JSON array of {clip, regions, pairs} objects. Each clip is a filename
relative to the JSON. Regions are x0,y0,x1,y1 in the first frame. Pairs name
the moving region followed by its animated attachment. Include a static patch
of the environment as a control. Measurements are in image pixels only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

def measure(v):
    valid=np.isfinite(v).all(1)
    diff=np.linalg.norm(np.diff(v,axis=0),axis=1)
    if valid.mean()<.9 or not np.isfinite(diff).any():
        raise ValueError('Insufficient continuously tracked samples')
    extent=np.ptp(np.percentile(v[valid],[5,95],axis=0),axis=0)
    return dict(p05_p95_span=round(float(np.linalg.norm(extent)),3),
                p99_step=round(float(np.nanpercentile(diff,99)),3),frames=int(valid.sum()))

def track(path,regions,pairs):
    video=cv2.VideoCapture(str(path))
    try:
        ok,frame=video.read()
        if not ok:raise ValueError('Could not read '+str(path))
        h,w=frame.shape[:2]
        reference=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        points,windows=[],{}
        index=0
        for key,(x0,y0,x1,y1) in regions.items():
            if not (0<=x0<x1<=w and 0<=y0<y1<=h):raise ValueError(key+' is outside image')
            mask=np.zeros((h,w),np.uint8)
            mask[y0:y1,x0:x1]=255
            p=cv2.goodFeaturesToTrack(reference,32,.009,3,mask=mask,blockSize=4)
            if p is None:raise ValueError(key+' has no corners')
            points.append(p)
            windows[key]=slice(index,index+len(p))
            index+=len(p)
        features=np.concatenate(points)
        positions,flags,times=[],[],[]
        args=dict(winSize=(19,19),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,18,.01))
        while ok:
            times.append(video.get(cv2.CAP_PROP_POS_MSEC))
            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            p,valid,error=cv2.calcOpticalFlowPyrLK(reference,gray,features,None,**args)
            check,reverse,_=cv2.calcOpticalFlowPyrLK(gray,reference,p,None,**args)
            error_back=np.linalg.norm((check-features)[:,0,:],axis=1)
            flags.append((valid[:,0]==1)&(reverse[:,0]==1)&(error_back<1.2)&(error[:,0]<23))
            positions.append((p-features)[:,0,:])
            ok,frame=video.read()
    finally:
        video.release()
    tracks,counts={},{}
    good=np.array(flags)
    data=np.array(positions)
    for key,sel in windows.items():
        stable=good[:,sel].mean(0)>.91
        counts[key]=int(stable.sum())
        if counts[key]<3:continue
        displacement=data[:,sel][:,stable]
        valid=good[:,sel][:,stable]
        tracks[key]=np.array([np.median(r[m],axis=0) if m.any() else [np.nan,np.nan]
                              for r,m in zip(displacement,valid)])
    excluded=[k for k,v in counts.items() if v<3]
    if not any(a in tracks and b in tracks for a,b in pairs):
        raise ValueError('No reliable pairs, review the clipping rectangles')
    return dict(name=path.name,excluded_low_support=excluded,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),frames=len(data),
                elapsed_ms=round(times[-1]-times[0],1),size=[w,h],points=counts,boxes=regions,
                regions={k:measure(v) for k,v in tracks.items()},
                relative={a+' minus '+b:measure(tracks[a]-tracks[b]) for a,b in pairs if a in tracks and b in tracks})

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('clips',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    if args.output.suffix.lower()!='.json' or args.output.resolve()==args.clips.resolve():
        ap.error('Specify a separate JSON output path')
    cv2.setNumThreads(3)
    config=json.loads(args.clips.read_text('utf-8-sig'))
    result=[]
    for entry in config:
        report=track(args.clips.parent/entry['clip'],entry['regions'],entry['pairs'])
        print(report['name'],report['frames'],report['relative'],flush=True)
        result.append(report)
    summary=dict(method='Median motion of stable image features relative to an anchor. P05-P95 box diagonal and P99 step in px. Forward and backward Lucas-Kanade from frame 0.',
        limits='Foreground occlusion, changing illumination, perspective and parallax remain. This is not a 3D distance or a direct bone reading.',
        observations=result)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
