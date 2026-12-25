"""Side-by-side, silent motion review from two local gameplay recordings.

Pass a JSON edit list of shots. Each side has source, label and start time.
Times are in source seconds. speed=0.5 simply holds each frame for two ticks.
Source images are only cropped and scaled. All type sits outside the picture.
"""
import argparse,hashlib,json,os,subprocess,tempfile
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from build import TEMP

FPS=60
def header(i,shot,n,directory):
    h=Image.new('RGB',(1920,120),'#171620')
    draw=ImageDraw.Draw(h)
    reg='C:/Windows/Fonts/msyh.ttc'
    bold='C:/Windows/Fonts/msyhbd.ttc'
    def label(p,s,pt,ink,weight=0,anchor='lm'):
        font=ImageFont.truetype(bold if weight else reg,pt)
        draw.text(p,s,font=font,anchor=anchor,fill=ink)
    for side,x,palette in [('left',42,'#c1bece'),('right',1001,'#f1c3e2')]:
        draw.rounded_rectangle((x,26,x+5,91),2,fill=palette)
        label((x+23,42),shot[side]['label'],33,'#fcf6fb',1)
        label((x+24,85),shot[side]['hint'],21,palette)
    label((899,40),shot['event'],27,'#eadbf3',1,'rm')
    label((899,83),f'{i+1:02d}  /  {n:02d}',21,'#b7b4c9',0,'rm')
    label((1878,41),'实机原速' if shot['speed']==1 else '半速回放',26,'#faf5ff',1,'rm')
    label((1878,84),'单人圆桌   ·   60 fps',20,'#c6c1d8',0,'rm')
    draw.line((959,23,959,96),fill='#5a536a',width=2)
    draw.line((0,118,959,118),fill='#8e879e',width=2)
    draw.line((960,118,1919,118),fill='#e6afd9',width=2)
    file=directory/f'label{i:02}.png'
    h.save(file)
    return file

def take(shot,i,n,path,directory):
    cmd=['ffmpeg','-v','error','-y']
    filters=[]
    duration=shot['duration']
    speed=shot['speed']
    if speed not in (1,.5):raise ValueError('Use full or half speed')
    ticks=round(duration*FPS)
    for j,side in enumerate(('left','right')):
        k=shot[side]
        source=path.parent/k['source']
        if not source.is_file():raise FileNotFoundError(source)
        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-of','json',
             '-show_entries','stream=width,height:format=duration',str(source)]))
        w,h=[info['streams'][0][a] for a in ('width','height')]
        start=round(k['start']*FPS)/FPS
        if start+duration>float(info['format']['duration'])+.018:raise ValueError('Shot exceeds recording')
        # Seek to the preceding second, then choose samples on a 60 Hz grid.
        lead=int(start)
        cmd+=['-ss',str(lead),'-t',str(duration+start-lead+.3),'-i',str(source)]
        px=int(k.get('size',shot.get('size',h)))
        ox=int(k.get('cx',w//2))-px//2
        oy=int(k.get('cy',h-px//2))-px//2
        if min(ox,oy,w-ox-px,h-oy-px)<0:raise ValueError('Invalid crop')
        f=round((start-lead)*FPS)
        filters.append(f'[{j}:v]fps=60,trim=start_frame={f}:end_frame={f+ticks},'
             f'setpts=(PTS-STARTPTS)/{speed},crop={px}:{px}:{ox}:{oy},scale=960:960:flags=lanczos,'
             'setsar=1,tpad=stop_mode=clone:stop_duration=0.08,fps=60,format=yuv420p'+f'[side{j}]')
    cmd+=['-loop','1','-framerate','60','-i',str(header(i,shot,n,directory))]
    filters+=['[side0][side1]hstack=inputs=2,drawbox=x=959:y=0:w=2:h=ih:color=0x282535:t=fill[comparison]',
              '[2:v]format=yuv420p[title]','[title][comparison]vstack=inputs=2:shortest=1[frame]']
    clip=directory/f'shot{i}.mp4'
    cmd+=['-filter_complex',';'.join(filters),'-map','[frame]','-an','-frames:v',str(round(ticks/speed)),
          '-c:v','libx264','-threads','6','-crf','15','-preset','fast','-pix_fmt','yuv420p',str(clip)]
    subprocess.run(cmd,check=True)
    frames=int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
                  '-show_entries','stream=nb_frames','-of','csv=p=0',str(clip)]))
    if frames!=round(ticks/speed):raise ValueError(f'Output duration mismatch at shot {i}')
    print(i,shot['event'],frames,'frames',flush=True)
    return clip

def make(path,output):
    shots=json.loads(path.read_text('utf-8-sig'))
    if output.suffix!='.mp4' or not shots:raise ValueError('Expected MP4 output and one or more shots')
    TEMP.mkdir(exist_ok=True,parents=True)
    output.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(prefix='review-',dir=TEMP) as d:
        d=Path(d)
        clips=[take(shot,i,len(shots),path,d)for i,shot in enumerate(shots)]
        (d/'clips.txt').write_text(''.join(f"file '{f.name}'\n"for f in clips),encoding='utf8')
        subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',str(d/'clips.txt'),
             '-map','0:v:0','-c','copy','-movflags','+faststart',str(output)],check=True)
    print(output,hashlib.sha256(output.read_bytes()).hexdigest())

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('edits',type=Path)
    a.add_argument('output',type=Path)
    args=a.parse_args()
    make(args.edits,args.output)

