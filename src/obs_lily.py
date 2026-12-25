"""Build an isolated, silent OBS display capture for the foreground game."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path
import uuid

ROOT = Path(__file__).resolve().parents[1]
TEMP = ROOT/'temp'
OBS = TEMP/'obs-lily'
SIGNALS = TEMP/'obs-signals'
CAPTURES = TEMP/'lily-recordings'
CONFIG = OBS/'config'/'obs-studio'
EXE = OBS/'bin/64bit/obs64.exe'
AHK = Path(r'C:\Program Files\AutoHotkey\v2\AutoHotkey64.exe')


def write(path, data):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(data, encoding='utf-8')


def prepare(pid):
    prior = Path(r'C:\Program Files\obs-studio')
    window = subprocess.check_output([str(AHK), '/ErrorStdOut', str(ROOT/'src/roundtable.ahk'), str(pid), 'probe'],
                                     encoding='utf8',timeout=8).strip()
    if window != 'ELDEN RING NIGHTREIGN:ELDEN RING NIGHTREIGN:nightreign.exe':
        raise ValueError('Unexpected game window')
    for name in ('bin','core','data'):
        if not (OBS/name).exists():
            shutil.copytree(prior/name,OBS/name)
    SIGNALS.mkdir(parents=True,exist_ok=True)
    CAPTURES.mkdir(parents=True,exist_ok=True)
    script = SIGNALS/'record_lily.lua'
    shutil.copyfile(ROOT/'src'/script.name,script)
    for name in ('request','ready','failed','started','stopped','size'):
        (SIGNALS/name).unlink(missing_ok=True)
    version = 553648131
    write(CONFIG/'global.ini',f"""[General]
LastVersion={version}
EnableAutoUpdates=false
Language=zh-CN
[Video]
Renderer=Direct3D 11
""")
    write(CONFIG/'user.ini',"""[General]
FirstRun=true
[Basic]
Profile=Lily
ProfileDir=Lily
SceneCollection=Lily
SceneCollectionFile=Lily.json
ConfigOnNewProfile=false
[BasicWindow]
PreviewEnabled=true
RecordWhenStreaming=false
SysTrayMinimizeToTray=false
SysTrayWhenStarted=false
WarnBeforeStoppingRecord=false
""")
    write(CONFIG/'basic/profiles/Lily/basic.ini',f"""[General]
Name=Lily
[Output]
Mode=Simple
FilenameFormatting=Lily-%CCYY-%MM-%DD-%hh-%mm-%ss
[SimpleOutput]
FilePath={CAPTURES.as_posix()}
RecFormat2=mkv
RecEncoder=amd
RecQuality=HQ
[Video]
BaseCX=2560
BaseCY=1440
OutputCX=2560
OutputCY=1440
FPSType=0
FPSCommon=60
ColorFormat=NV12
ColorSpace=709
ColorRange=Partial
[Audio]
SampleRate=48000
ChannelSetup=Stereo
""")
    def source(name,id,settings):
        return dict(prev_ver=version,name=name,uuid=str(uuid.uuid4()),id=id,versioned_id=id,settings=settings,
                    enabled=True,muted=True,mixers=0,hotkeys={},private_settings={})
    # Resolve the live PnP instance. An old connector ID can yield a 0x0 source.
    selector = ("Get-CimInstance -Namespace root\\wmi -ClassName WmiMonitorID | "
                "Where-Object { $_.Active -and $_.InstanceName -like 'DISPLAY\\RMG0A8D\\*' } | "
                "Select-Object -ExpandProperty InstanceName")
    instance, = subprocess.check_output(
        ['powershell.exe','-NoProfile','-Command',selector],timeout=12,encoding='ascii').strip().splitlines()
    monitor_id = '\\\\?\\' + instance.rsplit('_',1)[0].replace('\\','#')+'#{e6f07b5f-ee97-4a90-b076-33f57bf4eaa7}'
    monitor=dict(capture_cursor=False, force_sdr=True, method=1,monitor_id=monitor_id)
    capture = source('LilyDisplay','monitor_capture',monitor)
    item = dict(name=capture['name'],source_uuid=capture['uuid'],id=1,visible=True,locked=True,rot=0,
                align=5,pos=dict(x=0,y=0),scale=dict(x=1,y=1),bounds_type=2,bounds_align=0,
                bounds=dict(x=2560,y=1440),scale_filter='lanczos')
    scene = source('Lily','scene',dict(id_counter=2,items=[item]))
    collection = dict(name='Lily',version=1,current_scene='Lily',current_program_scene='Lily',
                      scene_order=[dict(name='Lily')],sources=[capture,scene],groups=[],
                      modules={'scripts-tool':[{'path':script.as_posix(),'settings':{}}],
                               'output-timer':dict(autoStartRecordTimer=True,recordTimerHours=0,
                                                   recordTimerMinutes=0,recordTimerSeconds=26)})
    write(CONFIG/'basic/scenes/Lily.json',json.dumps(collection,indent=2))
    print(EXE,window,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pid',type=int)
    prepare(parser.parse_args().pid)

