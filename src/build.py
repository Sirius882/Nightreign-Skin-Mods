"""Build the local NRChimi Lily pack, check each exported mesh and prepare the preview."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[1]
TEMP=ROOT/'temp'
TEMP.mkdir(exist_ok=True)
os.chdir(ROOT)
os.environ.update(TEMP=str(TEMP),TMP=str(TEMP),DOTNET_CLI_HOME=str(TEMP/'dotnet'),
                  DOTNET_NOLOGO='1',DOTNET_CLI_TELEMETRY_OPTOUT='1',
                  DOTNET_DbgEnableMiniDump='0',COMPlus_DbgEnableMiniDump='0',
                  DOTNET_DbgMiniDumpName=str(TEMP/'parts_crash.dmp'))
import argparse,subprocess,hashlib,json,shutil
from pmx import read_pmx
from rig import prepare
from maps import build_maps
from decode import unpack
from preview import sheet
from pose_check import test

def build():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=Path,default=Path.home()/'Downloads/莉莉/莉莉1.05.pmx')
    parser.add_argument('--reference',type=Path,default=Path(r'E:\NRChimi\Launcher\App\Data\Mods\d1874da9dbf5d910c45c906665239c00\payload\mod\parts'))
    parser.add_argument('--smithbox',type=Path,default=Path(r'F:\smithboxCLI\.cache\build\bin\Smithbox.Cli\debug-win_win-x64'))
    parser.add_argument('--dotnet',type=Path,default=Path(r'F:\smithboxCLI\.cache\sdk\dotnet10\dotnet.exe'))
    args=parser.parse_args()
    target=ROOT/'dist/莉莉/parts'
    dotnet=args.dotnet
    src=TEMP/'geo'
    maps=TEMP/'plainmaps'
    out=TEMP/'export/parts'
    decoded=TEMP/'verify'
    cli=TEMP/'dotnetbuild/bin/Parts/debug/Parts.dll'
    def run(*args):
        subprocess.run([str(dotnet),*map(str,args)],check=True)
    run('build','src/Parts','--artifacts-path',TEMP/'dotnetbuild','-v:q','-p:SmithRoot='+str(args.smithbox))
    run(cli,'rig',args.reference,TEMP/'ref')
    model=read_pmx(args.model)
    sections=prepare(model,src,TEMP/'ref')
    build_maps(model,maps)
    run(cli,'pack',args.reference,src,maps,out)
    run(cli,'verify',out,decoded)
    total=unpack(decoded,src)
    assert total==sum(s["Faces"] for s in sections)
    target.mkdir(exist_ok=True,parents=True)
    sheet(decoded,ROOT/'dist/Lily-preview.png',pattern='*_5050.npz',height=1600,ss=2)
    test(decoded,TEMP/'ref/base.json',ROOT/'dist/Lily-poses.png')
    for p in out.glob('*_5050.partsbnd.dcx'):
        shutil.copy2(p,target/p.name)
    report={'model':model.name,'credit':'鸣潮 / 1010浣','source':str(args.model),
            'reference':str(args.reference),'triangles':total,'sections':sections,
            'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(target.glob('*.dcx'))}}
    (ROOT/'dist/build.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    build()


