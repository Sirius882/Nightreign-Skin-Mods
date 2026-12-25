"""Verify a launcher-managed installation without changing any launcher file."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from subprocess import run
from build import ROOT, TEMP

def read(path):
    return path.read_text(encoding="utf-8-sig")

def require(ok, message):
    if not ok:
        raise ValueError(message)

def verify():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skins",type=Path,default=Path(r"E:\NRChimi\Launcher\App\Data\Skins"))
    parser.add_argument("--dotnet",type=Path,default=Path(r"F:\smithboxCLI\.cache\sdk\dotnet10\dotnet.exe"))
    parser.add_argument("--smithbox",type=Path,default=Path(r"F:\smithboxCLI\.cache\build\bin\Smithbox.Cli\debug-win_win-x64"))
    parser.add_argument("--name",default="莉莉")
    args=parser.parse_args()
    original=ROOT/"dist/莉莉/parts"
    dist=json.loads(read(ROOT/"dist/build.json"))
    user=args.skins/"_user"
    installed=user/"content/parts"
    index=json.loads(read(user/"user-skins.json"))
    skin,=[s for s in index["skins"] if s["name"]==args.name and s["source"]==5050]
    slot=int(skin["model"])
    parts=("hd","bd","am","lg")
    require(sorted(skin["parts"])==sorted(parts),"Incomplete skin")
    def check(path,expected,length=None):
        if length is not None:
            require(path.stat().st_size==length,f"Length mismatch {path}")
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        require(actual==expected.lower(),f"SHA-256 mismatch {path}")
        return actual
    source={p:check(original/p,h) for p,h in dist["sha256"].items()}
    require(set(source)=={f"{p}_m_5050.partsbnd.dcx" for p in parts},"Unexpected source files")
    hashes={f["name"]:check(installed/f["name"],f["sha256"],f["length"]) for f in skin["files"]}
    for p in parts:
        stem=f"{p}_m_{slot}"
        require(hashes[stem+".partsbnd.dcx"]==hashes[stem+"_l.partsbnd.dcx"],f"LOD differs for {stem}")
    artifacts=TEMP/"dotnetbuild"
    run([args.dotnet,"build",ROOT/"src/Parts","--artifacts-path",artifacts,"-v:q","-p:SmithRoot="+str(args.smithbox)],check=True)
    cli=artifacts/"bin/Parts/debug/Parts.dll"
    scratch=TEMP/"check"
    def payload(folder,model):
        out=scratch/str(model)
        run([args.dotnet,cli,"verify",folder,out,str(model)],check=True)
        return {p:json.loads(read(out/f"{p}_m_{model}.hashes.json")) for p in parts}
    one=payload(original,5050)
    two=payload(installed,slot)
    for part in parts:
        for id_,name in (("100","TPF"),("200","FLVER")):
            require(one[part][id_]==two[part][id_],f"Different {part} {name} payload")
    report={"verified":datetime.now().astimezone().isoformat(timespec="seconds"),
            "name":skin["name"],"source":5050,"slot":skin["slot"],"model":slot,
            "installedAt":str(installed),"imported":skin["imported"],"triangles":dist["triangles"],
            "buildSha256":source,"installationSha256":hashes,
            "identicalPayloadsSha256":{"100":"TPF","200":"FLVER",**one},
            "gameTested":False}
    (ROOT/"dist/verification.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Matched all 4 FLVER and 4 TPF payloads, {len(hashes)} installation files, model {slot}.")

if __name__=="__main__":
    verify()

