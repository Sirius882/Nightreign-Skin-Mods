<#
.SYNOPSIS
Record a game-window-only video of Peach Ice (7901) at Roundtable Hold and optionally run one AHK motion sequence.
.DESCRIPTION
Uses FFmpeg gfxcapture limited strictly to nightreign.exe (no cursor, no desktop, no audio).
Checks solo session + active Peach-7901 SponsorPose actor before running inputs.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][int]$GamePid,
    [Parameter(Mandatory)][ValidateSet('idle','compare','shuttle','dash','runjump','sprint','leap','bounce','jump','stride','walk','turn','front','back','across','east','ready')][string]$Action,
    [Parameter(Mandatory)][string]$OutFile,
    [int]$IdleSeconds = 6,
    [switch]$SkipActorCheck
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$ahkExe = 'C:\Program Files\AutoHotkey\v2\AutoHotkey64.exe'
$ahkScript = Join-Path $projectRoot 'src\roundtable.ahk'
$runtime = 'E:\NRChimi\Launcher\App\Data\Runtime\Native'

function Assert-PeachSession {
    $build = Get-Content -LiteralPath (Join-Path $projectRoot 'dist\peach\build.json') -Encoding UTF8 -Raw | ConvertFrom-Json
    $skins = @($build.heroSkinIds)
    $expectedNodes = [int]$build.chainNodes + [int]$build.cloth.bones
    $games = @(Get-Process -Name nightreign -ErrorAction SilentlyContinue)
    if ($games.Count -ne 1 -or $games[0].Id -ne $GamePid) { throw "Expected single nightreign.exe PID $GamePid" }
    $wardrobe = Join-Path $runtime "WardrobePanel\logs\WardrobePanel-$GamePid.log"
    $pose = Get-Item -LiteralPath (Join-Path $runtime "SponsorPose\NR-PoseRetarget-$GamePid.log")
    $sync = Get-Content -LiteralPath $wardrobe -Tail 200 -Encoding UTF8 | Where-Object { $_ -match '\bSYNC_STATE\b' } | Select-Object -Last 1
    if (!$sync -or $sync -notmatch '(?:^|\s)members=0(?:\s|$)') { throw "Not confirmed solo session (members=0) for PID $GamePid" }
    $local = $actor = $null
    foreach ($line in (Get-Content -LiteralPath $pose.FullName -Tail 200 -Encoding UTF8)) {
        if ($line -match '^(?:\d+\s+)?(START |UNBIND |BIND .*\brole=local\b|SKIN_HOLD .*\breason=parts_detached\b)') {
            $local = $actor = $null
        } elseif ($line -match '^(?:\d+\s+)?ACTOR\s+role=local\s') {
            $local = $line
        } elseif ($line -match '^(?:\d+\s+)?SECONDARY_ACTOR\s') {
            $actor = $line
        }
    }
    if (!$local -or $local -notmatch '\bskin=([0-9]{7})\b' -or [int]$Matches[1] -notin $skins) {
        throw "Latest local actor is not Peach Ice (expected one of $($skins -join ',')); got: $local"
    }
    $skin = $Matches[1]
    if ($local -notmatch '\bowner=([0-9A-F]+)\b') { throw 'Missing local owner.' }
    $owner = $Matches[1]
    if (!$actor -or $actor -notmatch "\bowner=$owner\b" -or $actor -notmatch "\bskin=$skin\b" -or
        $actor -notmatch "\bowned=$expectedNodes\b" -or $actor -notmatch '\bactive_mask=1\b') {
        throw "Latest secondary actor mismatch (expected skin=$skin owned=$expectedNodes); got: $actor"
    }
    Write-Host "OK: solo PID=$GamePid skin=$skin owned=$expectedNodes"
}

if (!$SkipActorCheck) { Assert-PeachSession }
$outDir = Split-Path -Parent $OutFile
if ($outDir) { New-Item -ItemType Directory -Force -Path $outDir | Out-Null }

# Use a fixed duration estimate per action so ffmpeg exits cleanly without cutting motion.
$durMap = @{
    idle = $IdleSeconds; ready = 2; jump = 3; front = 3; back = 3; across = 3; east = 3;
    stride = 5; bounce = 8; dash = 6; sprint = 6; runjump = 7; leap = 7; shuttle = 9;
    compare = 12; walk = 12; turn = 12
}
$dur = $durMap[$Action]

# Check gfxcapture availability (in -f lavfi on newer FFmpeg builds).
$ffArgs = @(
    '-y', '-hide_banner', '-loglevel', 'error',
    '-f', 'lavfi', '-i', "gfxcapture=window_exe='(?i)^nightreign[.]exe$':capture_cursor=false:max_framerate=60,hwdownload,format=bgra,scale=1920:1080,fps=60,format=yuv420p",
    '-t', "$dur",
    '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '19', '-pix_fmt', 'yuv420p',
    '-movflags', '+faststart',
    $OutFile
)
$ff = Start-Process -FilePath 'ffmpeg' -ArgumentList $ffArgs -NoNewWindow -PassThru
Start-Sleep -Milliseconds 600
if ($Action -ne 'idle') {
    $motion = Start-Process -FilePath $ahkExe -ArgumentList @('/ErrorStdOut', ('"{0}"' -f $ahkScript), $GamePid, $Action) -WindowStyle Hidden -PassThru -Wait
    if ($motion.ExitCode -ne 0) {
        if (!$ff.HasExited) { $ff.Kill() }
        throw "AHK action $Action aborted (exit $($motion.ExitCode))"
    }
}
$ff.WaitForExit()
if ($ff.ExitCode -ne 0) { throw "ffmpeg exited with $($ff.ExitCode)" }
Write-Host "Recorded $OutFile ($((Get-Item $OutFile).Length) bytes)"
