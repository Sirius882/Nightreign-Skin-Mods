# Stop only the tested Nightreign instance. Run after the save indicator disappears.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateRange(1,2147483647)][int]$GamePid,
    [Parameter(Mandatory)][long]$StartUtcTicks,
    [switch]$AllowElevation,
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
$gamePath='F:\SteamLibrary\steamapps\common\ELDEN RING NIGHTREIGN\Game\nightreign.exe'
function Get-VerifiedRoundtableProcess {
    $p=Get-Process -Id $GamePid -ErrorAction Stop
    if ($p.ProcessName -ne 'nightreign' -or $p.StartTime.ToUniversalTime().Ticks -ne $StartUtcTicks -or $p.Path -ne $gamePath) {
        throw 'Target identity mismatch. No game was closed.'
    }
    return $p
}
$game=Get-VerifiedRoundtableProcess
if ($CheckOnly) { Write-Output "Matched nightreign.exe PID $GamePid";return }
$elevated=([Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
$kill=Join-Path $env:WINDIR 'System32\taskkill.exe'
foreach ($force in @($false,$true)) {
    if ($game.HasExited) {return}
    $game=Get-VerifiedRoundtableProcess
    $params=@('/PID',"$GamePid")
    if ($force) {$params+='/F'}
    & $kill @params
    if ($game.WaitForExit(7500)) {return}
}
if (!$elevated -and $AllowElevation) {
    $game=Get-VerifiedRoundtableProcess
    $cmd=Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $child=Start-Process -FilePath $cmd -WindowStyle Hidden -Verb RunAs -PassThru -Wait -ArgumentList @(
        '-NoProfile','-File',('"{0}"' -f $PSCommandPath),'-GamePid',"$GamePid",'-StartUtcTicks',"$StartUtcTicks"
    )
    if ($game.HasExited) {return}
}
throw "Could not close game PID $GamePid. Use normal exit from the menu."

