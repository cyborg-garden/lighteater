# Build LightEater for Windows: the app folder, a zip of it, and an
# installer when Inno Setup is on the machine.
#
#   powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
#
# Run it with the build environment's Python first on PATH, or name one:
#   $env:PYTHON = "C:\path\to\venv\Scripts\python.exe"
# The environment is Python 3.12 with packaging\requirements-lock.txt
# installed (docs\RELEASING.md).
#
# Environment:
#   LIGHTEATER_BUILD_DIR   scratch folder (default build\)
#   LIGHTEATER_DIST_DIR    where the folder, the zip and the installer land
#                          (default dist\)
#   ISCC                   path to Inno Setup's ISCC.exe. Unset, the usual
#                          install places are tried; none found, the
#                          installer is skipped and the zip is the product.
#   WINDOWS_CERT_PFX, WINDOWS_CERT_PASSWORD   a code-signing certificate
#       (a .pfx file and its password). Both set: the two programs and the
#       installer are signed with signtool. Either unset: nothing is signed,
#       and Windows shows "Windows protected your PC" on first open.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$Py = if ($env:PYTHON) { $env:PYTHON } else { "python" }
$Build = if ($env:LIGHTEATER_BUILD_DIR) { $env:LIGHTEATER_BUILD_DIR } else { "build" }
$Dist = if ($env:LIGHTEATER_DIST_DIR) { $env:LIGHTEATER_DIST_DIR } else { "dist" }
$env:LIGHTEATER_BUILD_DIR = $Build
$Version = (& $Py packaging\version.py).Trim()
$Folder = Join-Path $Dist "LightEater"
$Zip = Join-Path $Dist "LightEater-$Version-windows-x64.zip"

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with exit $LASTEXITCODE" }
}

Write-Host "== LightEater $Version for Windows x64 =="
Invoke-Checked $Py @("packaging\make_icon.py", (Join-Path $Build "icon")) | Out-Null
if ($env:LIGHTEATER_WITH_PERSON -ne "0") {
    & $Py packaging\fetch_model.py (Join-Path $Build "models")
    if ($LASTEXITCODE -ne 0) {
        Write-Host "note: a model was not fetched; the app fetches the person matte on first use, and Hands says how to fetch the hand model"
    }
}

Invoke-Checked $Py @("-m", "PyInstaller", "--noconfirm", "--clean",
    "--workpath", (Join-Path $Build "pyinstaller"), "--distpath", $Dist,
    "packaging\LightEater.spec")

# `lighteater` at a prompt runs the console program. The shim sits in a
# folder of its own: Windows ignores case and tries .exe before .cmd, so in
# the app folder `lighteater` would find LightEater.exe, the windowed app,
# which prints nothing in a terminal. bin\ is what the installer puts on
# the PATH.
New-Item -ItemType Directory -Force -Path (Join-Path $Folder "bin") | Out-Null
Set-Content -Path (Join-Path $Folder "bin\lighteater.cmd") -Encoding ascii `
    -Value "@echo off`r`n`"%~dp0..\lighteater-cli.exe`" %*"

$Signing = $env:WINDOWS_CERT_PFX -and $env:WINDOWS_CERT_PASSWORD
function Invoke-Sign {
    param([string[]]$Files)
    if (-not $Signing) { return }
    $signtool = Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\signtool.exe" `
        -ErrorAction SilentlyContinue | Sort-Object FullName | Select-Object -Last 1
    if (-not $signtool) { throw "signtool.exe was not found (Windows SDK)" }
    Invoke-Checked $signtool.FullName (@("sign", "/fd", "SHA256", "/f", $env:WINDOWS_CERT_PFX,
        "/p", $env:WINDOWS_CERT_PASSWORD, "/tr", "http://timestamp.digicert.com",
        "/td", "SHA256") + $Files)
}
Invoke-Sign @((Join-Path $Folder "LightEater.exe"), (Join-Path $Folder "lighteater-cli.exe"))
if ($Signing) { Write-Host "signed with the certificate in WINDOWS_CERT_PFX" }
else { Write-Host "not signed: Windows warns on first open until the person allows it" }

if (Test-Path $Zip) { Remove-Item $Zip }
Compress-Archive -Path $Folder -DestinationPath $Zip
Write-Host "zip: $Zip"

$Iscc = $env:ISCC
if (-not $Iscc) {
    $Iscc = @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
              "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
              "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe") |
        Where-Object { Test-Path $_ } | Select-Object -First 1
}
if ($Iscc) {
    Invoke-Checked $Iscc @("/Qp", "/DAppVersion=$Version",
        "/DSourceDir=$((Resolve-Path $Folder).Path)",
        "/DIconFile=$((Resolve-Path (Join-Path $Build 'icon\icon.ico')).Path)",
        "/DOutputDir=$((Resolve-Path $Dist).Path)",
        "packaging\LightEater.iss")
    $Setup = Join-Path $Dist "LightEater-$Version-windows-x64-setup.exe"
    Invoke-Sign @($Setup)
    Write-Host "installer: $Setup"
} else {
    Write-Host "no Inno Setup found: the zip is the product"
}
Write-Host "app: $Folder"
