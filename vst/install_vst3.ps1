# Copy the built VST3 (with the model inside it) where DAWs look for plugins (docs/vst.md 1).
#   powershell -ExecutionPolicy Bypass -File vst\install_vst3.ps1            # per user, no administrator rights
#   powershell -ExecutionPolicy Bypass -File vst\install_vst3.ps1 -System    # C:\Program Files\Common Files\VST3 (as administrator)
param([switch]$System)
$src = Join-Path $PSScriptRoot "build\PianoNN_artefacts\Release\VST3\PianoNN.vst3"
if (-not (Test-Path $src)) { Write-Error "not built yet: $src"; exit 1 }
if (-not (Test-Path (Join-Path $src "Contents\Resources\piano.bin"))) { Write-Error "the model is missing from the bundle"; exit 1 }
$dst = if ($System) { Join-Path $env:CommonProgramFiles "VST3" } else { Join-Path $env:LOCALAPPDATA "Programs\Common\VST3" }
New-Item -ItemType Directory -Force $dst | Out-Null
$target = Join-Path $dst "PianoNN.vst3"
if (Test-Path $target) { Remove-Item -Recurse -Force $target }
Copy-Item -Recurse $src $target
Write-Output "installed $target; rescan plugins in the DAW"
