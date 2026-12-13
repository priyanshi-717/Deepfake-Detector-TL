# Usage from repo root:  . .\scripts\env.ps1
$root  = Split-Path -Parent $PSScriptRoot
$cache = Join-Path $root ".cache"
$env:HF_HOME           = "$cache\hf"
$env:TORCH_HOME        = "$cache\torch"
$env:XDG_CACHE_HOME    = "$cache\xdg"
$env:PIP_CACHE_DIR     = "$cache\pip"
$env:MPLCONFIGDIR      = "$cache\mpl"
$env:KAGGLE_CONFIG_DIR = "$root\.kaggle"       # put kaggle.json here
$env:TEMP = $env:TMP   = "$cache\tmp"
New-Item -ItemType Directory -Force $env:HF_HOME,$env:TORCH_HOME,$env:PIP_CACHE_DIR,$env:TEMP | Out-Null
Write-Host "Caches -> $cache"
