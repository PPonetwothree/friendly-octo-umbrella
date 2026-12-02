<#
.SYNOPSIS
  Windows equivalent of the Makefile. Runs each task with the project's .venv Python.

.EXAMPLE
  .\tasks.ps1 install
  .\tasks.ps1 test
  .\tasks.ps1 ingest eda split elliptic
#>
param([Parameter(Mandatory = $true, ValueFromRemainingArguments = $true)][string[]]$Tasks)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$Py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

function Invoke-Py {
    & $Py @args
    if ($LASTEXITCODE -ne 0) { throw "Command failed (exit $LASTEXITCODE): python $args" }
}

$map = @{
    install  = {
        if (-not (Test-Path $Py)) { py -3 -m venv .venv; if ($LASTEXITCODE -ne 0) { throw 'venv creation failed' } }
        Invoke-Py -m pip install -r requirements.txt
        Invoke-Py -m pip install -e .
        Invoke-Py -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
    }
    download = { Invoke-Py scripts/download.py --dataset all }
    ingest   = { Invoke-Py scripts/ingest_paysim.py }
    eda      = { Invoke-Py scripts/eda_paysim.py }
    split    = { Invoke-Py scripts/split_paysim.py }
    features = { Invoke-Py scripts/build_features.py }
    elliptic = { Invoke-Py scripts/ingest_elliptic.py }
    baselines = { Invoke-Py scripts/run_baselines.py; Invoke-Py scripts/run_baselines.py --config configs/models/elliptic_baselines.yaml }
    report   = { Invoke-Py scripts/report_baselines.py; Invoke-Py scripts/report_baselines.py --config configs/models/elliptic_baselines.yaml }
    test     = { Invoke-Py -m pytest }
    smoke    = { Invoke-Py scripts/smoke_test.py }
}
$map.phase1 = { foreach ($t in 'ingest', 'eda', 'split', 'features', 'elliptic') { & $map[$t] } }
$map.phase2 = { foreach ($t in 'features', 'baselines', 'report') { & $map[$t] } }
$map.graph = { Invoke-Py scripts/build_graph_features.py }
$map.mule = { Invoke-Py scripts/build_mule.py }
$map['graph-report'] = { Invoke-Py scripts/graph_report.py }
$map.phase3 = {
    foreach ($t in 'graph', 'mule', 'graph-report') { & $map[$t] }
    foreach ($c in 'graph_paysim', 'graph_elliptic', 'mule_paysim') {
        Invoke-Py scripts/run_baselines.py --config "configs/models/$c.yaml"
        Invoke-Py scripts/report_baselines.py --config "configs/models/$c.yaml"
    }
}
$map.phase4 = {
    foreach ($c in 'gnn_elliptic', 'gnn_paysim') {
        Invoke-Py scripts/run_gnn.py --config "configs/models/$c.yaml"
        Invoke-Py scripts/report_baselines.py --config "configs/models/$c.yaml"
    }
}

foreach ($t in $Tasks) {
    if (-not $map.ContainsKey($t)) { throw "Unknown task '$t'. Known: $($map.Keys -join ', ')" }
    Write-Host "==> $t" -ForegroundColor Cyan
    & $map[$t]
}
