param(
    [ValidateSet('E0', 'E1', 'E2', 'E3')]
    [string] $Case,
    [ValidateSet(42, 43)]
    [int] $Seed
)

$ErrorActionPreference = 'Stop'
$workspace = $PSScriptRoot
$record = Import-Csv -LiteralPath (Join-Path $workspace 'records\experiment_records.csv')
$selected = @($record | Where-Object { (-not $Case -or $_.id -eq $Case) -and (-not $Seed -or $_.seed -eq $Seed) })
if (-not $selected.Count) { throw 'No matching checkpoint in the experiment record' }
$prefix = 'course_val_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$batchFolder = Join-Path $workspace ('runs\'+$prefix)
$env:MPLCONFIGDIR = Join-Path $workspace 'Ultralytics\matplotlib'
New-Item -ItemType Directory -Path $batchFolder,$env:MPLCONFIGDIR -Force | Out-Null
$sums = [Collections.Generic.List[object]]::new()
foreach ($item in $selected) {
    $name = '{0}_{1}_s{2}' -f $prefix,$item.id.ToLowerInvariant(),$item.seed
    $checkpoint = Join-Path $workspace $item.checkpoint_path
    $checkpointHash = (Get-FileHash -LiteralPath $checkpoint -Algorithm SHA256).Hash
    if ($checkpointHash -ne $item.checkpoint_sha256) { throw "Checkpoint checksum mismatch: $checkpoint" }
    Write-Host "Testing $($item.experiment) on COCO val2017"
    & (Join-Path $workspace 'run_yolo11n_val.ps1') -RunName $name -Checkpoint $checkpoint | Out-Null
    $metricFile = Join-Path $workspace ('runs\'+$name+'\metrics.json')
    $metrics = Get-Content -LiteralPath $metricFile -Raw | ConvertFrom-Json
    if ($metrics.image_count -ne 5000 -or $metrics.weights_sha256 -ne $checkpointHash) {
        throw "Full-validation verification failed: $name"
    }
    $differences = [ordered]@{}
    foreach ($metric in 'AP','AP50','AP75','AP_S','AP_M','AP_L') {
        $differences[$metric] = [Math]::Round([double]$metrics.metrics_percent.$metric-[double]$item.$metric,6)
    }
    $sums.Add([pscustomobject]@{
        experiment=$item.experiment
        image_count=$metrics.image_count
        metrics_percent=$metrics.metrics_percent
        difference_from_report_pp=$differences
        metrics_file=[IO.Path]::GetRelativePath($workspace,$metricFile)
    })
    $sums.ToArray() | ConvertTo-Json -AsArray -Depth 6 |
        Set-Content -LiteralPath (Join-Path $batchFolder 'summary.json') -Encoding utf8
    Write-Host "$($item.experiment) AP=$($metrics.metrics_percent.AP) AP_S=$($metrics.metrics_percent.AP_S)"
}
Write-Output (Join-Path $batchFolder 'summary.json')
