param(
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]*$')]
    [string] $RunName = 'yolo11n_full_train',
    [ValidateSet(8, 16, 32)]
    [int] $Batch = 32,
    [ValidateSet(5, 10)]
    [int] $CloseMosaic = 10,
    [ValidateSet('0.5', '0.7')]
    [string] $Scale = '0.5',
    [int] $Seed = 42
)

$ErrorActionPreference = 'Stop'
$workspace = $PSScriptRoot
$python = Join-Path $workspace '.envs\yolo11\python.exe'
$yolo = Join-Path $workspace '.envs\yolo11\Scripts\yolo.exe'
$helper = Join-Path $workspace 'reproduce_yolo11n.py'
$config = Join-Path $workspace 'datasets\coco\coco_train2017.yaml'
$trainImages = Join-Path $workspace 'datasets\coco\images\train2017'
$runProject = Join-Path $workspace 'runs'
$runDirectory = Join-Path $runProject $RunName
$runResults = Join-Path $runDirectory 'results.csv'
$checkpoint = Join-Path $runDirectory 'weights\last.pt'
$validationName = "${RunName}_val"
$validationDirectory = Join-Path $runProject $validationName
$epochs = 30

Set-Location -LiteralPath $workspace
$env:YOLO_CONFIG_DIR = $workspace
$env:YOLO_AUTOINSTALL = 'false'
$env:PYTHONUTF8 = '1'
$env:MPLCONFIGDIR = Join-Path $workspace 'Ultralytics\matplotlib'
New-Item -ItemType Directory -Path $runDirectory,$env:MPLCONFIGDIR -Force | Out-Null
$lock = [IO.File]::Open((Join-Path $runDirectory 'run.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    $completedEpoch = 0
    if (Test-Path -LiteralPath $runResults) {
        $latest = Import-Csv -LiteralPath $runResults | Select-Object -Last 1
        if ($latest) { $completedEpoch = [int] $latest.epoch }
    }
    if ($completedEpoch -lt $epochs) {
        if (-not (Test-Path -LiteralPath $config)) {
            & $python -u $helper prepare --split train2017 --labels-only
            if ($LASTEXITCODE -ne 0) { throw 'COCO train label preparation failed' }
        }
        & $python -u $helper extract-images train2017
        if ($LASTEXITCODE -ne 0) { throw 'COCO train image extraction failed' }
        if ((Get-ChildItem -LiteralPath $trainImages -File -Filter '*.jpg').Count -ne 118287) {
            throw 'COCO train2017 must contain all 118,287 images'
        }
        if (Test-Path -LiteralPath $checkpoint) {
            $trainingArguments = @('detect', 'train', "model=$checkpoint", 'resume=True', 'device=0')
        } else {
            $trainingArguments = @(
                'detect', 'train', 'model=yolo11n.yaml', 'pretrained=False', "data=$config",
                "epochs=$epochs", 'patience=0', 'imgsz=640', 'device=0', "batch=$Batch", 'workers=8',
                'amp=True', 'deterministic=True', "seed=$Seed", 'optimizer=SGD', 'lr0=0.01', 'nbs=64',
                'cache=False', 'mosaic=1.0', "scale=$Scale", "close_mosaic=$CloseMosaic",
                'mixup=0', 'cutmix=0', 'copy_paste=0', 'save_period=5',
                'val=True', "project=$runProject", "name=$RunName", 'exist_ok=True'
            )
        }
        $trainingArguments -join ' ' | Add-Content -Encoding utf8 (Join-Path $runDirectory 'training-command.txt')
        & $yolo @trainingArguments
        if ($LASTEXITCODE -ne 0) { throw "YOLO11n full training failed (exit $LASTEXITCODE)" }
    }

    $latest = Import-Csv -LiteralPath $runResults | Select-Object -Last 1
    if ([int] $latest.epoch -ne $epochs -or -not (Test-Path -LiteralPath $checkpoint)) {
        throw "Training did not produce epoch $epochs and last.pt"
    }
    $metrics = Join-Path $validationDirectory 'metrics.json'
    if (-not (Test-Path -LiteralPath $metrics)) {
        $predictions = Join-Path $validationDirectory 'predictions.json'
        $validationLog = Join-Path $validationDirectory 'validation.log'
        if ((Test-Path -LiteralPath $predictions) -and
            (Test-Path -LiteralPath $validationLog) -and
            (Select-String -LiteralPath $validationLog -Pattern '^\s*all\s+5000\s+' -Quiet)) {
            & $python -u $helper score $validationDirectory --checkpoint $checkpoint |
                Tee-Object -FilePath (Join-Path $validationDirectory 'cocoeval.log')
            if ($LASTEXITCODE -ne 0) { throw 'COCOeval scoring failed' }
        } else {
            & (Join-Path $workspace 'run_yolo11n_val.ps1') -RunName $validationName -Checkpoint $checkpoint
        }
    }
    Get-Content -LiteralPath $metrics
} finally {
    $lock.Dispose()
}
