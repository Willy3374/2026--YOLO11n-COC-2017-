param(
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]*$')]
    [string] $RunName = 'yolo11n_official_val_rerun',
    [string] $Checkpoint
)

$ErrorActionPreference = 'Stop'
$workspace = $PSScriptRoot
$python = Join-Path $workspace '.envs\yolo11\python.exe'
$yolo = Join-Path $workspace '.envs\yolo11\Scripts\yolo.exe'
$helper = Join-Path $workspace 'reproduce_yolo11n.py'
$weights = if ($Checkpoint) { [IO.Path]::GetFullPath($Checkpoint) } else { Join-Path $workspace 'weights\yolo11n.pt' }
$config = Join-Path $workspace 'datasets\coco\coco_val2017.yaml'
$runProject = Join-Path $workspace 'runs'
$runDirectory = Join-Path $runProject $RunName

foreach ($requiredFile in $python, $yolo, $helper, $weights, $config) {
    if (-not (Test-Path -LiteralPath $requiredFile -PathType Leaf)) {
        throw "Missing setup file: $requiredFile"
    }
}
if (Test-Path -LiteralPath (Join-Path $runDirectory 'predictions.json')) {
    throw "Run already has predictions. Choose a new -RunName to preserve it: $RunName"
}

New-Item -ItemType Directory -Path $runDirectory -Force | Out-Null
$env:YOLO_CONFIG_DIR = $workspace
$env:YOLO_AUTOINSTALL = 'false'
$env:PYTHONUTF8 = '1'

$weightLog = Join-Path $runDirectory 'weights-sha256.txt'
$scoreArguments = @($helper, 'score', $runDirectory)
if ($Checkpoint) {
    $localHash = Get-FileHash -LiteralPath $weights -Algorithm SHA256
    '{0}  {1}' -f $localHash.Hash.ToLowerInvariant(), $weights | Tee-Object -FilePath $weightLog
    $scoreArguments += @('--checkpoint', $weights)
} else {
    & $python $helper verify-weights | Tee-Object -FilePath $weightLog
    if ($LASTEXITCODE -ne 0) { throw 'Official checkpoint verification failed' }
}

$dependencyCheck = Join-Path $runDirectory 'pip-check.txt'
& $python -m pip check | Tee-Object -FilePath $dependencyCheck
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed' }
& $python -m pip freeze --all | Set-Content -Encoding utf8 (Join-Path $runDirectory 'pip-freeze.txt')
if ($LASTEXITCODE -ne 0) { throw 'Could not record dependencies' }

$smokeTest = @'
import torch
import torchvision

print(f'PyTorch {torch.__version__}; torchvision {torchvision.__version__}; CUDA wheel {torch.version.cuda}')
assert torch.cuda.is_available() and torch.version.cuda == '13.0', 'CUDA 13.0 PyTorch build unavailable'
assert torch.cuda.get_device_capability(0) == (12, 0), 'Unexpected GPU compute capability'
print(f'GPU {torch.cuda.get_device_name(0)}; capability {torch.cuda.get_device_capability(0)}')
convolution = torch.nn.Conv2d(3, 16, 3, padding=1).cuda()
inputs = torch.randn(2, 3, 64, 64, device='cuda')
with torch.autocast('cuda'):
    outputs = convolution(inputs)
outputs.float().square().mean().backward()
torch.cuda.synchronize()
assert outputs.is_cuda and torch.isfinite(convolution.weight.grad).all().item()
print(f'CUDA convolution and AMP backward passed ({outputs.dtype})')
'@
$smokeTest | & $python - | Tee-Object -FilePath (Join-Path $runDirectory 'gpu-check.txt')
if ($LASTEXITCODE -ne 0) { throw 'CUDA convolution check failed' }

$validationLog = Join-Path $runDirectory 'validation.log'
$validationArguments = @(
    'detect', 'val', "model=$weights", "data=$config", 'split=val', 'device=0',
    'imgsz=640', 'batch=16', 'workers=4', 'half=False', 'conf=0.001', 'iou=0.7',
    'max_det=300', 'augment=False', 'save_json=True', 'plots=False',
    "project=$runProject", "name=$RunName", 'exist_ok=True'
)
& $yolo @validationArguments 2>&1 | Tee-Object -FilePath $validationLog
if ($LASTEXITCODE -ne 0) { throw 'YOLO validation did not complete' }
if (-not (Select-String -LiteralPath $validationLog -Pattern '^\s*all\s+5000\s+' -Quiet)) {
    throw 'YOLO validation did not report all 5,000 images'
}

& $python @scoreArguments | Tee-Object -FilePath (Join-Path $runDirectory 'cocoeval.log')
if ($LASTEXITCODE -ne 0) { throw 'Official COCOeval scoring failed' }
