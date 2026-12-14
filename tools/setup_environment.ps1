[CmdletBinding()]
param(
    [ValidateRange(0, 127)][int]$GpuIndex = 0,
    [string]$BankPackage = '',
    [string]$PythonExe = '',
    [switch]$InstallPython,
    [switch]$SkipModelDownload,
    [switch]$PrepareTraining,
    [switch]$Offline,
    [string]$Wheelhouse = '',
    [switch]$Launch
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $repoRoot '.venv'
$venvPython = Join-Path $venv 'Scripts\python.exe'
$pythonProbe = 'import sys; assert sys.version_info[:2] == (3, 11) and sys.maxsize > 2**32; print(sys.executable)'

function Test-Python311([string]$Program, [string[]]$Prefix = @()) {
    if (!$Program) { return }
    try {
        $output = & $Program @Prefix -c $pythonProbe 2>$null
        if ($LASTEXITCODE -eq 0) { return ($output | Select-Object -Last 1) }
    } catch {
        # A launcher or Store alias can be present without Python 3.11.
    }
}

function Find-Python311 {
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        $python = Test-Python311 $launcher.Source @('-3.11')
        if ($python) { return $python }
    }
    $command = Get-Command python.exe -ErrorAction SilentlyContinue
    $candidates = @()
    if ($env:LOCALAPPDATA) { $candidates += Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe' }
    if ($env:ProgramFiles) { $candidates += Join-Path $env:ProgramFiles 'Python311\python.exe' }
    if ($command -and $command.Source -notmatch '\\WindowsApps\\python\.exe$') { $candidates += $command.Source }
    foreach ($candidate in $candidates) {
        if (!(Test-Path -LiteralPath $candidate -PathType Leaf)) { continue }
        $python = Test-Python311 $candidate
        if ($python) { return $python }
    }
}

function Invoke-Checked([string]$Program, [string[]]$Arguments, [string]$ErrorMessage) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$ErrorMessage（退出码 $LASTEXITCODE）" }
}

function Select-BankPackage([string]$RequestedPath) {
    if ($RequestedPath) { return (Resolve-Path -LiteralPath $RequestedPath).Path }
    $library = Get-Content -Raw -LiteralPath (Join-Path $repoRoot 'models\baseline\library.json') -Encoding UTF8 | ConvertFrom-Json
    if (!$library.archive) { throw '配置库清单缺少 ZIP 文件名。' }
    $candidates = @(Join-Path $repoRoot $library.archive)
    if ($env:USERPROFILE) { $candidates += Join-Path $env:USERPROFILE ('Downloads\' + $library.archive) }
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
    }
}

function Setup-Environment {
    $env:PYTHONUTF8 = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    if ($Offline) {
        $env:HF_HUB_OFFLINE = '1'
        $env:TRANSFORMERS_OFFLINE = '1'
        $env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
    }
    if ($PythonExe) {
        $basePython = Test-Python311 (Resolve-Path -LiteralPath $PythonExe).Path
        if (!$basePython) { throw '-PythonExe 必须指向 64 位 Python 3.11。' }
    } elseif (Test-Path -LiteralPath $venvPython -PathType Leaf) {
        $basePython = Test-Python311 $venvPython
        if (!$basePython) { throw '现有 .venv 的 Python 已失效或版本不符。请移走旧 .venv 后重试。' }
    } else {
        $basePython = Find-Python311
    }
    if (!$basePython -and $InstallPython -and !$Offline) {
        $winget = Get-Command winget.exe -ErrorAction SilentlyContinue
        if (!$winget) { throw '没有检测到 WinGet。请从 python.org 安装 Python 3.11 x64，再运行本程序。' }
        Write-Host '正在通过 WinGet 安装当前用户的 Python 3.11 x64。'
        Invoke-Checked $winget.Source @('install', '--id', 'Python.Python.3.11', '--exact', '--source', 'winget',
            '--scope', 'user', '--architecture', 'x64', '--silent', '--disable-interactivity',
            '--accept-source-agreements', '--accept-package-agreements') 'Python 3.11 安装失败'
        $basePython = Find-Python311
    }
    if (!$basePython) { throw '找不到 Python 3.11 x64。请先安装，或用 -PythonExe 指定 python.exe。' }

    $policyJson = & $basePython -X utf8 (Join-Path $repoRoot 'tools\select_gpu.py') --index $GpuIndex
    if ($LASTEXITCODE -ne 0) { throw '无法选择 NVIDIA 显卡。请检查驱动或使用 -GpuIndex 指定显卡。' }
    $policy = $policyJson | ConvertFrom-Json
    $env:CUDA_VISIBLE_DEVICES = [string]$policy.gpu_uuid
    Write-Host "GPU $($policy.gpu_index) $($policy.name) · 驱动 $($policy.driver_version) · $($policy.cuda_wheel)"

    if (!(Test-Path -LiteralPath $venvPython -PathType Leaf)) {
        Invoke-Checked $basePython @('-m', 'venv', $venv) '虚拟环境创建失败'
    }
    if (!(Test-Python311 $venvPython)) { throw '.venv 必须使用 Python 3.11 x64。' }
    $pipLinks = @()
    if ($Offline) { $pipLinks += '--no-index' }
    if ($Wheelhouse) { $pipLinks += @('--find-links', (Resolve-Path -LiteralPath $Wheelhouse).Path) }

    $torchSpec = "$($policy.torch)+$($policy.cuda_wheel)"
    $gpuPip = $pipLinks
    if (!$Offline) { $gpuPip += @('--index-url', "https://download.pytorch.org/whl/$($policy.cuda_wheel)") }
    Invoke-Checked $venvPython (@('-m', 'pip', 'install', "torch==$torchSpec", "torchaudio==$torchSpec") + $gpuPip) '显卡运行库安装失败'
    Invoke-Checked $venvPython (@('-m', 'pip', 'install', '-r', (Join-Path $repoRoot 'requirements.txt')) + $pipLinks) '其他运行库安装失败'
    Invoke-Checked $venvPython @('-m', 'pip', 'check') '运行库版本冲突'

    $checkerManifest = Join-Path $repoRoot 'work\checker\UPSTREAM.json'
    if ($Offline -and !(Test-Path -LiteralPath $checkerManifest -PathType Leaf)) {
        throw '离线部署缺少已校验的检查器。请先在线配置一次，或复制配套的 work\checker 目录。'
    }
    if ($Offline) {
        # Only a current layout can be validated without fetching checker files.
        $checkerRecord = Get-Content -Raw -LiteralPath $checkerManifest -Encoding UTF8 | ConvertFrom-Json
        if ($checkerRecord.layout_version -ne 2) { throw '检查器版本过旧，需在线更新后才能离线部署。' }
    }
    Invoke-Checked $venvPython @('-X', 'utf8', (Join-Path $repoRoot 'tools\fetch_checker.py')) '独立检查器准备失败'
    if (!$Offline) {
        $player = Join-Path $repoRoot 'work\vendor\MiaView_Web\player\MIAVIEW_LOCAL.json'
        $rendererManifest = Join-Path $repoRoot 'work\vendor\MiaView_Web\player\renderer\artifact-manifest.json'
        if (!(Test-Path -LiteralPath $player -PathType Leaf) -or !(Test-Path -LiteralPath $rendererManifest -PathType Leaf)) {
            try {
                Invoke-Checked $venvPython @('-X', 'utf8', (Join-Path $repoRoot 'work\tools\fetch_miaview_player.py')) 'MiaView 播放器下载失败'
            } catch {
                Write-Warning 'MiaView 播放器暂不可用。可正常生成并导入制谱器，程序会尝试使用内置预览。'
            }
        }
    }

    $archive = Select-BankPackage $BankPackage
    if ($archive) {
        Invoke-Checked $venvPython @('-X', 'utf8', (Join-Path $repoRoot 'tools\import_assets.py'), $archive) '配置库导入失败'
    }
    $reportPath = Join-Path $repoRoot 'checks\doctor.local.json'
    $doctorArgs = @('-X', 'utf8', (Join-Path $repoRoot 'tools\doctor.py'), '--require-cuda', '--output', $reportPath)
    if ($archive) { $doctorArgs += '--require-library' }
    if (!$SkipModelDownload -and !$Offline) { $doctorArgs += '--download-models' }
    if ($PrepareTraining) { $doctorArgs += '--prepare-mert' }
    Invoke-Checked $venvPython $doctorArgs '环境诊断未通过。请查看 setup.log 中的错误。'

    $policyPath = Join-Path $repoRoot 'gpu_config.json'
    $tempPolicy = Join-Path $repoRoot ('gpu_config.' + [Guid]::NewGuid() + '.tmp')
    $policy | ConvertTo-Json | Set-Content -LiteralPath $tempPolicy -Encoding UTF8
    try {
        if (Test-Path -LiteralPath $policyPath -PathType Leaf) {
            [System.IO.File]::Replace($tempPolicy, $policyPath, $null)
        } else {
            [System.IO.File]::Move($tempPolicy, $policyPath)
        }
    } finally {
        if (Test-Path -LiteralPath $tempPolicy -PathType Leaf) { Remove-Item -LiteralPath $tempPolicy }
    }
    $report = Get-Content -Raw -LiteralPath $reportPath -Encoding UTF8 | ConvertFrom-Json
    Write-Host 'MaiGo!!!!! 环境配置与运行诊断通过。' -ForegroundColor Green
    if (!$report.library_ready) {
        Write-Warning '生成还需要配套配置库。下载 GitHub Release 的资源 ZIP 后放入项目目录或指定 -BankPackage，再运行配置。'
    }
    if (!$PrepareTraining) { Write-Host 'MERT 可在首次重切片时下载，或通过 -PrepareTraining 提前准备。' }
}

Push-Location -LiteralPath $repoRoot
$exitCode = 0
try {
    Start-Transcript -LiteralPath (Join-Path $repoRoot 'setup.log') -Force | Out-Null
    try { Setup-Environment }
    finally { Stop-Transcript | Out-Null }
    if ($Launch) {
        Invoke-Checked $venvPython @('-X', 'utf8', (Join-Path $repoRoot 'tools\launch.py')) 'MaiGo!!!!! 启动失败'
    }
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    $exitCode = 1
} finally {
    Pop-Location
}
exit $exitCode
