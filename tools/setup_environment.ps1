param([int]$GpuIndex=0,[string]$BankPackage='',[switch]$SkipModelDownload)
$ErrorActionPreference='Stop'
$repoRoot=Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location -LiteralPath $repoRoot
Start-Transcript -LiteralPath (Join-Path $repoRoot 'setup.log') -Force | Out-Null
try {
    & py -3.11 -c 'import sys; assert sys.maxsize>2**32'
    if($LASTEXITCODE -ne 0){throw '请先安装 Python 3.11 x64 和 Python Launcher'}
    $selection=& py -3.11 (Join-Path $repoRoot 'tools\select_gpu.py') --index $GpuIndex
    if($LASTEXITCODE -ne 0){throw '无法选择兼容的 NVIDIA 显卡'}
    $policy=$selection | ConvertFrom-Json
    Write-Host "GPU $GpuIndex : $($policy.name) / $($policy.cuda_wheel)"
    & py -3.11 -m venv (Join-Path $repoRoot '.venv')
    if($LASTEXITCODE -ne 0){throw '虚拟环境创建失败'}
    $pythonExe=Join-Path $repoRoot '.venv\Scripts\python.exe'
    & $pythonExe -m pip install --upgrade pip
    if($LASTEXITCODE -ne 0){throw 'pip 更新失败'}
    & $pythonExe -m pip install 'torch==2.11.0' 'torchaudio==2.11.0' --index-url "https://download.pytorch.org/whl/$($policy.cuda_wheel)"
    if($LASTEXITCODE -ne 0){throw 'CUDA PyTorch 安装失败'}
    & $pythonExe -m pip install -r (Join-Path $repoRoot 'requirements.txt')
    if($LASTEXITCODE -ne 0){throw '运行库安装失败'}
    & $pythonExe -m pip check
    if($LASTEXITCODE -ne 0){throw '运行库版本冲突'}
    $env:PYTHONUTF8='1';$env:CUDA_VISIBLE_DEVICES=[string]$GpuIndex
    & $pythonExe -X utf8 (Join-Path $repoRoot 'tools\fetch_checker.py')
    if($LASTEXITCODE -ne 0){throw '独立检查器下载或校验失败'}
    & $pythonExe -X utf8 (Join-Path $repoRoot 'work\tools\fetch_miaview_player.py')
    if($LASTEXITCODE -ne 0){throw 'MiaView 本地播放器下载或校验失败'}
    if(!$BankPackage){$BankPackage=Join-Path $repoRoot 'MCT_baseline_assets_0.4.3.zip'}
    if(Test-Path -LiteralPath $BankPackage){
        & $pythonExe -X utf8 (Join-Path $repoRoot 'tools\import_assets.py') $BankPackage
        if($LASTEXITCODE -ne 0){throw '推理配置库导入失败'}
    } else {Write-Warning '尚无配置库：请下载私有 Release 中的推理资源包并导入；环境安装会继续，但还不能生成'}
    $doctorArgs=@('-X','utf8',(Join-Path $repoRoot 'tools\doctor.py'),'--require-cuda','--output',(Join-Path $repoRoot 'checks\doctor.local.json'))
    if(!$SkipModelDownload){$doctorArgs+='--download-models'}
    & $pythonExe @doctorArgs
    if($LASTEXITCODE -ne 0){throw '目标机 CUDA/模型/检查器实测失败，不允许假装部署成功'}
    $policy | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $repoRoot 'gpu_config.json') -Encoding UTF8
    Write-Host '环境配置成功。已导入配置库时，双击启动MCT.cmd；否则先完成资源导入。'
} catch {Write-Host $_.Exception.Message -ForegroundColor Red;exit 1}
finally {Stop-Transcript | Out-Null}
