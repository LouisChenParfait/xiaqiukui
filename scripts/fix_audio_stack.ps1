# 修复 Windows 音频栈（需要管理员权限）
# 用法：powershell -ExecutionPolicy Bypass -File scripts\fix_audio_stack.ps1
# 详见 docs\audio-stack-fix.md

$ErrorActionPreference = 'Continue'

function Test-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    return (New-Object Security.Principal.WindowsPrincipal $id).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)
}

if (-not (Test-Admin)) {
    Write-Host '[!] 需要管理员权限。请以管理员身份运行 PowerShell。' -ForegroundColor Red
    Write-Host '    或者：拔插一次 USB 声卡，或重启 Windows。' -ForegroundColor Yellow
    exit 1
}

Write-Host '=== 1/4 禁用华硕降噪引擎（崩溃根因）===' -ForegroundColor Cyan
try {
    Disable-ScheduledTask -TaskPath '\ASUS\' -TaskName 'NoiseCancelingEngine' -ErrorAction Stop | Out-Null
    Write-Host '  已禁用 \\ASUS\\NoiseCancelingEngine' -ForegroundColor Green
} catch {
    Write-Host ('  跳过：' + $_.Exception.Message) -ForegroundColor DarkGray
}

Write-Host '=== 2/4 重启音频服务（重建端点）===' -ForegroundColor Cyan
foreach ($svc in @('Audiosrv', 'AudioEndpointBuilder')) {
    try {
        Restart-Service -Name $svc -Force -ErrorAction Stop
        Write-Host ('  ' + $svc + ' 已重启') -ForegroundColor Green
    } catch {
        Write-Host ('  ' + $svc + ' 重启失败：' + $_.Exception.Message) -ForegroundColor DarkGray
    }
    Start-Sleep -Seconds 3
}

Write-Host '=== 3/4 复查端点 ===' -ForegroundColor Cyan
Start-Sleep -Seconds 5
try {
    $p = Get-CimInstance Win32_Service -Filter "Name='Audiosrv'"
    Write-Host ('  Audiosrv: ' + $p.State) -ForegroundColor Green
} catch {}

Write-Host '=== 4/4 测试输出端点（每端播 50ms 静音）===' -ForegroundColor Cyan
$py = Join-Path $PSScriptRoot '..\.venv-clean\Scripts\python.exe'
if (-not (Test-Path $py)) { $py = 'python' }
& $py (Join-Path $PSScriptRoot 'check_audio.py')
