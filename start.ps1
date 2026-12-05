$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

function Resolve-Python {
    foreach ($cmd in @("python", "python3", "py")) {
        $found = Get-Command $cmd -ErrorAction SilentlyContinue
        if ($found -and $found.Source -notmatch "WindowsApps") {
            try {
                if ($cmd -eq "py") {
                    & py -3 -c "import sys" 2>$null | Out-Null
                    if ($LASTEXITCODE -eq 0) { return @("py", "-3") }
                } else {
                    & $found.Source -c "import sys" 2>$null | Out-Null
                    if ($LASTEXITCODE -eq 0) { return @($found.Source) }
                }
            } catch {}
        }
    }
    foreach ($ver in @("Python313", "Python312", "Python311", "Python310")) {
        $candidate = Join-Path $env:LOCALAPPDATA "Programs\Python\$ver\python.exe"
        if (Test-Path $candidate) { return @($candidate) }
    }
    throw "未检测到可用的 Python 3.10+ 环境，请先安装 Python 并加入 PATH。"
}

$pyParts = Resolve-Python
$pyExe = $pyParts[0]
$pyPrefix = if ($pyParts.Length -gt 1) { $pyParts[1..($pyParts.Length - 1)] } else { @() }

& $pyExe @pyPrefix -c "import importlib.util as u, sys; sys.exit(0 if all(u.find_spec(m) for m in ('yaml','requests','openai','apscheduler','lark_oapi','akshare')) else 1)" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "首次运行检测到缺少依赖，正在安装 requirements.txt ..." -ForegroundColor Yellow
    & $pyExe @pyPrefix -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) {
        Write-Host "默认源安装失败，切换阿里云镜像重试..." -ForegroundColor Yellow
        & $pyExe @pyPrefix -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
    }
}

Write-Host "正在启动 Project Rocket-Meow..." -ForegroundColor Cyan
& $pyExe @pyPrefix -u main.py --interactive-start @args
