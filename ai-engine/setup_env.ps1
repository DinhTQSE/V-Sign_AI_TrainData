# V-Sign AI Engine - Setup with Python 3.11
# Script này tạo venv bằng Python 3.11 để tương thích với MediaPipe Holistic

Write-Host "=== V-Sign AI Engine Setup (Python 3.11) ===" -ForegroundColor Cyan

# Kiểm tra Python 3.11 có sẵn không
$py311 = $null

# Cách 1: Dùng py launcher
try {
    $pyOutput = & py -3.11 --version 2>&1
    if ($pyOutput -match "Python 3.11") {
        $py311 = "py -3.11"
        Write-Host "[OK] Found Python 3.11 via py launcher" -ForegroundColor Green
    }
} catch {}

# Cách 2: Tìm trực tiếp
if (-not $py311) {
    $possiblePaths = @(
        "C:\Python311\python.exe",
        "C:\Python\Python311\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
        "C:\Users\$env:USERNAME\AppData\Local\Programs\Python\Python311\python.exe"
    )
    foreach ($p in $possiblePaths) {
        if (Test-Path $p) {
            $py311 = $p
            Write-Host "[OK] Found Python 3.11 at: $p" -ForegroundColor Green
            break
        }
    }
}

if (-not $py311) {
    Write-Host ""
    Write-Host "[ERROR] Python 3.11 NOT FOUND on this system!" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please install Python 3.11 from:" -ForegroundColor Yellow
    Write-Host "  https://www.python.org/downloads/release/python-3119/" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "IMPORTANT: During installation:" -ForegroundColor Yellow
    Write-Host "  1. Check 'Add python.exe to PATH'" -ForegroundColor Yellow
    Write-Host "  2. Choose 'Install for all users' (optional)" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "After installing, run this script again." -ForegroundColor Yellow
    exit 1
}

# Xóa venv cũ nếu có
if (Test-Path ".\venv") {
    Write-Host "[INFO] Removing old venv..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force ".\venv"
}

# Tạo venv mới với Python 3.11
Write-Host "[INFO] Creating virtual environment with Python 3.11..." -ForegroundColor Cyan
if ($py311 -eq "py -3.11") {
    & py -3.11 -m venv venv
} else {
    & $py311 -m venv venv
}

if (-not (Test-Path ".\venv\Scripts\python.exe")) {
    Write-Host "[ERROR] Failed to create venv!" -ForegroundColor Red
    exit 1
}

Write-Host "[OK] Virtual environment created" -ForegroundColor Green

# Kích hoạt venv & cài đặt dependencies
Write-Host "[INFO] Installing dependencies..." -ForegroundColor Cyan
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\pip.exe install -r requirements.txt

Write-Host ""
Write-Host "=== Setup Complete ===" -ForegroundColor Green
Write-Host "Activate with: .\venv\Scripts\Activate.ps1" -ForegroundColor Cyan
Write-Host "Then run: python .\inference.py" -ForegroundColor Cyan
