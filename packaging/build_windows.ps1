# Build standalone Windows artifacts for Historia-chan:
#   1. PyInstaller --onedir bundle (dist\Historia-chan\)
#   2. Portable zip (packaging\out\Historia-chan-<Version>-windows-x64.zip)
#   3. Optional Inno Setup offline installer (Historia-chan-<Version>-Setup.exe)
#   4. Optional Inno Setup web installer (Historia-chan-<Version>-WebSetup.exe)
#
# Recommended setup (CPU-only PyTorch keeps the bundle compact):
#   py -3.12 -m venv .venv-build
#   .venv-build\Scripts\pip install --upgrade pip
#   .venv-build\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
#   .venv-build\Scripts\pip install PySide6 requests numpy sounddevice faster-whisper `
#       kokoro Pillow pynput beautifulsoup4 lancedb rapidocr pyinstaller
#   .venv-build\Scripts\python -m spacy download en_core_web_sm
#   powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1 -Version 0.1.0

param(
    [string]$Version = "0.1.0",
    [string]$PythonBin = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

if (-not $PythonBin) {
    if (Test-Path "$RepoRoot\.venv-build\Scripts\python.exe") {
        $PythonBin = "$RepoRoot\.venv-build\Scripts\python.exe"
    } elseif (Test-Path "$RepoRoot\.venv\Scripts\python.exe") {
        $PythonBin = "$RepoRoot\.venv\Scripts\python.exe"
    } else {
        $PythonBin = "python"
    }
}

Write-Host "==> Using Python: $PythonBin"
& $PythonBin -m PyInstaller --clean --noconfirm packaging\historia.spec

$OutDir = Join-Path $RepoRoot "packaging\out"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$ZipPath = Join-Path $OutDir "Historia-chan-$Version-windows-x64.zip"
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
Write-Host "==> Creating portable zip: $ZipPath"
Compress-Archive -Path "$RepoRoot\dist\Historia-chan\*" -DestinationPath $ZipPath -CompressionLevel Optimal

$Iscc = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue
if (-not $Iscc) {
    $DefaultIscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
    if (Test-Path $DefaultIscc) { $Iscc = Get-Item $DefaultIscc }
}

if ($Iscc) {
    Write-Host "==> Building offline Setup.exe via Inno Setup..."
    & $Iscc.FullName "/DAppVersion=$Version" "packaging\historia_setup.iss"

    Write-Host "==> Building lightweight WebSetup.exe via Inno Setup..."
    & $Iscc.FullName "/DAppVersion=$Version" "packaging\historia_websetup.iss"
} else {
    Write-Warning "Inno Setup 6 (ISCC.exe) not found. Skipping .exe installers (zip was created)."
    Write-Host "Install Inno Setup 6 from https://jrsoftware.org/isinfo.php to build Setup.exe."
}

Write-Host "==> Done. Artifacts in $OutDir:"
Get-ChildItem $OutDir | Format-Table Name, @{Name="SizeMB";Expression={[math]::Round($_.Length/1MB, 1)}}
