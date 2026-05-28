Param(
  [switch]$WithMusicGen
)

$ErrorActionPreference = "Stop"

Write-Host "== suno-open-mvp Setup (Windows) =="

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
  throw "Python nicht gefunden. Bitte Python 3.10/3.11 installieren und erneut versuchen."
}

$UseVenv = $true
if (-not (Test-Path ".\.venv")) {
  python -m venv .venv
  if ($LASTEXITCODE -ne 0) {
    $UseVenv = $false
    Write-Host "Hinweis: Python 'venv' Modul fehlt - installiere Abhaengigkeiten ohne virtuelle Umgebung." -ForegroundColor Yellow
    if (Test-Path ".\.venv") { Remove-Item -Recurse -Force ".\.venv" }
  }
}

if ($UseVenv -and (Test-Path ".\.venv\Scripts\Activate.ps1")) {
  & .\.venv\Scripts\Activate.ps1
}

# Pip-Upgrade ist in manchen eingebetteten Python-Distributionen problematisch (fehlende pip.exe).
# Daher: Upgrade optional, aber Setup soll trotzdem weiterlaufen.
python -m pip install -U pip
if ($LASTEXITCODE -ne 0) {
  Write-Host "Hinweis: pip-Upgrade übersprungen (nicht kritisch)." -ForegroundColor Yellow
}

python -m pip install -r .\requirements.txt

if ($WithMusicGen) {
  Write-Host "`n== Optional: MusicGen Dependencies =="
  Write-Host "Hinweis: Unter Windows kann audiocraft/MusicGen je nach CUDA/PyTorch zickig sein."
  python -m pip install -r .\requirements-musicgen.txt
}

Write-Host "`n== FFmpeg Check =="
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
  Write-Host "WARNUNG: ffmpeg ist nicht im PATH. Mixing/MP3-Export kann fehlschlagen." -ForegroundColor Yellow
  Write-Host "Installiere FFmpeg und stelle sicher, dass 'ffmpeg' im PATH verfügbar ist."
} else {
  ffmpeg -version | Select-Object -First 1
}

Write-Host "`n== GPU Check (optional) =="
python .\scripts\check_gpu.py

Write-Host "`nFertig. Starte jetzt die App mit:"
Write-Host "  python .\app.py"
