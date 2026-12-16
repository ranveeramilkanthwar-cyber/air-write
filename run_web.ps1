Set-Location $PSScriptRoot
$uvPy = Get-ChildItem "$env:APPDATA\uv\python\cpython-3.12*\python.exe" -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
$candidates = @(
    "$PSScriptRoot\.venv\Scripts\python.exe",
    $uvPy
)
$py = $candidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
if (-not $py) { $py = "python" }
Start-Process "http://localhost:8000"
& $py main.py --web
