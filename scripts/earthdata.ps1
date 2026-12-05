$ErrorActionPreference = 'Stop'
$epicPython = Join-Path (Split-Path -Parent $PSScriptRoot) '.venv/Scripts/python.exe'
$epicPreviousPythonPath = $env:PYTHONPATH
$epicPreviousToken = $env:EARTHDATA_TOKEN
try {
    if (!$epicPreviousToken) {
        $epicTokenFile = Join-Path $env:LOCALAPPDATA 'ExoDecoder/earthdata-token.dpapi'
        $epicTokenValue = ConvertTo-SecureString ((Get-Content -LiteralPath $epicTokenFile -Raw).Trim())
        $env:EARTHDATA_TOKEN = [System.Net.NetworkCredential]::new('', $epicTokenValue).Password
    }
    $env:PYTHONPATH = $PSScriptRoot
    & $epicPython -m exodecoder @args
    $epicExit = $LASTEXITCODE
} finally {
    $env:PYTHONPATH = $epicPreviousPythonPath
    $env:EARTHDATA_TOKEN = $epicPreviousToken
}
exit $epicExit
