# PureLands one-step setup for your PC.
#   Run in the VS Code terminal, from the purelands folder:
#       powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
#
# It: asks for your NEW Hugging Face token with hidden typing (it never appears on screen or in chat),
# saves it as the HF_TOKEN environment variable, checks it works, runs the tests,
# uploads the code to your private HF repo, and opens Kaggle for the next step.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = Join-Path $env:USERPROFILE ".venvs\purelands\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Python environment not found at $py" }

# 1) HF_TOKEN
$saved = [Environment]::GetEnvironmentVariable("HF_TOKEN", "User")
if ($saved) {
    $env:HF_TOKEN = $saved
    Write-Host "HF_TOKEN is already saved for your account." -ForegroundColor Green
} else {
    Write-Host "Opening the Hugging Face token page. Click 'Create new token', choose type 'Write', copy it." -ForegroundColor Cyan
    Start-Process "https://huggingface.co/settings/tokens"
    $sec = Read-Host "Paste your NEW Hugging Face token here (typing is hidden), then press Enter" -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec)
    try { $tok = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr).Trim() }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
    if (-not $tok.StartsWith("hf_")) { throw "That doesn't look like a Hugging Face token (should start with hf_)." }
    [Environment]::SetEnvironmentVariable("HF_TOKEN", $tok, "User")
    $env:HF_TOKEN = $tok
    Remove-Variable tok
    Write-Host "Saved HF_TOKEN for your Windows account." -ForegroundColor Green
}

# 1b) RunPod API key (optional): lets scripts/runpod_auto.py launch and terminate the GPU pod
if ([Environment]::GetEnvironmentVariable("RUNPOD_API_KEY", "User")) {
    Write-Host "RUNPOD_API_KEY is already saved for your account." -ForegroundColor Green
} else {
    $ans = Read-Host "Save a RunPod API key so runpod_auto.py can manage pods? (y/n)"
    if ($ans -match '^[yY]') {
        Write-Host "Opening RunPod settings. Delete the old key, then 'Create API Key' (Read/Write), copy it." -ForegroundColor Cyan
        Start-Process "https://www.runpod.io/console/user/settings"
        $sec = Read-Host "Paste your NEW RunPod API key here (typing is hidden), then press Enter" -AsSecureString
        $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec)
        try { $rk = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr).Trim() }
        finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
        if ($rk.Length -lt 20) { throw "That doesn't look like a RunPod API key." }
        [Environment]::SetEnvironmentVariable("RUNPOD_API_KEY", $rk, "User")
        Remove-Variable rk
        Write-Host "Saved RUNPOD_API_KEY for your Windows account." -ForegroundColor Green
    }
}

# 1c) Kaggle API token + username: lets scripts/kaggle_auto.py start the Kaggle jobs (data prep and LR sweep)
if ([Environment]::GetEnvironmentVariable("KAGGLE_API_TOKEN", "User")) {
    Write-Host "KAGGLE_API_TOKEN is already saved for your account." -ForegroundColor Green
} else {
    Write-Host "Opening Kaggle settings. Under 'API', expire the old token, then 'Create New Token' and copy it." -ForegroundColor Cyan
    Start-Process "https://www.kaggle.com/settings"
    $sec = Read-Host "Paste your NEW Kaggle API token here (typing is hidden), then press Enter" -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec)
    try { $kt = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr).Trim() }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
    if ($kt.Length -lt 20) { throw "That doesn't look like a Kaggle API token." }
    [Environment]::SetEnvironmentVariable("KAGGLE_API_TOKEN", $kt, "User")
    $env:KAGGLE_API_TOKEN = $kt
    Remove-Variable kt
    Write-Host "Saved KAGGLE_API_TOKEN for your Windows account." -ForegroundColor Green
}
if (-not [Environment]::GetEnvironmentVariable("KAGGLE_USERNAME", "User")) {
    $ku = (Read-Host "Your Kaggle username (shown on your Kaggle profile page)").Trim()
    [Environment]::SetEnvironmentVariable("KAGGLE_USERNAME", $ku, "User")
}
$env:KAGGLE_API_TOKEN = [Environment]::GetEnvironmentVariable("KAGGLE_API_TOKEN", "User")
$env:KAGGLE_USERNAME = [Environment]::GetEnvironmentVariable("KAGGLE_USERNAME", "User")

# 2) Check it works
& $py -c "from huggingface_hub import whoami; print('Logged in to Hugging Face as:', whoami()['name'])"
if ($LASTEXITCODE -ne 0) { throw "The token didn't work. Delete it with: [Environment]::SetEnvironmentVariable('HF_TOKEN',`$null,'User') and run this script again." }

# 3) Tests (~1 minute)
Write-Host "Running the tests..." -ForegroundColor Cyan
& $py -m pytest -q -p no:cacheprovider tests
if ($LASTEXITCODE -ne 0) { throw "Tests failed - see the output above." }

# 4) Upload the code
& $py scripts\push_code_to_hf.py
if ($LASTEXITCODE -ne 0) { throw "Code upload failed - see the output above." }

# 5) Check Kaggle access
& $py scripts\kaggle_auto.py check
if ($LASTEXITCODE -ne 0) { throw "Kaggle access failed. Is your phone number verified on Kaggle (Settings -> Phone verification)?" }

Write-Host ""
Write-Host "Setup is DONE. Open a new terminal so the saved environment variables are picked up." -ForegroundColor Green
Write-Host "Next: python scripts\kaggle_auto.py run prepare  (see docs/TECHNICAL.md for the full pipeline)"
