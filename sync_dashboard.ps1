# Pulls training metrics from the remote training box and rebuilds the dashboard.
# Run in any terminal and leave it open:
#   .\sync_dashboard.ps1 -RemoteHost root@<ip> -Port <ssh port>
# or set LLM65_SYNC_HOST and LLM65_SYNC_PORT once and run .\sync_dashboard.ps1
# Stop with Ctrl+C. The dashboard page (runs\index.html) auto-reloads itself.

param(
    [string]$RemoteHost = $env:LLM65_SYNC_HOST,   # user@host of the training box
    [string]$Port = $env:LLM65_SYNC_PORT          # its SSH port
)

if (-not $RemoteHost -or -not $Port) {
    Write-Error ("No training box given. Pass -RemoteHost user@host and -Port <ssh port>, " +
        "or set the environment variables LLM65_SYNC_HOST and LLM65_SYNC_PORT.")
    exit 1
}
$remote = $RemoteHost
$port = $Port
$run = "gptH-fulladdr"   # the run currently training

Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force "runs\$run" | Out-Null

while ($true) {
    scp -P $port -o StrictHostKeyChecking=no -q `
        "${remote}:/workspace/llm65/runs/$run/manifest.json" `
        "${remote}:/workspace/llm65/runs/$run/metrics.jsonl" `
        "runs\$run\" 2>$null
    python -m training.runs | Out-Null
    $stamp = Get-Date -Format HH:mm:ss
    Write-Host "$stamp synced $run"
    Start-Sleep -Seconds 120
}
