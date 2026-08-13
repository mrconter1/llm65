# Pulls gptD training metrics from the Vast box and rebuilds the dashboard.
# Run in any terminal and leave it open:  .\sync_dashboard.ps1
# Stop with Ctrl+C. The dashboard page (runs\index.html) auto-reloads itself.

$remote = "root@180.189.55.43"
$port = 21277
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
