<#
.SYNOPSIS
Send an HMAC-SHA256 signed deploy signal to <DEPLOY_WEBHOOK_URL>/_deploy
or inspect the last deploy status.

.EXAMPLE
$env:DEPLOY_WEBHOOK_URL = "https://your-host.example.com"
$env:DEPLOY_WEBHOOK_SECRET = "your-long-secret"
.\scripts\trigger_deploy.ps1
.\scripts\trigger_deploy.ps1 -Status
#>
param(
    [string]$Url = $(if ($env:DEPLOY_WEBHOOK_URL) { $env:DEPLOY_WEBHOOK_URL } else { "http://localhost:8005" }),
    [string]$Secret = $env:DEPLOY_WEBHOOK_SECRET,
    [switch]$Status
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not $Secret) {
    throw "Set DEPLOY_WEBHOOK_SECRET env var or pass -Secret."
}

$base = $Url.TrimEnd("/")

if ($Status) {
    $resp = Invoke-RestMethod -Method Get -Uri "$base/_deploy/status" -Headers @{
        "X-Deploy-Token" = $Secret
    }
    $resp | ConvertTo-Json -Depth 5
    exit 0
}

$ts = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds().ToString()
$body = '{"trigger":"manual"}'
$signingInput = "$ts.$body"

$hmac = New-Object System.Security.Cryptography.HMACSHA256
$hmac.Key = [System.Text.Encoding]::UTF8.GetBytes($Secret)
$hashBytes = $hmac.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($signingInput))
$sig = "sha256=" + ([System.BitConverter]::ToString($hashBytes) -replace "-", "").ToLowerInvariant()

$resp = Invoke-RestMethod -Method Post -Uri "$base/_deploy" -ContentType "application/json" -Body $body -Headers @{
    "X-Deploy-Timestamp" = $ts
    "X-Deploy-Signature" = $sig
}
$resp | ConvertTo-Json -Depth 5
