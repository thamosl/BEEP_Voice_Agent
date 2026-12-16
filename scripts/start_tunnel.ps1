<#
.SYNOPSIS
    Launch a local HTTPS reverse tunnel for the BEEP AI dashboard.

.DESCRIPTION
    Exposes the local dashboard server (default http://127.0.0.1:8765) over HTTPS
    using Cloudflare Tunnel (quick or named) or Tailscale Funnel.

.EXAMPLE
    .\scripts\start_tunnel.ps1
    Starts a Cloudflare Quick Tunnel (*.trycloudflare.com) to 127.0.0.1:8765.

.EXAMPLE
    .\scripts\start_tunnel.ps1 -Provider cloudflare -Port 8765 -TunnelName beep-ai
    Starts a pre-configured named Cloudflare Tunnel.

.EXAMPLE
    .\scripts\start_tunnel.ps1 -Provider tailscale -Port 8765
    Exposes port 8765 over HTTPS via Tailscale Funnel.
#>
[CmdletBinding()]
param(
    [ValidateSet("cloudflare", "tailscale")]
    [string]$Provider = "cloudflare",

    [ValidateRange(1, 65535)]
    [int]$Port = 8765,

    [string]$TunnelName = ""
)

$ErrorActionPreference = "Stop"
$TargetUrl = "http://127.0.0.1:$Port"

if ($Provider -eq "cloudflare") {
    $cmd = Get-Command cloudflared -ErrorAction SilentlyContinue
    if (-not $cmd) {
        Write-Host ""
        Write-Host "cloudflared is not installed or not on PATH." -ForegroundColor Red
        Write-Host "Install it on Windows using winget:" -ForegroundColor Yellow
        Write-Host "  winget install Cloudflare.cloudflared" -ForegroundColor Cyan
        Write-Host "Then reopen your terminal and re-run .\scripts\start_tunnel.ps1" -ForegroundColor Yellow
        exit 1
    }

    Write-Host "Starting Cloudflare Tunnel -> $TargetUrl" -ForegroundColor Cyan
    if ([string]::IsNullOrWhiteSpace($TunnelName)) {
        Write-Host "Mode: Quick Tunnel (look for the https://*.trycloudflare.com URL below)" -ForegroundColor DarkCyan
        Write-Host "Security tip: When sharing publicly, run assistant with --no-os-tools (or ENABLE_OS_TOOLS=false) and HIDE_DEV_VERIFICATION_CODE=true." -ForegroundColor Yellow
        & $cmd.Source tunnel --url $TargetUrl
    }
    else {
        Write-Host "Mode: Named Tunnel ($TunnelName)" -ForegroundColor DarkCyan
        Write-Host "Ensure PUBLIC_BASE_URL in .env matches your custom domain and Google OAuth redirect URI is set to https://<domain>/api/auth/google/callback" -ForegroundColor Yellow
        & $cmd.Source tunnel run --url $TargetUrl $TunnelName
    }
    exit $LASTEXITCODE
}

if ($Provider -eq "tailscale") {
    $cmd = Get-Command tailscale -ErrorAction SilentlyContinue
    if (-not $cmd) {
        Write-Host ""
        Write-Host "tailscale is not installed or not on PATH." -ForegroundColor Red
        Write-Host "Install it on Windows using winget:" -ForegroundColor Yellow
        Write-Host "  winget install Tailscale.Tailscale" -ForegroundColor Cyan
        Write-Host "Then sign in to Tailscale, enable Funnel on your tailnet, and re-run .\scripts\start_tunnel.ps1 -Provider tailscale" -ForegroundColor Yellow
        exit 1
    }

    Write-Host "Starting Tailscale Funnel -> $TargetUrl" -ForegroundColor Cyan
    Write-Host "Security tip: When sharing publicly, run assistant with --no-os-tools (or ENABLE_OS_TOOLS=false) and HIDE_DEV_VERIFICATION_CODE=true." -ForegroundColor Yellow
    & $cmd.Source funnel $Port
    exit $LASTEXITCODE
}
