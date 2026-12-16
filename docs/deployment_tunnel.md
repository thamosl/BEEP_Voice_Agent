winget ins# Hybrid HTTPS Tunnel Deployment Guide

This guide explains how to expose the **BEEP AI** dashboard (`127.0.0.1:8765`) over HTTPS so external users can access it remotely without exposing open router ports or disabling TLS.

> [!IMPORTANT]
> Keep the assistant bound to loopback (`DASHBOARD_HOST=127.0.0.1`, `DASHBOARD_PORT=8765`) and let the tunnel terminate TLS and forward `X-Forwarded-Proto` / `X-Forwarded-For` / `CF-Connecting-IP` headers (`TRUST_PROXY_HEADERS=true`).

---

## 1. Security Checklist Before Sharing Publicly

When sharing your tunneled URL outside localhost:

1. **Disable local OS/App execution tools** so remote guests cannot launch local Windows programs or open browser tabs on your machine:
   - Set `ENABLE_OS_TOOLS=false` in `.env`, **or** pass `--no-os-tools` on the CLI.
2. **Never leak local OTP verification codes in HTTP responses**:
   - Set `HIDE_DEV_VERIFICATION_CODE=true` in `.env` (also suppressed automatically when `PUBLIC_BASE_URL` is set without SMTP).
   - Configure real SMTP credentials (`SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM`) so new users receive their 6-digit verification code by email.
3. **Optional headless hosting (no mic/speakers required)**:
   - Run with `--web-only` to serve the Web UI + LangGraph + MCP agents without initializing local audio hardware.

---

## 2. Option A: Cloudflare Quick Tunnel (`trycloudflare.com`)

Best for quick demos and temporary testing (no Cloudflare account required).

### Install `cloudflared`

```powershell
winget install Cloudflare.cloudflared
```

Reopen PowerShell so `cloudflared` is on `PATH`.

### Start Assistant + Tunnel

Terminal 1 (start BEEP AI safely for remote access):

```powershell
uv run assistant --web-only --no-os-tools
```

Terminal 2 (start the quick tunnel):

```powershell
.\scripts\start_tunnel.ps1 -Provider cloudflare -Port 8765
```

`cloudflared` prints a temporary public URL such as `https://random-words.trycloudflare.com`.

> [!NOTE]
> Quick Tunnel URLs change on every restart, so Google OAuth redirect URIs would need updating each time. For stable Google Sign-In, use a **Named Cloudflare Tunnel** or **Tailscale Funnel** below.

---

## 3. Option B: Named Custom Domain Cloudflare Tunnel

Best for persistent deployment with a stable `https://assistant.yourdomain.com` URL and Google Sign-In.

1. **Authenticate `cloudflared`**:
   ```powershell
   cloudflared tunnel login
   ```
2. **Create a named tunnel** (example name `beep-ai`):
   ```powershell
   cloudflared tunnel create beep-ai
   ```
3. **Route a DNS subdomain to the tunnel**:
   ```powershell
   cloudflared tunnel route dns beep-ai assistant.yourdomain.com
   ```
4. **Configure `.env`**:
   ```env
   PUBLIC_BASE_URL=https://assistant.yourdomain.com
   DASHBOARD_HOST=127.0.0.1
   DASHBOARD_PORT=8765
   TRUST_PROXY_HEADERS=true
   HIDE_DEV_VERIFICATION_CODE=true
   ENABLE_OS_TOOLS=false
   ```
5. **Run the assistant and named tunnel**:
   ```powershell
   # Terminal 1
   uv run assistant --web-only --no-os-tools

   # Terminal 2
   .\scripts\start_tunnel.ps1 -Provider cloudflare -Port 8765 -TunnelName beep-ai
   ```

---

## 4. Option C: Tailscale Funnel

Best if you already use Tailscale and want a stable `https://<machine>.<tailnet>.ts.net` URL with zero domain setup.

1. **Install Tailscale**:
   ```powershell
   winget install Tailscale.Tailscale
   ```
2. Sign in to Tailscale and enable **HTTPS Certificates** and **Funnel** in the Tailscale admin console.
3. Set `PUBLIC_BASE_URL=https://<machine>.<tailnet>.ts.net` (and `HIDE_DEV_VERIFICATION_CODE=true`, `ENABLE_OS_TOOLS=false`) in `.env`.
4. **Start the assistant and Funnel**:
   ```powershell
   # Terminal 1
   uv run assistant --web-only --no-os-tools

   # Terminal 2
   .\scripts\start_tunnel.ps1 -Provider tailscale -Port 8765
   ```

---

## 5. Google Cloud Console Web OAuth Setup ("Continue with Google")

For **Continue with Google** login in the BEEP AI UI:

1. Open [Google Cloud Console -> APIs & Services -> Credentials](https://console.cloud.google.com/apis/credentials).
2. Create (or open) an **OAuth 2.0 Client ID** of type **Web application**.
3. Under **Authorized JavaScript origins**, add:
   - `https://<your-domain>` (e.g. `https://assistant.yourdomain.com`)
4. Under **Authorized redirect URIs**, add:
   - `https://<your-domain>/api/auth/google/callback`
   - (Optional for local testing: `http://127.0.0.1:8765/api/auth/google/callback`)
5. Set the client credentials in `.env` (or place the Web client JSON in `config/credentials/credentials.json`):
   ```env
   PUBLIC_BASE_URL=https://<your-domain>
   GOOGLE_OAUTH_CLIENT_ID=<your-web-client-id>
   GOOGLE_OAUTH_CLIENT_SECRET=<your-web-client-secret>
   ```

---

## 6. SMTP Email Verification Setup

When `HIDE_DEV_VERIFICATION_CODE=true` (recommended for public tunnels), configure an SMTP relay (for example, Gmail App Password, Resend, Brevo, or Postmark) in `.env`:

```env
HIDE_DEV_VERIFICATION_CODE=true
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=your-sender@gmail.com
SMTP_PASSWORD=your-16-char-app-password
SMTP_FROM="BEEP AI <your-sender@gmail.com>"
```

When configured, `POST /api/auth/register` and `POST /api/auth/resend-verification` email the 6-digit OTP to the user without returning `dev_verification_code` in the API response.
