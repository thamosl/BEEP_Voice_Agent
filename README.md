# BEEP AI — Personal Voice & Multi-Tool Assistant

A real-time personal voice and web assistant powered by **Pipecat**, **Silero VAD**, **Deepgram STT**, **Groq** (`ChatGroq` + `GroqLLMService`), **Cartesia TTS**, **LangGraph**, and **FastMCP** servers—paired with a glassmorphic **BEEP AI** dashboard, guest free-trial gating, verified email/Google authentication, rate limiting, two-tier response caching, and per-user memory.

---

## Architecture

```mermaid
flowchart LR
    User["Mic (16kHz) / Web UI"] --> Pipeline["Pipecat + Silero VAD + Deepgram STT"]
    User --> Dashboard["FastAPI + WebSocket Dashboard (:8765)"]
    Pipeline --> LLM["LangGraphLLMService (Groq + HITL Gate)"]
    Dashboard --> LLM
    LLM --> Memory["UserMemoryManager + ResponseCache + RateLimiter"]
    Memory --> DB["SQLite WAL (data/assistant.db)"]
    LLM <-->|"stdio"| OS["os_browser MCP"]
    LLM <-->|"stdio"| GW["google_workspace MCP"]
    LLM <-->|"stdio"| WA["whatsapp MCP"]
    WA <-->|"HTTP :8787"| NodeBridge["WhatsApp Node Bridge (Baileys)"]
    LLM --> TTS["Cartesia TTS (sonic-3)"]
    TTS --> Speaker["Local Speakers (Interruption-Aware)"]
```

---

## Features

- **Low-Latency Voice Pipeline**: Microphone input -> Silero VAD (barge-in interruption support) -> Deepgram STT -> Groq LLM (`openai/gpt-oss-120b` / `qwen/qwen3.8-27b` with `reasoning_format="hidden"` and streaming `<think>` filtering) -> Cartesia TTS.
- **OS & Browser MCP Server (`os_browser`)**: Safely opens allowlisted URLs, web searches, Windows desktop/Store apps (`chrome`, `edge`, `whatsapp`, `spotify`, `vscode`, `notepad`, `calculator`, `explorer`, `terminal`), and web apps (`youtube`, `calendar`, `gmail`, `drive`, `instagram`, `github`).
- **Google Workspace MCP Server (`google_workspace`)**: OAuth2 integration for **Gmail**, **Google Calendar**, **Google Drive**, and **YouTube**.
- **WhatsApp MCP Server (`whatsapp`)**: Local Node.js `@whiskeysockets/baileys` bridge with SQLite storage and automatic startup when already QR-linked (`auth_info/creds.json`).
- **Human-in-the-Loop (HITL) Safety Guardrail**: Write/side-effect tools (`create_event`, `send_message`, `send_email`) pause for explicit confirmation (`"Yes, confirm"`) via voice or dashboard button before executing.
- **BEEP AI Live Dashboard**: Dark-navy glassmorphic UI with an audio-wave orb visualizer, live capability badges, conversation stream, quick actions, confirmation banner, live tool activity, and latency telemetry.
- **Guest Free Trial, Auth & Rate Limiting**:
  - Opens in **Guest Free Trial** mode (`TRIAL_QUERY_LIMIT=10`), automatically prompting **Continue with Google**, **Sign In**, or **Create Account** once exhausted.
  - Supports **6-digit email OTP verification** (via SMTP or local dev fallback) and **Google OAuth sign-in**.
  - Sliding-window per-user/per-IP rate limiting (`RATE_LIMIT_REQUESTS`, `AUTH_RATE_LIMIT_REQUESTS`).
- **Silent User Memory & Two-Tier Cache**: SQLite-backed L1/L2 `ResponseCache` and `UserMemoryManager` (user preferences, personal facts, and conversation history) working behind the scenes to ground replies in your own historical data.

---

## Prerequisites

- **Python 3.11+** and **[uv](https://docs.astral.sh/uv/)**
- **Node.js 18+** (Node 22+ recommended for built-in `node:sqlite` in the WhatsApp bridge)
- API keys for **Deepgram**, **Groq**, and **Cartesia** (voice mode; web-only chat requires **Groq**)
- Headphones recommended when running live microphone/speaker voice mode

---

## Quick Start

### 1. Clone & Install Dependencies

```powershell
git clone <your-repo-url>
cd Assistant
uv sync
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your API keys:

```powershell
Copy-Item .env.example .env
```

Minimum required keys in `.env`:

```env
DEEPGRAM_API_KEY=your_deepgram_api_key_here
GROQ_API_KEY=your_groq_api_key_here
CARTESIA_API_KEY=your_cartesia_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
GROQ_REASONING_MODEL=qwen/qwen3.8-27b
CARTESIA_MODEL=sonic-3
CARTESIA_VOICE_ID=47c38ca4-5f35-497b-b1a3-415245fb35e1
```

### 3. Optional Integrations

- **Gmail, Calendar, Drive & YouTube**: Save your Google Desktop OAuth JSON at `config/credentials/credentials.json` and follow [docs/google_oauth_setup.md](docs/google_oauth_setup.md).
- **WhatsApp**: Install bridge dependencies and scan the QR code once per [docs/whatsapp_setup.md](docs/whatsapp_setup.md):
  ```powershell
  cd src\assistant\bridges\whatsapp_node
  npm install
  node index.js
  ```
  Once `auth_info/creds.json` exists, `uv run assistant` automatically starts and manages the WhatsApp bridge on `127.0.0.1:8787`.

### 4. Run BEEP AI

Start the full voice assistant and live dashboard (`http://127.0.0.1:8765`):

```powershell
uv run assistant --verbose
```

Run in headless web-only mode (no mic/speakers required):

```powershell
uv run assistant --web-only
```

---

## CLI Options

| Flag | Description |
| --- | --- |
| `--simple` | Direct `GroqLLMService` voice chat without LangGraph or MCP tools |
| `--web-only` | Run the web dashboard + LangGraph/MCP agent without local audio hardware |
| `--no-dashboard` | Disable the FastAPI live telemetry dashboard server |
| `--dashboard-host` | Host interface for the dashboard (default: `127.0.0.1`) |
| `--dashboard-port` | Port for the dashboard (default: `8765`) |
| `--no-os-tools` | Disable OS & browser MCP tools (recommended when sharing a public tunnel) |
| `--user-email` | Default user email for voice memory and preferences |
| `--list-devices` | List local microphone/speaker device indices and exit |
| `--verbose` | Enable debug logging |

---

## MCP Tools Reference

| Server | Tools |
| --- | --- |
| `os_browser` ([os_browser.py](src/assistant/mcp_servers/os_browser.py)) | `open_url`, `search_web`, `launch_app` |
| `google_workspace` ([google_workspace.py](src/assistant/mcp_servers/google_workspace.py)) | `search_emails`, `get_email_body`, `list_events`, `create_event`, `search_drive_files`, `read_drive_file`, `search_youtube`, `list_my_youtube_playlists` |
| `whatsapp` ([whatsapp.py](src/assistant/mcp_servers/whatsapp.py)) | `list_chats`, `list_messages`, `search_contacts`, `send_message` |
| Agent Memory ([user_memory.py](src/assistant/memory/user_memory.py)) | `remember_user_preference`, `recall_user_data`, `get_recent_history` |

---

## Deployment

### Option 1: Hybrid HTTPS Tunnel (Windows + Cloudflare Tunnel / Tailscale Funnel)

Keep local voice, desktop app launching, SQLite, and the WhatsApp bridge running on Windows while exposing `http://127.0.0.1:8765` over HTTPS:

```powershell
# Terminal 1
uv run assistant --verbose

# Terminal 2
.\scripts\start_tunnel.ps1 -Provider cloudflare -Port 8765
```

See [docs/deployment_tunnel.md](docs/deployment_tunnel.md) for named custom domains, `PUBLIC_BASE_URL`, `SMTP_*` email verification, Google Web OAuth redirect URIs, and `--no-os-tools` security hardening.

### Option 2: Docker (Railway / Render / Fly.io / Cloud Run)

A [Dockerfile](Dockerfile) is included for stateful container hosts (runs `--web-only --no-os-tools` with persistent `/app/data` and `/app/config/credentials` directories):

```powershell
docker build -t beep-ai .
docker run --rm -p 8765:8765 --env-file .env beep-ai
```

*(Note: Serverless platforms such as Vercel do not run custom Docker containers, long-lived WebSockets, or persistent SQLite files.)*

---

## Project Structure

```text
├── Dockerfile
├── pyproject.toml
├── .env.example
├── docs/
│   ├── demo_script.md
│   ├── deployment_tunnel.md
│   ├── google_oauth_setup.md
│   └── whatsapp_setup.md
├── scripts/
│   └── start_tunnel.ps1
├── src/assistant/
│   ├── __init__.py                 # CLI entrypoint
│   ├── config.py                   # Pydantic settings & spoken prompt
│   ├── telemetry.py                # Latency & tool-call telemetry bus
│   ├── agent/
│   │   ├── graph.py                # MultiServerMCPManager & LangGraph ChatGroq agent
│   │   └── hitl.py                 # "Yes, confirm" write-action guardrail
│   ├── bridges/whatsapp_node/      # Node.js Baileys WhatsApp bridge
│   ├── dashboard/
│   │   ├── server.py               # FastAPI auth, trial, rate-limit, chat & WS server
│   │   └── static/index.html       # BEEP AI glassmorphic UI
│   ├── mcp_servers/
│   │   ├── os_browser.py           # OS & browser FastMCP server
│   │   ├── google_workspace.py     # Gmail, Calendar, Drive & YouTube FastMCP server
│   │   └── whatsapp.py             # WhatsApp FastMCP server
│   ├── memory/
│   │   ├── cache.py                # Two-tier L1/L2 per-user response cache
│   │   └── user_memory.py          # User preferences, personal facts & history
│   ├── storage/
│   │   ├── database.py             # SQLite WAL store & migrations
│   │   ├── auth.py                 # Email/password, OTP & Google OAuth user auth
│   │   ├── email_sender.py         # SMTP verification email helper
│   │   ├── rate_limit.py           # Sliding-window rate limiter
│   │   └── trial.py                # 10-query guest trial tracker
│   └── voice/
│       ├── langgraph_llm.py        # Custom Pipecat LLMService bridging LangGraph & TTS
│       └── pipeline.py             # Pipecat voice pipeline, observers & bridge lifecycle
└── tests/                          # Pytest unit & integration suite
```

---

## Testing

Run the full test suite:

```powershell
uv run pytest -v
```

*(If `assistant` is already running and locking `.venv/Scripts/assistant.exe` on Windows, run `uv run --no-sync pytest -v`.)*
