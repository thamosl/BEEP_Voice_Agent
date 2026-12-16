# 60-Second Voice Assistant Demo Script

This demo showcases the low-latency voice loop (**Deepgram Nova-3 + Groq + Cartesia Sonic-3**), **LangGraph + MCP tools** (Chrome/OS, Gmail, Google Calendar, WhatsApp), **Human-in-the-Loop (`"Yes, confirm"`) guardrails**, and the **live telemetry dashboard**.

---

## Pre-Demo Checklist (~2 minutes before presenting)

1. **Verify `.env` keys**: `DEEPGRAM_API_KEY`, `GROQ_API_KEY`, `CARTESIA_API_KEY`, and `GROQ_MODEL=openai/gpt-oss-120b`.
2. **Google Workspace OAuth** (optional if demoing Gmail/Calendar): ensure `config/credentials/credentials.json` (and/or `token.json`) exists per [`docs/google_oauth_setup.md`](google_oauth_setup.md).
3. **WhatsApp Bridge** (optional if demoing WhatsApp): in a separate terminal, start the local Node bridge (`node src/assistant/bridges/whatsapp_node/index.js`) and scan the QR code per [`docs/whatsapp_setup.md`](whatsapp_setup.md).
4. **Launch the Assistant + Dashboard**:
   ```powershell
   uv run --no-sync assistant
   ```
   *(Optional flags: `--simple` for direct Groq chat without tools, `--no-dashboard`, `--dashboard-port 8765`, `--list-devices`, `--verbose`.)*
5. **Open the Dashboard**: open `http://127.0.0.1:8765` in a floating browser window beside your terminal.

---

## 60-Second Live Walkthrough

| Time | Capability | What You Say | What Happens (Voice + Dashboard) |
| :--- | :--- | :--- | :--- |
| **0:00 – 0:12** | **OS & Chrome MCP** *(read/action)* | *"Search Google for Pipecat voice AI documentation."* | `search_web` pill flashes `RUNNING` -> `DONE`. Chrome opens the Google search page; assistant confirms concisely in spoken text. |
| **0:12 – 0:25** | **Gmail + Calendar MCP** *(read)* | *"Check my latest emails for anything urgent, and tell me what's on my calendar today."* | `search_emails` and `list_events` run; assistant reads a crisp 1–2 sentence spoken summary without markdown or `<think>` tokens. |
| **0:25 – 0:42** | **Calendar Write + HITL Guardrail** | *"Schedule a 30-minute project sync tomorrow at 10 AM."* | `create_event` is intercepted **before** execution. Dashboard shows `AWAITING_CONFIRM` pill and the **HITL confirmation banner**. Assistant asks you to say `"Yes, confirm"`. |
| **0:42 – 0:48** | **Explicit Voice Confirmation** | *"Yes, confirm."* | Guardrail executes `create_event` immediately, clears the HITL banner, marks the tool `DONE`, and confirms the event is booked. |
| **0:48 – 0:60** | **WhatsApp Read/Write + Latency Review** | *"Send a WhatsApp message to Alex saying I'll join in five minutes."* -> *"Yes, confirm."* | `send_message` pauses for `"Yes, confirm"`, sends via the local Baileys bridge, and the dashboard updates per-turn **STT / LLM / Tool / TTS / Total** latency bars. |

---

## Quick Troubleshooting

- **Missing credentials / offline bridge**: Unready MCP servers (`google_workspace` without credentials or `whatsapp` with bridge offline) are skipped gracefully at startup so Chrome/OS tools and voice chat keep working.
- **Wrong mic/speaker**: Run `uv run --no-sync assistant --list-devices` and set `INPUT_DEVICE_INDEX` / `OUTPUT_DEVICE_INDEX` in `.env`.
- **Voice-only baseline**: Run `uv run --no-sync assistant --simple` to bypass LangGraph/MCP and speak directly with `GroqLLMService`.
