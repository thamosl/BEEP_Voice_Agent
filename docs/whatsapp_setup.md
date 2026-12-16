# WhatsApp Bridge & MCP Setup Guide

This project uses a lightweight local **Node.js WhatsApp Web bridge** (`@whiskeysockets/baileys` + `qrcode-terminal`) so you can link WhatsApp on Windows without installing Go. It also optionally supports reading a `lharries/whatsapp-mcp` SQLite database via environment variables.

## Prerequisites

- **Node.js 18+** (Node 22.5+/24 recommended — uses built-in `node:sqlite` for zero-build SQLite persistence; older Node versions automatically fall back to a JSON file store).
- **npm** (bundled with Node.js).
- WhatsApp installed on your phone.

## 1. Install Bridge Dependencies

```powershell
cd src\assistant\bridges\whatsapp_node
npm install
```

## 2. Start the Local WhatsApp Bridge & Scan QR

```powershell
node index.js
```

On first launch, a QR code is printed in the terminal:

1. Open **WhatsApp** on your phone.
2. Go to **Settings -> Linked Devices -> Link a Device**.
3. Scan the QR code displayed in the terminal.
4. Wait until you see `[whatsapp-bridge] Connected to WhatsApp.`

Session credentials are saved under `src/assistant/bridges/whatsapp_node/auth_info/` and messages/chats are persisted in `src/assistant/bridges/whatsapp_node/data/whatsapp.db` (or `store.json` on Node <22.5).

## 3. Verify the Bridge HTTP API

By default the bridge listens on `http://127.0.0.1:8787`:

- `GET /health` — connection status and stored chat/contact/message counts
- `GET /chats?limit=20` — recent chats sorted by latest activity
- `GET /messages?chat_jid=...&limit=5&query=...` — recent messages (filterable by chat JID and/or text query)
- `GET /contacts?query=...` — search contacts/chats by name, phone, or JID
- `POST /send` (and alias `POST /api/send`) — JSON body `{"recipient": "<phone, JID, or contact name>", "message": "..."}`

Quick health check in PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8787/health
```

## 4. Environment Variables (Optional)

Add any overrides to `.env` if you change defaults:

| Variable | Default | Description |
| --- | --- | --- |
| `WHATSAPP_BRIDGE_URL` | `http://127.0.0.1:8787` | Base URL used by `src/assistant/mcp_servers/whatsapp.py` |
| `WHATSAPP_BRIDGE_HOST` | `127.0.0.1` | Bind host for the Node.js HTTP bridge |
| `WHATSAPP_BRIDGE_PORT` | `8787` | Bind port for the Node.js HTTP bridge |
| `WHATSAPP_AUTH_DIR` | `./auth_info` | Directory storing Baileys multi-file session state |
| `WHATSAPP_STORE_DIR` | `./data` | Directory storing local `whatsapp.db` / `store.json` |
| `WHATSAPP_SQLITE_DB` | *(unset)* | Optional path to a `lharries/whatsapp-mcp` `messages.db` (or custom SQLite DB) for direct read queries in the Python MCP server |

## 5. Run the Python FastMCP Server (Stdio)

From the repository root:

```powershell
uv run python -m assistant.mcp_servers.whatsapp
```

Exposed MCP tools:
- `list_chats(limit=20)`
- `list_messages(chat_jid=None, limit=5, query=None)`
- `search_contacts(query)`
- `send_message(recipient, message)`

## Troubleshooting

- **Bridge not reachable error:** Ensure `node index.js` is running in `src/assistant/bridges/whatsapp_node` and `WHATSAPP_BRIDGE_URL` matches its host/port.
- **Logged out / QR expired:** Stop the bridge, delete `src/assistant/bridges/whatsapp_node/auth_info`, and re-run `node index.js` to scan a fresh QR code.
- **Port 8787 already in use:** Set `WHATSAPP_BRIDGE_PORT=8788` for `node index.js` and `WHATSAPP_BRIDGE_URL=http://127.0.0.1:8788` for the Python MCP server.
