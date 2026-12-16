import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

import * as baileys from "@whiskeysockets/baileys";
import pino from "pino";
import qrcode from "qrcode-terminal";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const HOST = process.env.WHATSAPP_BRIDGE_HOST || "127.0.0.1";
const PORT = Number.parseInt(process.env.WHATSAPP_BRIDGE_PORT || "8787", 10);
const AUTH_DIR = path.resolve(
  process.env.WHATSAPP_AUTH_DIR || path.join(__dirname, "auth_info"),
);
const STORE_DIR = path.resolve(
  process.env.WHATSAPP_STORE_DIR || path.join(__dirname, "data"),
);
const SQLITE_DB_PATH = process.env.WHATSAPP_SQLITE_DB
  ? path.resolve(process.env.WHATSAPP_SQLITE_DB)
  : path.join(STORE_DIR, "whatsapp.db");
const JSON_STORE_PATH = path.join(STORE_DIR, "store.json");
const LOG_LEVEL = process.env.WHATSAPP_LOG_LEVEL || "warn";

fs.mkdirSync(AUTH_DIR, { recursive: true });
fs.mkdirSync(STORE_DIR, { recursive: true });
fs.mkdirSync(path.dirname(SQLITE_DB_PATH), { recursive: true });

const makeWASocket = baileys.makeWASocket ?? baileys.default;
const { DisconnectReason, fetchLatestBaileysVersion, useMultiFileAuthState } =
  baileys;

/**
 * Convert WhatsApp timestamp values (seconds, milliseconds, Long, or ISO string) to ISO-8601 UTC.
 */
function toIsoTimestamp(value) {
  if (!value) {
    return new Date().toISOString();
  }
  if (typeof value === "string") {
    const parsed = Date.parse(value);
    return Number.isNaN(parsed) ? new Date().toISOString() : new Date(parsed).toISOString();
  }
  const numeric = typeof value === "object" && typeof value.toNumber === "function"
    ? value.toNumber()
    : Number(value);
  if (!Number.isFinite(numeric) || numeric <= 0) {
    return new Date().toISOString();
  }
  const millis = numeric < 1e12 ? numeric * 1000 : numeric;
  return new Date(millis).toISOString();
}

/**
 * Extract readable text from a Baileys WAMessage payload.
 */
function extractMessageText(messageObj) {
  if (!messageObj || typeof messageObj !== "object") {
    return "";
  }
  const unwrapped =
    messageObj.ephemeralMessage?.message ||
    messageObj.viewOnceMessage?.message ||
    messageObj.viewOnceMessageV2?.message ||
    messageObj.documentWithCaptionMessage?.message ||
    messageObj;

  return (
    unwrapped.conversation ||
    unwrapped.extendedTextMessage?.text ||
    unwrapped.imageMessage?.caption ||
    unwrapped.videoMessage?.caption ||
    unwrapped.documentMessage?.caption ||
    unwrapped.buttonsResponseMessage?.selectedDisplayText ||
    unwrapped.listResponseMessage?.title ||
    ""
  ).trim();
}

/**
 * Extract digits from a JID or phone string.
 */
function extractPhone(jidOrPhone) {
  if (!jidOrPhone) {
    return "";
  }
  const localPart = String(jidOrPhone).split("@")[0].split(":")[0];
  return localPart.replace(/\D/g, "");
}

/**
 * Persistent store backed by Node's built-in node:sqlite when available,
 * with a zero-dependency JSON file fallback for older Node runtimes.
 */
class MessageStore {
  constructor() {
    this.backend = "json";
    this.db = null;
    this.data = { chats: {}, contacts: {}, messages: {} };
  }

  async init() {
    try {
      const { DatabaseSync } = await import("node:sqlite");
      this.db = new DatabaseSync(SQLITE_DB_PATH);
      this.db.exec(`
        PRAGMA journal_mode = WAL;
        CREATE TABLE IF NOT EXISTS chats (
          jid TEXT PRIMARY KEY,
          name TEXT NOT NULL DEFAULT '',
          last_message_time TEXT NOT NULL DEFAULT '',
          last_message_preview TEXT NOT NULL DEFAULT '',
          unread_count INTEGER NOT NULL DEFAULT 0,
          is_group INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS contacts (
          jid TEXT PRIMARY KEY,
          name TEXT NOT NULL DEFAULT '',
          notify TEXT NOT NULL DEFAULT '',
          phone TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS messages (
          id TEXT NOT NULL,
          chat_jid TEXT NOT NULL,
          sender TEXT NOT NULL DEFAULT '',
          sender_name TEXT NOT NULL DEFAULT '',
          content TEXT NOT NULL DEFAULT '',
          timestamp TEXT NOT NULL DEFAULT '',
          is_from_me INTEGER NOT NULL DEFAULT 0,
          media_type TEXT NOT NULL DEFAULT '',
          PRIMARY KEY (id, chat_jid)
        );
        CREATE INDEX IF NOT EXISTS idx_messages_chat_ts
          ON messages(chat_jid, timestamp DESC);
      `);
      this.backend = "sqlite";
    } catch {
      this.backend = "json";
      this._loadJson();
    }
  }

  _loadJson() {
    if (fs.existsSync(JSON_STORE_PATH)) {
      try {
        const raw = fs.readFileSync(JSON_STORE_PATH, "utf8");
        const parsed = JSON.parse(raw);
        this.data = {
          chats: parsed.chats || {},
          contacts: parsed.contacts || {},
          messages: parsed.messages || {},
        };
      } catch {
        this.data = { chats: {}, contacts: {}, messages: {} };
      }
    }
  }

  _saveJson() {
    const tmpPath = `${JSON_STORE_PATH}.tmp`;
    fs.writeFileSync(tmpPath, JSON.stringify(this.data, null, 2), "utf8");
    fs.renameSync(tmpPath, JSON_STORE_PATH);
  }

  upsertContact({ jid, name = "", notify = "" }) {
    if (!jid) return;
    const phone = extractPhone(jid);
    if (this.backend === "sqlite") {
      const existing = this.db
        .prepare("SELECT name, notify FROM contacts WHERE jid = ?")
        .get(jid);
      const nextName = name || existing?.name || notify || existing?.notify || phone;
      const nextNotify = notify || existing?.notify || "";
      this.db
        .prepare(
          `INSERT INTO contacts (jid, name, notify, phone)
           VALUES (?, ?, ?, ?)
           ON CONFLICT(jid) DO UPDATE SET
             name = CASE WHEN excluded.name != '' THEN excluded.name ELSE contacts.name END,
             notify = CASE WHEN excluded.notify != '' THEN excluded.notify ELSE contacts.notify END,
             phone = CASE WHEN excluded.phone != '' THEN excluded.phone ELSE contacts.phone END`,
        )
        .run(jid, nextName, nextNotify, phone);
      return;
    }

    const prev = this.data.contacts[jid] || {};
    this.data.contacts[jid] = {
      jid,
      name: name || prev.name || notify || prev.notify || phone,
      notify: notify || prev.notify || "",
      phone,
    };
    this._saveJson();
  }

  upsertChat({
    jid,
    name = "",
    lastMessageTime = "",
    lastMessagePreview = "",
    unreadCount = 0,
  }) {
    if (!jid) return;
    const isGroup = jid.endsWith("@g.us") ? 1 : 0;
    if (this.backend === "sqlite") {
      this.db
        .prepare(
          `INSERT INTO chats (jid, name, last_message_time, last_message_preview, unread_count, is_group)
           VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT(jid) DO UPDATE SET
             name = CASE WHEN excluded.name != '' THEN excluded.name ELSE chats.name END,
             last_message_time = CASE
               WHEN excluded.last_message_time > chats.last_message_time THEN excluded.last_message_time
               ELSE chats.last_message_time
             END,
             last_message_preview = CASE
               WHEN excluded.last_message_time >= chats.last_message_time AND excluded.last_message_preview != ''
               THEN excluded.last_message_preview
               ELSE chats.last_message_preview
             END,
             unread_count = COALESCE(excluded.unread_count, chats.unread_count)`,
        )
        .run(
          jid,
          name || extractPhone(jid) || jid,
          lastMessageTime,
          lastMessagePreview,
          unreadCount,
          isGroup,
        );
      return;
    }

    const prev = this.data.chats[jid] || {};
    const newer = !prev.last_message_time || lastMessageTime >= prev.last_message_time;
    this.data.chats[jid] = {
      jid,
      name: name || prev.name || extractPhone(jid) || jid,
      last_message_time: newer ? lastMessageTime || prev.last_message_time || "" : prev.last_message_time,
      last_message_preview:
        newer && lastMessagePreview ? lastMessagePreview : prev.last_message_preview || "",
      unread_count: unreadCount ?? prev.unread_count ?? 0,
      is_group: Boolean(isGroup),
    };
    this._saveJson();
  }

  upsertMessage({
    id,
    chatJid,
    sender = "",
    senderName = "",
    content = "",
    timestamp = "",
    isFromMe = false,
    mediaType = "",
  }) {
    if (!id || !chatJid) return;
    const ts = timestamp || new Date().toISOString();
    const fromMeInt = isFromMe ? 1 : 0;

    if (this.backend === "sqlite") {
      this.db
        .prepare(
          `INSERT INTO messages (id, chat_jid, sender, sender_name, content, timestamp, is_from_me, media_type)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(id, chat_jid) DO UPDATE SET
             content = CASE WHEN excluded.content != '' THEN excluded.content ELSE messages.content END,
             sender_name = CASE WHEN excluded.sender_name != '' THEN excluded.sender_name ELSE messages.sender_name END`,
        )
        .run(id, chatJid, sender, senderName, content, ts, fromMeInt, mediaType);
    } else {
      const key = `${chatJid}::${id}`;
      this.data.messages[key] = {
        id,
        chat_jid: chatJid,
        sender,
        sender_name: senderName,
        content,
        timestamp: ts,
        is_from_me: Boolean(isFromMe),
        media_type: mediaType,
      };
      this._saveJson();
    }

    this.upsertChat({
      jid: chatJid,
      name: !isFromMe && senderName ? senderName : "",
      lastMessageTime: ts,
      lastMessagePreview: content.slice(0, 140),
      unreadCount: 0,
    });
  }

  listChats(limit = 20) {
    const safeLimit = Math.min(Math.max(Number(limit) || 20, 1), 100);
    if (this.backend === "sqlite") {
      const rows = this.db
        .prepare(
          `SELECT c.jid,
                  COALESCE(NULLIF(c.name, ''), NULLIF(ct.name, ''), c.jid) AS name,
                  c.last_message_time,
                  c.last_message_preview,
                  c.unread_count,
                  c.is_group
           FROM chats c
           LEFT JOIN contacts ct ON c.jid = ct.jid
           ORDER BY c.last_message_time DESC
           LIMIT ?`,
        )
        .all(safeLimit);
      return rows.map((row) => ({
        jid: row.jid,
        name: row.name,
        last_message_time: row.last_message_time,
        last_message_preview: row.last_message_preview,
        unread_count: Number(row.unread_count || 0),
        is_group: Boolean(row.is_group),
      }));
    }

    return Object.values(this.data.chats)
      .sort((a, b) =>
        (b.last_message_time || "").localeCompare(a.last_message_time || ""),
      )
      .slice(0, safeLimit);
  }

  listMessages({ chatJid = null, limit = 5, query = null } = {}) {
    const safeLimit = Math.min(Math.max(Number(limit) || 5, 1), 100);
    const trimmedQuery = query ? String(query).trim() : "";

    if (this.backend === "sqlite") {
      const clauses = [];
      const params = [];
      if (chatJid) {
        clauses.push("m.chat_jid = ?");
        params.push(chatJid);
      }
      if (trimmedQuery) {
        clauses.push("(LOWER(m.content) LIKE ? OR LOWER(m.sender_name) LIKE ?)");
        const likeTerm = `%${trimmedQuery.toLowerCase()}%`;
        params.push(likeTerm, likeTerm);
      }
      const whereSql = clauses.length > 0 ? `WHERE ${clauses.join(" AND ")}` : "";
      params.push(safeLimit);
      const rows = this.db
        .prepare(
          `SELECT m.id, m.chat_jid, m.sender, m.sender_name, m.content, m.timestamp, m.is_from_me
           FROM messages m
           ${whereSql}
           ORDER BY m.timestamp DESC
           LIMIT ?`,
        )
        .all(...params);
      return rows.map((row) => ({
        id: row.id,
        chat_jid: row.chat_jid,
        sender_jid: row.sender,
        sender_name: row.sender_name,
        from_me: Boolean(row.is_from_me),
        timestamp: row.timestamp,
        text: row.content,
      }));
    }

    const qLower = trimmedQuery.toLowerCase();
    return Object.values(this.data.messages)
      .filter((msg) => {
        if (chatJid && msg.chat_jid !== chatJid) return false;
        if (qLower) {
          const hay = `${msg.content || ""} ${msg.sender_name || ""}`.toLowerCase();
          if (!hay.includes(qLower)) return false;
        }
        return true;
      })
      .sort((a, b) => (b.timestamp || "").localeCompare(a.timestamp || ""))
      .slice(0, safeLimit)
      .map((msg) => ({
        id: msg.id,
        chat_jid: msg.chat_jid,
        sender_jid: msg.sender,
        sender_name: msg.sender_name,
        from_me: Boolean(msg.is_from_me),
        timestamp: msg.timestamp,
        text: msg.content,
      }));
  }

  searchContacts(query) {
    const qLower = String(query || "").trim().toLowerCase();
    if (!qLower) return [];

    if (this.backend === "sqlite") {
      const likeTerm = `%${qLower}%`;
      const rows = this.db
        .prepare(
          `SELECT jid, name, notify, phone FROM contacts
           WHERE LOWER(name) LIKE ? OR LOWER(notify) LIKE ? OR phone LIKE ? OR LOWER(jid) LIKE ?
           UNION
           SELECT jid, name, '' AS notify, '' AS phone FROM chats
           WHERE LOWER(name) LIKE ? OR LOWER(jid) LIKE ?
           LIMIT 50`,
        )
        .all(likeTerm, likeTerm, likeTerm, likeTerm, likeTerm, likeTerm);

      const deduped = new Map();
      for (const row of rows) {
        if (!deduped.has(row.jid)) {
          deduped.set(row.jid, {
            jid: row.jid,
            name: row.name || row.notify || extractPhone(row.jid) || row.jid,
            phone: row.phone || extractPhone(row.jid),
          });
        }
      }
      return Array.from(deduped.values());
    }

    const results = new Map();
    for (const c of Object.values(this.data.contacts)) {
      const hay = `${c.name || ""} ${c.notify || ""} ${c.phone || ""} ${c.jid}`.toLowerCase();
      if (hay.includes(qLower)) {
        results.set(c.jid, {
          jid: c.jid,
          name: c.name || c.notify || c.phone || c.jid,
          phone: c.phone || extractPhone(c.jid),
        });
      }
    }
    for (const chat of Object.values(this.data.chats)) {
      const hay = `${chat.name || ""} ${chat.jid}`.toLowerCase();
      if (hay.includes(qLower) && !results.has(chat.jid)) {
        results.set(chat.jid, {
          jid: chat.jid,
          name: chat.name || extractPhone(chat.jid) || chat.jid,
          phone: extractPhone(chat.jid),
        });
      }
    }
    return Array.from(results.values()).slice(0, 50);
  }

  resolveRecipientJid(recipient) {
    const trimmed = String(recipient || "").trim();
    if (!trimmed) {
      throw new Error("Recipient must not be empty.");
    }
    if (trimmed.includes("@")) {
      return trimmed;
    }
    // Phone number form (+1 555-123-4567 -> 15551234567@s.whatsapp.net)
    if (/^[+\d\s().-]+$/.test(trimmed)) {
      const digits = trimmed.replace(/\D/g, "");
      if (digits.length >= 7) {
        return `${digits}@s.whatsapp.net`;
      }
    }
    const matches = this.searchContacts(trimmed);
    const exact = matches.find(
      (c) => (c.name || "").toLowerCase() === trimmed.toLowerCase(),
    );
    if (exact) {
      return exact.jid;
    }
    if (matches.length === 1) {
      return matches[0].jid;
    }
    if (matches.length > 1) {
      const names = matches.slice(0, 5).map((m) => `${m.name} (${m.jid})`).join(", ");
      throw new Error(`Ambiguous recipient "${trimmed}". Matches: ${names}`);
    }
    throw new Error(
      `Could not resolve recipient "${trimmed}". Provide a phone number with country code, a WhatsApp JID, or a known contact name.`,
    );
  }

  getStats() {
    if (this.backend === "sqlite") {
      const chatsCount = this.db.prepare("SELECT COUNT(*) AS c FROM chats").get().c;
      const contactsCount = this.db.prepare("SELECT COUNT(*) AS c FROM contacts").get().c;
      const messagesCount = this.db.prepare("SELECT COUNT(*) AS c FROM messages").get().c;
      return {
        chats_count: chatsCount,
        contacts_count: contactsCount,
        messages_count: messagesCount,
      };
    }
    return {
      chats_count: Object.keys(this.data.chats).length,
      contacts_count: Object.keys(this.data.contacts).length,
      messages_count: Object.keys(this.data.messages).length,
    };
  }

  close() {
    if (this.db) {
      this.db.close();
      this.db = null;
    }
  }
}

const store = new MessageStore();
let sock = null;
let connectionState = "disconnected";
let reconnectTimer = null;

async function startWhatsApp() {
  const { state, saveCreds } = await useMultiFileAuthState(AUTH_DIR);
  const { version } = await fetchLatestBaileysVersion();
  const logger = pino({ level: LOG_LEVEL });

  sock = makeWASocket({
    version,
    auth: state,
    logger,
    printQRInTerminal: false,
    syncFullHistory: false,
  });

  sock.ev.on("creds.update", saveCreds);

  sock.ev.on("connection.update", (update) => {
    const { connection, lastDisconnect, qr } = update;
    if (qr) {
      connectionState = "qr";
      console.log("\n=== Scan this QR code in WhatsApp -> Linked Devices ===");
      qrcode.generate(qr, { small: true });
    }
    if (connection === "open") {
      connectionState = "open";
      console.log("[whatsapp-bridge] Connected to WhatsApp.");
    } else if (connection === "close") {
      connectionState = "close";
      const statusCode = lastDisconnect?.error?.output?.statusCode;
      const shouldReconnect = statusCode !== DisconnectReason.loggedOut;
      console.warn(
        `[whatsapp-bridge] Connection closed (code=${statusCode ?? "unknown"}). Reconnect=${shouldReconnect}`,
      );
      if (shouldReconnect) {
        clearTimeout(reconnectTimer);
        reconnectTimer = setTimeout(() => {
          startWhatsApp().catch((err) =>
            console.error("[whatsapp-bridge] Reconnect failed:", err),
          );
        }, 3000);
      } else {
        console.error(
          `[whatsapp-bridge] Logged out. Delete "${AUTH_DIR}" and restart to scan a new QR code.`,
        );
      }
    }
  });

  sock.ev.on("messaging-history.set", ({ chats = [], contacts = [], messages = [] }) => {
    for (const contact of contacts) {
      store.upsertContact({
        jid: contact.id,
        name: contact.name || contact.verifiedName || "",
        notify: contact.notify || "",
      });
    }
    for (const chat of chats) {
      store.upsertChat({
        jid: chat.id,
        name: chat.name || "",
        lastMessageTime: chat.conversationTimestamp
          ? toIsoTimestamp(chat.conversationTimestamp)
          : "",
        unreadCount: chat.unreadCount || 0,
      });
    }
    for (const msg of messages) {
      const chatJid = msg.key?.remoteJid;
      const msgId = msg.key?.id;
      const text = extractMessageText(msg.message);
      if (chatJid && msgId && text) {
        store.upsertMessage({
          id: msgId,
          chatJid,
          sender: msg.key?.participant || chatJid,
          senderName: msg.pushName || "",
          content: text,
          timestamp: toIsoTimestamp(msg.messageTimestamp),
          isFromMe: Boolean(msg.key?.fromMe),
        });
      }
    }
  });

  sock.ev.on("contacts.upsert", (contacts) => {
    for (const contact of contacts) {
      store.upsertContact({
        jid: contact.id,
        name: contact.name || contact.verifiedName || "",
        notify: contact.notify || "",
      });
    }
  });

  sock.ev.on("contacts.update", (updates) => {
    for (const contact of updates) {
      if (contact.id) {
        store.upsertContact({
          jid: contact.id,
          name: contact.name || contact.verifiedName || "",
          notify: contact.notify || "",
        });
      }
    }
  });

  sock.ev.on("chats.upsert", (chats) => {
    for (const chat of chats) {
      store.upsertChat({
        jid: chat.id,
        name: chat.name || "",
        lastMessageTime: chat.conversationTimestamp
          ? toIsoTimestamp(chat.conversationTimestamp)
          : "",
        unreadCount: chat.unreadCount || 0,
      });
    }
  });

  sock.ev.on("messages.upsert", ({ messages = [] }) => {
    for (const msg of messages) {
      const chatJid = msg.key?.remoteJid;
      const msgId = msg.key?.id;
      if (!chatJid || !msgId || chatJid === "status@broadcast") {
        continue;
      }
      const text = extractMessageText(msg.message);
      if (!text) {
        continue;
      }
      store.upsertMessage({
        id: msgId,
        chatJid,
        sender: msg.key?.participant || chatJid,
        senderName: msg.pushName || "",
        content: text,
        timestamp: toIsoTimestamp(msg.messageTimestamp),
        isFromMe: Boolean(msg.key?.fromMe),
      });
    }
  });
}

function sendJson(res, statusCode, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": Buffer.byteLength(body),
  });
  res.end(body);
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on("data", (chunk) => {
      size += chunk.length;
      if (size > 1_048_576) {
        reject(new Error("Request body too large."));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => {
      try {
        const text = Buffer.concat(chunks).toString("utf8");
        resolve(text ? JSON.parse(text) : {});
      } catch {
        reject(new Error("Invalid JSON body."));
      }
    });
    req.on("error", reject);
  });
}

function createHttpServer() {
  return http.createServer(async (req, res) => {
    const reqUrl = new URL(req.url || "/", `http://${HOST}:${PORT}`);
    const pathname = reqUrl.pathname;

    try {
      if (req.method === "GET" && pathname === "/health") {
        const stats = store.getStats();
        return sendJson(res, 200, {
          status: "ok",
          connected: connectionState === "open",
          connection: connectionState,
          store_backend: store.backend,
          store_path: store.backend === "sqlite" ? SQLITE_DB_PATH : JSON_STORE_PATH,
          ...stats,
        });
      }

      if (req.method === "GET" && pathname === "/chats") {
        const limit = reqUrl.searchParams.get("limit") || "20";
        const chats = store.listChats(limit);
        return sendJson(res, 200, { chats });
      }

      if (req.method === "GET" && pathname === "/messages") {
        const chatJid = reqUrl.searchParams.get("chat_jid");
        const limit = reqUrl.searchParams.get("limit") || "5";
        const query = reqUrl.searchParams.get("query");
        const messages = store.listMessages({ chatJid, limit, query });
        return sendJson(res, 200, { messages });
      }

      if (req.method === "GET" && pathname === "/contacts") {
        const query = reqUrl.searchParams.get("query") || "";
        if (!query.trim()) {
          return sendJson(res, 400, { error: "Missing required query parameter: query" });
        }
        const contacts = store.searchContacts(query);
        return sendJson(res, 200, { contacts });
      }

      if (
        req.method === "POST" &&
        (pathname === "/send" || pathname === "/api/send")
      ) {
        const body = await readJsonBody(req);
        const recipient = String(body.recipient || "").trim();
        const message = String(body.message || "");
        if (!recipient || !message.trim()) {
          return sendJson(res, 400, {
            error: "Both 'recipient' and 'message' are required.",
          });
        }
        if (!sock || connectionState !== "open") {
          return sendJson(res, 503, {
            error:
              "WhatsApp client is not connected yet. Scan the QR code in the bridge terminal.",
          });
        }

        let targetJid;
        try {
          targetJid = store.resolveRecipientJid(recipient);
        } catch (err) {
          return sendJson(res, 400, { error: err.message });
        }

        const sent = await sock.sendMessage(targetJid, { text: message });
        const messageId = sent?.key?.id || `local-${Date.now()}`;
        store.upsertMessage({
          id: messageId,
          chatJid: targetJid,
          sender: sock.user?.id || "me",
          senderName: sock.user?.name || "Me",
          content: message,
          timestamp: new Date().toISOString(),
          isFromMe: true,
        });

        return sendJson(res, 200, {
          success: true,
          message_id: messageId,
          recipient_jid: targetJid,
          status: "sent",
        });
      }

      return sendJson(res, 404, { error: `Not found: ${req.method} ${pathname}` });
    } catch (err) {
      return sendJson(res, 500, {
        error: err instanceof Error ? err.message : String(err),
      });
    }
  });
}

async function main() {
  await store.init();
  const server = createHttpServer();

  server.listen(PORT, HOST, () => {
    console.log(
      `[whatsapp-bridge] HTTP API listening on http://${HOST}:${PORT} (store=${store.backend})`,
    );
  });

  await startWhatsApp();

  const shutdown = () => {
    clearTimeout(reconnectTimer);
    server.close(() => {
      store.close();
      process.exit(0);
    });
  };
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
}

main().catch((err) => {
  console.error("[whatsapp-bridge] Fatal startup error:", err);
  process.exit(1);
});
