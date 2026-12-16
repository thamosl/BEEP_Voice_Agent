# Google Workspace OAuth2 Setup (Gmail, Calendar, Drive & YouTube)

This guide explains how to create Desktop OAuth2 credentials so the `google-workspace` MCP server can access Gmail, Google Calendar, Google Drive, and YouTube.

## 1. Create a Google Cloud Project
1. Open the [Google Cloud Console](https://console.cloud.google.com/).
2. Create a new project (for example, `Voice-Assistant`) or select an existing one.

## 2. Enable Required APIs
In **APIs & Services > Library**, search for and enable all four APIs:
- **Gmail API**
- **Google Calendar API**
- **Google Drive API**
- **YouTube Data API v3**

## 3. Configure the OAuth Consent Screen
1. Go to **Google Auth platform > Branding / Audience** (or **APIs & Services > OAuth consent screen**).
2. Choose **External** user type (unless using a Google Workspace organization).
3. Fill in the required app name and developer contact email.
4. Under **Scopes** (Data Access), add:
   - `https://www.googleapis.com/auth/gmail.readonly`
   - `https://www.googleapis.com/auth/calendar.events`
   - `https://www.googleapis.com/auth/drive.readonly`
   - `https://www.googleapis.com/auth/youtube.readonly`
5. Under **Test users**, add your own Google account email address (required while the app is in **Testing** mode).

## 4. Create Desktop OAuth Client Credentials
1. Go to **APIs & Services > Credentials** (or **Google Auth platform > Clients**).
2. Click **Create Credentials > OAuth client ID**.
3. Set **Application type** to **Desktop app** and give it a name (for example, `Assistant Desktop`).
4. Click **Create**, then **Download JSON**.
5. Save the downloaded file as:
   ```text
   config/credentials/credentials.json
   ```
   (Create the `config/credentials/` directory if it does not exist. It is already listed in `.gitignore` so secrets are never committed.)

## 5. First-Time Authorization & Scope Upgrades
On the first Gmail, Calendar, Drive, or YouTube tool call, the server opens your default browser for Google sign-in and caches the OAuth refresh token at:
```text
config/credentials/token.json
```
Subsequent runs refresh `token.json` automatically without prompting. If new scopes are added later (for example Drive or YouTube after an earlier Gmail/Calendar login), the server automatically detects missing scopes via `creds.has_scopes(SCOPES)` and launches the browser flow to re-authorize `token.json`.

### Optional Path Overrides
You can override default paths with environment variables if needed:
- `GOOGLE_CREDENTIALS_PATH`: path to `credentials.json`
- `GOOGLE_TOKEN_PATH`: path to `token.json`
