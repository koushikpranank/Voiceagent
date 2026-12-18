# Voice Agent Platform (core)

A multi-tenant backend for AI phone agents that place and receive calls, log outcomes, and bill per connected second. Design details are in `docs/ARCHITECTURE.md`.

## What works today

- Tenants with hashed API keys and signed outcome webhooks
- AI employees: language, voice tier, script, calling window and timezone, concurrency, retries
- Lead intake: single, bulk, and the dispatch endpoint
- Compliance gate: calling windows in the recipient's timezone, DND registry, do-not-call status, retry spacing, attempt cap, campaign pause
- Carrier refusal auto-pauses the campaign
- Conversation loop with a pluggable LLM, TTS, and STT, plus tool calls (`book_appointment`)
- Per-second billing in integer paise, with an append-only ledger
- Outcome webhooks signed with HMAC-SHA256, retried on failure, with an attempt log
- Exotel outbound dialing adapter (endpoint paths need checking against your Exotel account)

## What is not built yet

- Real audio streaming. The call loop takes caller utterances as input; live STT and TTS streaming over Exotel's media websocket still needs to be written.
- Real speech and LLM vendors. Only offline mocks ship, so the voice quality per language is untested.
- Inbound call webhook handling and the Exotel status callback route.
- Dashboard, payments, CRM and WhatsApp connectors, and CSV upload endpoint.
- Real DND registry client and DLT template enforcement. The in-memory registry is a placeholder.
- A background worker. Dispatch currently runs when `POST /v1/dispatch` is called.

## Run it

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
pytest -q
```

Set `EXOTEL_ACCOUNT_SID`, `EXOTEL_API_KEY`, `EXOTEL_API_TOKEN`, `VA_CALLER_ID`, and `VA_CALLBACK_URL` to place real calls. Without them the mock telephony is used.

Calls are capped at four simultaneous calls per tenant across all campaigns and employees.

## Prerecorded Telugu campaigns with Bharat Voice AI

Run the updated Bharat Voice AI API on a separate local port, such as `8200`. Set `VA_BHARAT_URL=http://127.0.0.1:8200` and `VA_BHARAT_PROFILE_API_KEYS` to a JSON map from each SUMA workspace ID to its own Bharat operator credential in Voiceagent's ignored `.env`, then restart Voiceagent. The existing `VA_BHARAT_API_KEY` and `VA_BHARAT_MODEL_VERSION` are for the legacy stock API. The browser only uses the SUMA session.

In **Create Campaign**, select Telugu, a contact list, and an agent with a caller number. In **Script & Logic**, choose **Bharat Voice AI · Prerecorded Telugu**, select a saved voice profile, and enter a greeting with keypad instructions. Use **Generate preview**, listen, and select **Approve greeting**. The profile version and its exact rendered audio are saved with the campaign. Bharat applies the saved delivery controls and pronunciation rules, while SUMA requests 8 kHz mono WAV for phone playback. Keypad 1 records `said_yes` and keypad 2 records `said_no` in Call History. To enable local call recording playback, set `VA_RECORDINGS_DIR=recordings` before startup. To process queued campaigns, start `python -m app.services.dial_worker` against the same database.

Choose **Bharat Voice AI · Press 1 for live AI** to play the saved greeting first and continue with Gemini Live or OpenAI Realtime on the same call. Include the keypad instructions in the greeting. An early 1 is queued until the greeting ends. A 2 or no response ends the call without starting a live AI session. This mode uses the configured realtime provider and its voice. If Gemini fails during setup and OpenAI is configured, Voiceagent tries OpenAI. Call History combines the greeting, keypress, and live transcript, with outcome `live_unavailable` if neither live connection can start.

Expand **Tune this Bharat voice** to change pace, pitch, volume, pauses, sentence gaps, breath fillers, tone, EQ, compression, pronunciation rules or vocabulary for a campaign. Generate and approve a new preview after editing. **Save as new profile** copies the voice into the linked Bharat workspace. **Save new version** updates a custom profile using its selected revision. These two actions require a SUMA workspace admin and a linked Bharat operator or admin key. Use Bharat's partner API version `374cf4a` or newer for version-pinned synthesis.

## Compliance note

Before placing real calls in India you need DLT registration, DND/NDNC screening against the official registry, recorded consent for each list, and legal review. The code enforces the checks it can; the rest is a process requirement.

## Setting up a phone number

1. Create an Exotel account, complete KYC in Settings, then KYC / Company Details (1 to 3 business days; you need the company CIN, GST number, PAN, address proof, and a signatory ID).
2. In the Exotel dashboard, buy an ExoPhone. Virtual mobile numbers support outbound caller ID. Monthly rental applies.
3. Create a flow in App Bazaar with a stream applet pointing to `wss://<your-host>/v1/stream/{call_id}`. Copy the flow URL into `VA_EXOTEL_FLOW_URL`.
4. Assign the ExoPhone to an agent: `PUT /v1/employees/{id}/number` with `{"phone_number": "+91..."}`.
5. Set `EXOTEL_ACCOUNT_SID`, `EXOTEL_API_KEY`, `EXOTEL_API_TOKEN`, and `VA_EXOTEL_FLOW_URL`, then dispatch a test lead to your own phone.

Voice calls don't need DLT registration. DLT applies to SMS and WhatsApp templates. Calls still must respect DND and calling hours, which the compliance layer enforces.
