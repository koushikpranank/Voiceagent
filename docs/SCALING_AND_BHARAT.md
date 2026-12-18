# Scaling and offline Bharat integration

## Track 1 files

- `app/services/scheduler.py`: required tenant scope, tenant-matched employee/campaign checks, shared durable claims.
- `app/services/dial_queue.py`, `app/services/dial_worker.py`: persisted tenant enablement, unique lead attempts, committed capacity reservations, provider reconciliation, independent worker entrypoint.
- `app/dashboard.py`, `app/dashboard_ops.py`, `app/main.py`: scoped dispatch callers, queue start/stop, shared reservations for single calls, callback capture of actual Plivo CallUUID.
- `app/services/call_history.py`, `app/suma.html`: bounded summary pages and transcript detail loading.
- `app/services/recording_store.py`, `app/streaming/call_recorder.py`, `app/services/postcall.py`: private S3-compatible storage, local fallback, atomic local writes, bounded storage workers.
- `app/models.py`, `app/db.py`, `app/config.py`, `app/providers/base.py`, `app/providers/plivo.py`, `requirements.txt`: schema, configuration, outcome uncertainty and provider lookup.

## Track 2 files

- `app/providers/bharat.py`: isolated HTTP connection limits, overall request deadline, nonwaiting admission gate, shared per-service circuit breaker, bounded WAV conversion and post-call transcription chunks.
- `app/dashboard_ops.py`: deterministic greeting preview cache and tenant-scoped approval/playback.
- `app/streaming/ws.py`: recorded greeting eligibility, business-data persistence off the event loop, storage/QA submission after call teardown.
- `app/services/postcall.py`, `app/models.py`: separate optional secondary transcript storage.
- `app/suma.html`: explicit greeting approval and on-demand transcript controls.

`app/streaming/recorded.py` and the Gemini/OpenAI conversational engines are reused unchanged. No live Bharat TTS, new cloning flow, or model warmup is enabled. Bharat is called only for explicit offline previews and optional post-call QA.

## Durable dialing

Run the web service and the dial worker as separate processes against the same database. Starting/resuming a campaign persists enablement; it no longer starts a dashboard thread.

```sh
python -m app.services.dial_worker
```

The worker reads enabled tenants, reconciles stale attempts, and claims due tenant-owned leads. A tenant row update serializes capacity accounting. The lead, call row, and unique `DialJob` are committed before the provider request. The network call occurs outside that reservation transaction. Additional workers therefore see reserved capacity and cannot claim the same lead.

Definitive provider rejection queues a delayed retry subject to normal attempt/compliance checks. Timeout, connection failure, 408, 5xx, or missing request ID preserves an uncertain reservation. Time expiry alone does not authorize a retry. Even manually relabeling its Call does not clear an uncertain job. A terminal Plivo CDR can finish it; missing or inconclusive evidence keeps it reserved. Plivo's returned RequestUUID is not assumed to be the actual CallUUID: callbacks capture CallUUID, and lookups distinguish a terminal CDR from live-call state. Unknown attempts without an identifiable CallUUID require operator investigation in Plivo and correlation of the actual ID before reconciliation. Do not delete/reset queue records to recover capacity without provider verification.

Calls and leads with active or uncertain attempts cannot have their history deleted. The queue respects persistent stop requests between claims. An already submitted provider request is not cancelled by stopping the queue.

Use shared PostgreSQL for multiple hosts/Render workers. Local SQLite uses file-backed write serialization and supports the local concurrency tests; separate ephemeral SQLite files do not coordinate workers. Run schema setup once before starting the new worker fleet. Stop old web-process dial loops during rollout; old versions do not participate in the new reservation protocol.

## Call history contract

`GET /dashboard/api/calls?page=1&page_size=50` returns a list of summaries, retaining the previous list-shaped JSON contract. Page size is 1–100. `X-Total-Count`, `X-Page`, `X-Page-Size`, and `X-Has-More` report pagination. Summaries contain `turn_count` and a private recording route; they do not select transcript text, full captured-field JSON, or full summaries. `GET /dashboard/api/calls/{id}` loads the tenant-owned call, transcript, optional secondary QA transcript, and the Bharat greeting's saved profile name and version when available. The AI-agent call list uses the same summary paging policy.

## Greeting preview and approval

SUMA lists versioned profiles through `GET /dashboard/api/bharat-profiles`. Link each workspace to its own Bharat tenant with `VA_BHARAT_PROFILE_API_KEYS`, a JSON map of SUMA tenant IDs to private Bharat operator keys. The shared legacy key cannot list, play, or render saved profiles. Use the campaign wizard to choose a profile, hear its versioned sample, then generate and approve the greeting. Requests with `profile_id` and `profile_version` preserve saved delivery, pronunciation, and vocabulary controls, with only the audio format set to phone-ready WAV. SUMA rejects model or profile drift and caches by profile version. Approved audio continues to play even if Bharat is offline or the profile changes.

The Bharat partner API at commit `374cf4a` accepts `profile_version` on synthesis requests. The wizard sends the selected version and optional campaign-level tuning. The asset stores the validated tuning separately from the reusable profile, and the cache key includes those overrides. Assigning the clip to a campaign freezes both its rendered 8 kHz PCM and its profile reference. On the wizard's tuning panel, admins can save a new reusable profile or create a new revision of a custom profile. A scoped Bharat `tts` key can list and preview voices and generate greetings. A Bharat operator or admin key is required for shared profile writes. Phone audio stays 8 kHz mono regardless of the sample format of the shared profile.

Set a separate Bharat URL and the workspace key map for saved profiles. The legacy stock-voice and secondary QA routes use their own operator key. Legacy stock greetings also require the exact pinned `X-Model-Version`.

```text
VA_BHARAT_URL=http://127.0.0.1:8200
VA_BHARAT_PROFILE_API_KEYS={"1":"<private-workspace-operator-key>"}
VA_BHARAT_API_KEY=<private-operator-key>
VA_BHARAT_MODEL_VERSION=<exact-X-Model-Version>
VA_BHARAT_TIMEOUT_SECONDS=5
VA_BHARAT_MAX_CONCURRENCY=2
VA_BHARAT_FAILURE_THRESHOLD=3
VA_BHARAT_CIRCUIT_SECONDS=30
VA_BHARAT_POSTCALL_QA=false
VA_BHARAT_QA_TIMEOUT_SECONDS=60
```

Use a private network URL and HTTPS between hosts; do not expose an unauthenticated Bharat worker publicly. The HTTP transport does not follow redirects or inherit environment proxies. Admission is nonwaiting and bounded per web process; size the aggregate limit for the number of web/QA processes. Request timeout applies across the response stream, including slow trickle responses. Conversion runs separately with two bounded slots and a three-second deadline. An unavailable/circuit-open service returns 503 to preview/QA only.

`POST /dashboard/api/bharat-greetings/preview` (the prior `/api/bharat-greetings` POST remains an alias):

```json
{"text":"నమస్కారం!","locale":"te-IN","voice":"bhavana","model_version":"<exact-X-Model-Version>"}
```

All cache keys include normalized text, locale and model version. Stock entries use the stock voice ID. Saved-profile entries use the profile ID and version. Database uniqueness and lookups are tenant scoped. Cache hits with pinned versions work without a running Bharat service. The response includes `id`, `audio_url`, `approved`, `cache_hit` and the profile reference when available. Listen via `GET /dashboard/api/bharat-greetings/{id}/audio`, then explicitly `POST /dashboard/api/bharat-greetings/{id}/approve`. Campaign assignment requires tenant ownership, approval and matching text. The wizard supports Telugu Bharat greetings.

Existing greeting rows migrate to `approved=false`, `model_version=legacy`, and no cache key. Review and approve any legacy clips before reusing their campaigns. Existing frozen audio is preserved. Approving a static greeting does not enable Bharat for live turns. Recorded-only campaigns retain their recorded flow; `bharat_handoff` uses recorded playback followed by the existing Gemini/OpenAI realtime conversation when the caller opts in.

## Recording storage and post-call QA

```text
VA_RECORDING_STORAGE=local
VA_RECORDINGS_DIR=<persistent-private-directory>
VA_RECORDING_PENDING_LIMIT=16
```

`VA_RECORDING_STORAGE` accepts `local`, `s3`, or `off`. Local recording is off without a directory. Local files are atomically replaced with mode 0600 and new private directories use mode 0700. S3 mode requires:

```text
VA_RECORDING_STORAGE=s3
VA_RECORDING_S3_BUCKET=<private-bucket>
VA_RECORDING_S3_ENDPOINT=<S3-compatible-endpoint-or-empty-for-AWS>
VA_RECORDING_S3_REGION=us-east-1
VA_RECORDING_S3_PREFIX=recordings
VA_RECORDING_S3_KMS_KEY=<optional-KMS-key>
AWS_ACCESS_KEY_ID=<credential-or-use-workload-role>
AWS_SECRET_ACCESS_KEY=<credential-or-use-workload-role>
```

Install the updated requirements, including boto3. Use block-public-access bucket policy and least-privilege PutObject/GetObject permissions for the prefix. Writes request AES256 server-side encryption by default, or KMS when configured. The endpoint must support the selected encryption settings. No public ACL or public media URL is created. Media is streamed through the existing tenant-authenticated recording route; existing scoped report tokens retain their previous access semantics. Configure storage lifecycle/retention and encryption-key permissions before rollout.

Business results are committed before media writes. Two background threads handle storage with a bounded pending limit; one separate QA worker has four pending slots. Storage SDK initialization, WAV mixing and network writes run outside live audio processing. QA starts only after teardown, splits audio into 25-second chunks for Bharat's `/v1/stt/transcribe`, and observes its overall deadline. It writes `CallSecondaryTranscript` only; it cannot replace `CallTurn`, booking state, opt-out or outcome fields. It is disabled by default. Enable it only for a privately provisioned Faster Whisper service and an appropriate recorded-audio processing policy.

Storage/QA jobs are best-effort bounded background jobs, not a durable media outbox. Queue saturation, storage failure or process termination can lose pending media/QA work; errors are logged, and a failed QA row is marked failed. Dial claims remain durable independently. For guaranteed archival, a durable spool/outbox should replace these background jobs before claiming lossless recording delivery. Temporary local disk is not an S3 failure fallback: local mode is an explicit deployment choice, avoiding silent storage of private calls on an ephemeral disk.

## Production configuration

Keep existing `PLIVO_AUTH_ID`, `PLIVO_AUTH_TOKEN`, assigned caller IDs, stable `VA_STREAM_SECRET`, and publicly reachable `VA_PUBLIC_URL` configured. Ring/answer/hangup callbacks must reach the same database-backed deployment so CallUUID and terminal state can reconcile. Use `VA_AUTO_CALL_LINES` (clamped 1–5), `VA_DIAL_POLL_SECONDS` (default 5), `VA_DIAL_RECONCILE_SECONDS` (default 120), and the existing retry delay/attempt rules to size the worker. `VA_DIAL_MOCK=1` explicitly selects mock dialing only when Plivo is not configured; never enable it on the production dial service.

Run the schema upgrade, review legacy approvals, configure private storage, then start the new web and dial workers. This pass does not deploy to Render or place a real call. Real Plivo uncertainty recovery, the selected S3-compatible endpoint, webhook authenticity controls and PostgreSQL production load should be verified in staging before a fleet rollout.

## Verification

New coverage is in `tests/test_scaling_security.py`, `tests/test_bharat_isolation.py`, `tests/test_private_recording_qa.py`, and `tests/test_schema_upgrade.py`. Existing campaign, call-flow, recorded greeting, Gemini/OpenAI handoff and recording tests are retained and adapted to explicit tenant scope, detail requests and approval.

```sh
python -m pytest -q --tb=short --show-capture=no --disable-warnings
```

Source comment/docstring audit, JavaScript parsing, `git diff --check`, `git status --short` and `git diff --stat` are run separately after implementation. No production credentials or audio assets are committed.

### Verified 18 December 2026

- Baseline: 231 tests passed. Final build: 252 tests passed, with no failures or skips.
- The final run includes tenant isolation, two concurrent database-backed workers, restart/uncertainty behavior, tenant-scoped enablement/stop, greeting approval before dialing, retry delay, paginated lightweight queries, cache hits/misses, timeout/circuit isolation, secondary-transcript separation, schema upgrade idempotency and boto3 Stubber verification.
- All 16 `dispatch_due` call sites pass explicit tenant scope.
- Modified source audit: 25 Python files, zero comment tokens and zero docstrings. Both inline JavaScript scripts parse; JavaScript, HTML and CSS comment counts are zero.
- Source lint passes at the project's selected 110-column formatting width, with existing bootstrap-order and ambiguous-name style rules excluded. Git whitespace validation passes.
- Git review: 18 tracked files modified and 10 new files, including the rollout document. No commit or deployment was created.
- Real Plivo dialing, a live S3 endpoint and PostgreSQL production-load behavior were not exercised. Media/QA background work remains best effort as described above.

### Verified 19 December 2026

- The combined build passed all 253 tests. The new profile coverage exercises tenant credentials, versioned samples, phone audio overrides, drift rejection, and separate cached assets for updated profiles.
- Four isolated mock calls used 8 kHz WAV generated by the local Bharat API at commit `1b156ca`. Bhavana v3 and Promotion Reference v2 played the exact approved greeting bytes. The prerecorded and hybrid decline routes saved `said_no`. Gemini and OpenAI handoffs saved `appointment_booked`, each with the greeting, keypad choice and live conversation on one call. History exposed the selected profile version and a playable recording for all four calls.

Before starting the new web/worker fleet, apply the idempotent schema setup against the configured shared database:

```sh
python -c "from app.db import init_db; init_db()"
```
