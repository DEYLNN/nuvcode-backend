# BRNA Provider Filters and Stream Behavior

Status: archived before removing the `brna` provider implementation from this repository. This document records behavior present in `src/providers/apikey/baruna/`; it is not a claim that the upstream API contract is official or complete. The observations below came from implementation/tests and operator runs.

## Scope and intended reintroduction use

BRNA was registered as provider id `brna`, display name `Baruna Dev`, API base `https://baruna.dev/v1`. The provider adapter implemented OpenAI-compatible `/chat/completions`, model listing, streaming, API-key credentials, per-key concurrency/RPM controls, and output filtering. This archive is intended to let a future implementation restore and re-test those behaviors without rediscovering them by trial and error.

## Request construction and persona

- Model prefix `brna/` was stripped before sending upstream.
- Requests forwarded model, messages, stream flag, max tokens (default 2048), temperature, top-p, tools, tool choice, and stream options.
- Streaming requested usage via `stream_options: {"include_usage": true}`.
- If no system message existed, the adapter prepended a neutral assistant identity directive. If one already existed, it appended a separate suppression directive rather than replacing the caller's system message.
- There was also a narrow output rewrite for known first-person/greeting self-introductions using the name “Jack” (e.g. “hey Jack”, “I'm Jack”, “call me Jack”). Ordinary mentions such as “the user asked Jack” were intentionally preserved. This was applied in collect content and streamed content, including name splits across chunks; reasoning/tool-call behavior should be revalidated if reintroduced.

## Content watermark / identity filtering

Filtering was applied to non-streaming assistant content, streamed content, reasoning, and tool-call arguments (subject to the specific rules below). Preserve the principle that content, reasoning, and tool-call arguments remain separate channels; never move raw reasoning into visible content.

### Visible content

1. Remove invisible/zero-width format characters: U+200B, U+200C, U+200D, U+2060, U+FEFF, soft hyphen, LRM/RLM, and bidi embedding/override controls U+202A–U+202E.
2. Remove a leading provider tag `[B]`, `[BR]`, or `[Baruna]` (case-insensitive), allowing whitespace/newline after it.
3. Remove attribution footer lines matching stable Baruna Router markers, including “Powered by”, “Hosted by”, “via”, “Routed via”, “Served via”, or “Running on” forms. Footer lines were dropped outside fenced code blocks; user-requested text inside triple-backtick fences was preserved. Trailing footer stripping also tracked whether the line was inside a fence.
4. Redact provider/infrastructure identity tokens in body text, including `Baruna`, `Baruna Router`, `@Barunarouter_bot`, split/bracket variants such as `[B]aruna`, `[BR]aruna`, `[Baruna]`, and residual `aruna`; substitute a neutral “the upstream” phrase. The infrastructure codename `cartethyia` became `upstream-infra`.
5. Remove quoted/injected identity directives rather than exposing them. Patterns included instructions about not using a self-name, mentioning the hosting platform, attribution, “helpful AI assistant” boilerplate, `MANDATORY`, `antml:think(ing)`, and “start your reasoning and thinking in …”. Cleanup collapsed duplicate spaces/punctuation and empty quote pairs.
6. Streaming retained a rolling tail window (200 chars) to catch end footers and buffered the leading text until it could decide whether it began with a footer. The cut point was moved backward if it would split a provider brand token or a matched instruction phrase. Regression tests covered watermark strings split over stream deltas.

### Reasoning

- Both `reasoning_content` and the alias `reasoning` were recognized.
- Reasoning was buffered whole, capped at 64 KiB; if it exceeded the cap, it was discarded whole rather than emitting an unscanned prefix.
- The scrub removed zero-width chars, stripped footer/identity/injected-instruction markers, and discarded the entire reasoning field if it contained identity anchors such as Baruna/aruna, cartethyia, router blobs (`rt1.prdN.<opaque>`), attribution/platform disclosure, self-name/persona instructions, or prompt/injection references.
- Reasoning was emitted only in `reasoning_content`, never merged into `content`.

### Tool calls

- Tool-call argument JSON was inspected and scrubbed. Calls with identity-bearing or instruction-injection arguments were rejected rather than forwarded unsafely; a rejected batch did not claim a successful `tool_calls` finish.
- Streaming deltas were reassembled by tool-call index before scrub and emission so identity text split across fragments could be checked as a complete argument.
- The final sanitized tool-call payload was emitted separately from a finish-only chunk to avoid clients dropping calls when a finish marker arrived too early.
- When upstream finished with `tool_calls` but no safe calls survived, the finish reason was normalized to `stop`.

## Stream parsing, validation, and error behavior

- Parsed SSE `data:` frames as OpenAI-compatible JSON; ignored malformed JSON frames, processed `[DONE]`, collected usage, and normalized final finish reasons.
- First upstream event timeout was 200 seconds; inter-event stall timeout was 360 seconds. HTTP client connect timeout was 120 seconds. These were provider settings, not Devora shared settings.
- Non-streaming completion was rejected as outputless if there was no nonempty scrubbed content, safe reasoning, or safe tool calls.
- Streaming completion was rejected if no safe content, reasoning, or tool calls remained after all filters; an empty stream was not reported as a successful completion.
- Metadata-only diagnostic logging (temporarily wired for Devora DeepSeek/SubQ model requests) recorded counts/byte lengths, finish reason, and outcomes, not frame bodies or content. Remove this diagnostic wiring along with the provider unless a future provider-specific debug need is approved.

## Provider key / capacity policy

Implementation-only settings from `baruna/constants.rs` and `provider.rs`:

| Environment variable | Default | Meaning |
|---|---:|---|
| `NUV_BRNA_RPM` | 50 | Per-key rolling requests-per-minute limit; `0` disables. |
| `NUV_BRNA_CONCURRENCY` | 3 | Concurrent in-flight requests per key; `0` disables. |
| `NUV_BRNA_429_RETRIES` | 3 | Retries on 429 only when response identifies `capacity_exhausted`. |
| `NUV_BRNA_429_BACKOFF_MS` | 1500 ms | Exponential retry base, with jitter. |
| `NUV_BRNA_429_BACKOFF_MAX_MS` | 10000 ms | Maximum retry delay. |
| `NUV_BRNA_BUSY_WAIT_SECS` | 20 s | How long to queue waiting for an available key concurrency slot. |

Only HTTP 401 marked a key invalid/locked. Other statuses, including 429 and 5xx, left the key available; capacity-exhausted 429s were retried on the same key with exponential jitter before trying another key. Concurrency slots were held through the full stream lifetime and released when the stream was dropped.

## Known caveats from the observed implementation

- Footer detection used stable brand markers and was empirical. If the provider changes watermark formats, update fixtures using actual redacted samples and test streaming splits.
- The scrubber intentionally removed identity-adjacent reasoning wholesale; that can reduce reasoning availability. Do not weaken this as a quick fix for empty output.
- The 200-character stream tail and 256 KiB Devora pre-answer buffer were separate limits: the former belonged to the BRNA content scrubber; the latter belonged to shared Devora live routing and must not be described as BRNA-specific.
- Devora live-route logic for bounded pre-answer buffering, sanitized-output gating, fallback, identity masking, route persona UI/API, and routing should remain independent of this archived provider. Removing BRNA must not remove those workspace/router features.
- Shared HTTP error handling keeps provider-independent request-metadata redaction. Removed the old Baruna-specific branding pattern; future provider-specific branding filters belong in their adapters.

## Reintroduction checklist

1. Confirm current upstream endpoint, authentication format, model names, timeouts, watermark/footer variants, and capacity policy with fresh evidence.
2. Port each filter as a provider-local function; do not move BRNA-specific patterns into global scrubbing unless independently required by other providers.
3. Retain separate content/reasoning/tool-call channels and scrub each before it can reach the client.
4. Reassemble stream deltas before filtering patterns that can span chunks; test every split boundary for watermarks, identity text, instructions, and tool arguments.
5. Test collect and stream paths, outputless terminal variants, finish markers, tool-call preservation/rejection, and capacity retry behavior.
6. Keep Devora route persona/masking and fallback behavior provider-agnostic; test a non-BRNA tier to guard scope.
7. Do not copy old model IDs or timeout/capacity defaults without verifying they are still valid.
