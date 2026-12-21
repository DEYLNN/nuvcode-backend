# FreePi 409 behavior verification report

**Date:** 2026-12-19 UTC

**Scope:** Local source/tests only. No deployment, restart, or live bridge changes.

## Change

NuvCode's FreePi provider (`frp`) now treats upstream HTTP 409 as a non-retryable conversation conflict. It returns a failed OpenAI-compatible JSON response with HTTP 409 instead of retrying the same conversation on another FreePi key. Other retryable statuses (including 5xx) retain existing multi-key failover behavior.

## Verification

- Focused FreePi provider tests: passed (including non-streaming 409, pre-stream 409, and 500 failover checks).
- Full backend test suite: **194 passed, 0 failed** (`cargo test`).
- `cargo check`: passed.
- `git diff --check`: passed.
- Existing compiler warnings remain; no new failure observed.

## Files changed

- `src/providers/apikey/freepi/client.rs`
- `src/providers/apikey/freepi/provider.rs`

## Operational state

This is source-only and not deployed. Live FreePi bridge/gateway state was not touched. A 409 will fail that individual conflicting request; subsequent independent requests continue to use the configured multi-key pool.
