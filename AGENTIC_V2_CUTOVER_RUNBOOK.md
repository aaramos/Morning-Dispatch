# Morning Dispatch Agentic V2 Cutover Runbook

This runbook promotes Agentic V2 without removing V1. The initial production
default remains V1, while the UI toggle provides explicit V2 opt-in.

The rollout tooling changes release configuration and snapshots state, but it
does not restart or deploy the application. A restart or deployment requires a
separate, explicit operator approval.

## 1. Establish current-revision evidence

Run all qualification evidence from the exact clean revision intended for
production:

```bash
git status --short
git rev-parse HEAD
uv run python scripts/release_gate_v2.py \
  --require-cutover \
  --evidence-dir runtime/release_evidence
```

Stop if `git status --short` is not empty, any required evidence is missing or
stale, or a release gate fails. Record the full revision and release-gate
output with the release ticket.

## 2. Confirm the pre-cutover posture

Inspect the current configuration and active execution state:

```bash
uv run python scripts/agentic_v2_rollout.py report
```

Proceed only when:

- active build count is zero;
- the current default is V1;
- the release revision matches the qualified revision;
- no unrelated deployment or scheduled build is in progress.

If a scheduled build is imminent, move the cutover window instead of racing it.

## 3. Prepare a reversible release

Choose a unique release ID and first inspect the dry run:

```bash
RELEASE_ID="agentic-v2-YYYYMMDD-HHMM"
uv run python scripts/agentic_v2_rollout.py prepare \
  --release-id "$RELEASE_ID"
```

After reviewing the resolved paths and checks, create the release snapshot:

```bash
uv run python scripts/agentic_v2_rollout.py prepare \
  --release-id "$RELEASE_ID" \
  --apply
```

The generated manifest is:

```text
runtime/releases/<release-id>/manifest.json
```

Verify that the manifest records the qualified git revision, SQLite backup and
checksum, frontend snapshot, configuration snapshot, and zero-active-build
precondition. The SQLite backup is disaster-recovery evidence; it is not the
normal V1 rollback mechanism.

## 4. Pin the initial production default to V1

Preview the activation:

```bash
MANIFEST="runtime/releases/$RELEASE_ID/manifest.json"
uv run python scripts/agentic_v2_rollout.py activate \
  --manifest "$MANIFEST" \
  --target 1
```

Apply only after confirming that the target is V1:

```bash
uv run python scripts/agentic_v2_rollout.py activate \
  --manifest "$MANIFEST" \
  --target 1 \
  --apply
```

This changes prepared configuration only. It does not restart or deploy the
application.

## 5. Explicit deployment/restart approval checkpoint

Before any frontend build publication, service restart, or deployment, record:

- approving operator;
- approval timestamp;
- qualified git revision;
- release manifest path;
- rollback owner and observation window;
- verified localhost and Tailscale targets.

Do not infer approval from successful tests or preparation. The operator must
explicitly approve the actual deployment/restart action.

## 6. Post-deployment smoke verification

After the separately approved deployment/restart, verify the read-only surface
first:

```bash
REVISION="$(git rev-parse HEAD)"
uv run python scripts/verify_agentic_v2_deployment.py \
  --base-url http://127.0.0.1:8000 \
  --tailscale-url https://verified-hostname.example.ts.net \
  --expected-revision "$REVISION" \
  --expected-default 1
```

Resolve the Tailscale hostname from current `tailscale status --json` output and
confirm the URL responds; never reuse or guess a stale hostname. The verifier
checks both targets for:

- healthy service state;
- qualified revision and V1 default;
- per-request V1/V2 OpenAPI contracts;
- deployed UI toggle markers;
- compact admin payloads;
- zero active builds;
- localhost/Tailscale release parity.

The default verifier mode sends GET requests only and never changes
configuration, restarts, deploys, or rolls back.

With a second explicit approval for creating smoke sessions and possible model
calls, run:

```bash
uv run python scripts/verify_agentic_v2_deployment.py \
  --base-url http://127.0.0.1:8000 \
  --tailscale-url https://verified-hostname.example.ts.net \
  --expected-revision "$REVISION" \
  --expected-default 1 \
  --exercise-sessions
```

The session exercise creates one V1 and one V2 session on localhost and confirms
that each remains pinned to its selected version across continuation.

## 7. Observation window

Keep V1 as the default for at least one full scheduled-delivery cycle; use
24–72 hours when delivery volume permits. V2 remains available through explicit
UI opt-in during this window.

Track:

- repeated or structurally duplicate interview questions;
- clear-request zero-question rate;
- hard-constraint preservation;
- source retry and full-pipeline retry rates;
- build duration and delivery success;
- model blockers and invalid planner output;
- per-source starvation or repeated query rewrites;
- oversized SSE or admin payloads.

Pause expansion when any release gate regresses. Preserve session and event
evidence; do not silently route failed V2 sessions into V1.

## 8. Rollback during the window

Preview a configuration rollback:

```bash
uv run python scripts/agentic_v2_rollout.py rollback \
  --manifest "$MANIFEST" \
  --to-v1
```

Apply after operator confirmation:

```bash
uv run python scripts/agentic_v2_rollout.py rollback \
  --manifest "$MANIFEST" \
  --to-v1 \
  --apply
```

If the deployed frontend bundle itself is defective, separately preview and
approve frontend restoration:

```bash
uv run python scripts/agentic_v2_rollout.py rollback \
  --manifest "$MANIFEST" \
  --to-v1 \
  --restore-frontend

uv run python scripts/agentic_v2_rollout.py rollback \
  --manifest "$MANIFEST" \
  --to-v1 \
  --restore-frontend \
  --apply
```

A configuration rollback still requires a separately approved restart/deploy
before a running process observes it. Retain V2 database records and evidence.
Restore the SQLite backup only for confirmed data corruption under a dedicated
recovery procedure.

## 9. Optional V2 default or scheduled cohort

Changing the default to V2 is a new approval decision, not a continuation of
the first deployment. First rerun current-revision qualification, confirm zero
active builds, and review a dry run:

```bash
uv run python scripts/release_gate_v2.py \
  --require-cutover \
  --evidence-dir runtime/release_evidence

uv run python scripts/agentic_v2_rollout.py report

uv run python scripts/agentic_v2_rollout.py activate \
  --manifest "$MANIFEST" \
  --target 2
```

After explicit approval:

```bash
uv run python scripts/agentic_v2_rollout.py activate \
  --manifest "$MANIFEST" \
  --target 2 \
  --apply
```

Obtain separate restart/deployment approval, then repeat the deployment verifier
with `--expected-default 2`.

For scheduled delivery, begin with a small named cohort pinned explicitly to V2
instead of changing every schedule implicitly. Expand only after a full delivery
cycle passes and retain the V1 rollback path throughout the observation window.

## 10. Closeout record

Archive:

- release ID and manifest;
- qualified and deployed revisions;
- gate and smoke-verifier outputs;
- localhost and verified Tailscale URLs;
- approvals and timestamps;
- session-exercise authorization, if used;
- observation metrics and incidents;
- final default/cohort decision;
- rollback result, if invoked.
