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

Choose a unique release ID and build the candidate frontend outside the live
`frontend/dist` directory:

```bash
REVISION="$(git rev-parse HEAD)"
RELEASE_ID="agentic-v2-$(git rev-parse --short=12 HEAD)"
CANDIDATE_FRONTEND="$PWD/runtime/staged/$RELEASE_ID/frontend_dist"
test ! -e "$CANDIDATE_FRONTEND"
mkdir -p "$(dirname "$CANDIDATE_FRONTEND")"
npx tsc -b
npx vite build \
  --outDir "$CANDIDATE_FRONTEND" \
  --emptyOutDir
```

This build does not touch the bundle served by the running application. Inspect
the release dry run:

```bash
uv run python scripts/agentic_v2_rollout.py prepare \
  --release-id "$RELEASE_ID" \
  --candidate-frontend "$CANDIDATE_FRONTEND" \
  --evidence-dir runtime/release_evidence
```

After reviewing the resolved paths and checks, create the release snapshot:

```bash
uv run python scripts/agentic_v2_rollout.py prepare \
  --release-id "$RELEASE_ID" \
  --candidate-frontend "$CANDIDATE_FRONTEND" \
  --evidence-dir runtime/release_evidence \
  --apply
```

The generated manifest is:

```text
runtime/releases/<release-id>/manifest.json
```

Verify that the manifest records:

- the qualified Git revision and tree plus an immutable source archive;
- the candidate frontend tree hash and V1/V2 toggle markers;
- checksummed copies of all three qualification reports;
- the SQLite backup and integrity result;
- the previous frontend and configuration snapshots;
- the zero-active-build precondition;
- any planned and applied additive
  `topic_profiles.scheduled_research_version` migration.

For a legacy database missing that column, preparation first creates and
verifies the SQLite backup, then adds the constrained column with `DEFAULT 1`.
It proves every existing topic is assigned V1 and that the digest of all
pre-existing topic content is unchanged. The SQLite backup is
disaster-recovery evidence; it is not the normal V1 rollback mechanism.

## 4. Pin the initial production default to V1

Preview the activation:

```bash
MANIFEST="runtime/releases/$RELEASE_ID/manifest.json"
uv run python scripts/agentic_v2_rollout.py activate \
  --manifest "$MANIFEST" \
  --target 1
```

Do not apply this configuration change while merely preparing the release. The
approved installation command below pins V1 and writes
`MORNING_DISPATCH_RELEASE_REVISION` and
`MORNING_DISPATCH_RELEASE_TIMESTAMP` before the new process starts. The admin
API must report that environment-pinned identity; a live `git rev-parse` result
is not accepted as deployed-revision evidence.

## 5. Explicit deployment/restart approval checkpoint

Before any frontend build publication, service restart, or deployment, record:

- approving operator;
- approval timestamp;
- qualified git revision;
- release manifest path;
- rollback owner and observation window;
- verified localhost and Tailscale targets.
- the current launchd service definition and a known-good backend rollback
  revision.

Do not infer approval from successful tests or preparation. The operator must
explicitly approve the actual deployment/restart action.

Discover and record the installed service without changing it:

```bash
ROLLBACK_REVISION="<full known-good prior production SHA>"
git cat-file -e "$ROLLBACK_REVISION^{commit}"
USER_ID="$(id -u)"
SERVICE_LABEL="com.morning-dispatch"
SERVICE_TARGET="gui/$USER_ID/$SERVICE_LABEL"
PLIST="$HOME/Library/LaunchAgents/$SERVICE_LABEL.plist"
launchctl print "$SERVICE_TARGET"
plutil -p "$PLIST"
pgrep -af 'uvicorn.*backend\.app\.main:create_app'
```

Preview candidate publication while the service is still running:

```bash
uv run python scripts/agentic_v2_rollout.py install \
  --manifest "$MANIFEST"
```

The preview is read-only. After explicit deployment approval, use one bounded
stop/install/start window:

```bash
launchctl bootout "$SERVICE_TARGET"
if pgrep -f 'uvicorn.*backend\.app\.main:create_app' >/dev/null; then
  echo "Morning Dispatch is still running; do not install" >&2
  exit 1
fi

uv run python scripts/agentic_v2_rollout.py install \
  --manifest "$MANIFEST" \
  --service-stopped \
  --apply

launchctl bootstrap "gui/$USER_ID" "$PLIST"
launchctl enable "$SERVICE_TARGET"
launchctl kickstart "$SERVICE_TARGET"
launchctl print "$SERVICE_TARGET"
```

`install --apply` verifies the manifest checksums, clean candidate Git
revision/tree, stopped service, candidate frontend hash, and configuration
drift before atomically replacing `frontend/dist`. It pins the process release
identity and leaves V1 as the default. It never stops or starts the service.

## 6. Post-deployment smoke verification

After the separately approved deployment/restart, verify the read-only surface
first:

```bash
curl --fail --silent --show-error \
  http://127.0.0.1:8000/api/health
curl --fail --silent --show-error \
  https://verified-hostname.example.ts.net/api/health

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
- process-environment release identity rather than mutable checkout identity.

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

For a frontend or shared-backend regression, perform rollback in an explicitly
approved stop/restore/start window. `ROLLBACK_REVISION` must be the known-good
revision recorded at the deployment checkpoint:

```bash
launchctl bootout "$SERVICE_TARGET"
if pgrep -f 'uvicorn.*backend\.app\.main:create_app' >/dev/null; then
  echo "Morning Dispatch is still running; do not roll back" >&2
  exit 1
fi

uv run python scripts/agentic_v2_rollout.py rollback \
  --manifest "$MANIFEST" \
  --to-v1 \
  --restore-frontend \
  --backend-revision "$ROLLBACK_REVISION" \
  --apply

git cat-file -e "$ROLLBACK_REVISION^{commit}"
git switch --detach "$ROLLBACK_REVISION"

launchctl bootstrap "gui/$USER_ID" "$PLIST"
launchctl enable "$SERVICE_TARGET"
launchctl kickstart "$SERVICE_TARGET"
launchctl print "$SERVICE_TARGET"
```

The rollback command pins
`MORNING_DISPATCH_RELEASE_REVISION=$ROLLBACK_REVISION` and a fresh
`MORNING_DISPATCH_RELEASE_TIMESTAMP` before the service starts; otherwise
post-rollback verification fails closed. Repeat both localhost and freshly
resolved Tailscale health and deployment checks.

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
