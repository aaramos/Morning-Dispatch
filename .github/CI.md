# Agentic 0.2 CI evidence

The Agentic 0.2 workflow has three independent jobs:

- Backend tests, Ruff, deterministic offline benchmarking, and the offline
  release gate.
- Frontend Vitest, TypeScript no-emit checking, ESLint, and an isolated Vite
  production build.
- Chromium smoke tests against isolated Playwright backend and frontend
  processes.

Third-party actions are pinned to resolved commit revisions. Python
dependencies are installed from `uv.lock` using a pinned uv release, and
frontend dependencies are installed from `package-lock.json`.

CI produces offline qualification evidence only. It does not call a live
inference provider or public source and must not be cited as production-cutover
evidence. Live inference and live-source qualification remain explicit,
credentialed release operations outside this workflow.

The backend job uploads `output/ci-evidence/` as a short-lived artifact. The
benchmark report contains benchmark-level provenance. `ci-provenance.json`
adds the GitHub revision, ref, workflow run, attempt, timestamp, and the
explicit offline-only claim scope. `offline-release-gate.txt` records the gate
result. The provenance manifest also records SHA-256 digests for the evidence
files. The `output/` directory is ignored, so evidence cannot accidentally
become a tracked source fixture.

The Vite check writes to the runner temporary directory rather than
`frontend/dist`. Playwright uses the repository configuration, which starts
isolated services on ports 5173 and 5174 with a temporary test database.
