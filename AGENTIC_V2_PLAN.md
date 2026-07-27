# Morning Dispatch 0.2: Agentic Research Plan

Status: implementation plan  
Development branch: `codex/agentic-v2`  
Base revision: `2bdce3b`  
Version: `0.2.0`

## 1. Product direction

Morning Dispatch 0.2 should operate as a bounded autonomous research system,
not a form wizard followed by a fixed pipeline.

The application should:

- infer reasonable defaults from a user's request;
- ask only questions whose answers would materially change the research;
- start useful work without requiring a complete interview;
- inspect search results and revise queries per source;
- explain and persist every material strategy change;
- evaluate each completed brief and improve the next run;
- learn durable topic preferences from explicit feedback and observed outcomes;
- preserve hard user constraints, privacy boundaries, and resource budgets;
- stop with a real, resumable error when required inference is unavailable.

Deterministic code remains appropriate for validation, privacy enforcement,
budgets, schema checks, cancellation, persistence, and hard constraints. It must
not invent questions, summaries, strategy changes, or substitute intelligence
when a model call fails.

## 2. Non-negotiable behavior

### No canned interviews

- Remove the fixed question bank and variant bank.
- Do not require a question on every turn.
- Do not replace missing or rejected model output with a canned question.
- Do not force a minimum interview length.
- Clear requests may proceed with zero follow-up questions.

### No semantic fallbacks

- A missing or unhealthy refinement model produces a visible, resumable error.
- Invalid model output gets one schema-repair attempt, then a visible error.
- Missing prompt configuration is a startup/configuration error.
- The application must not claim that a strategy was updated when no valid
  strategy mutation was produced.
- Transport retries are permitted for transient failures, but they must retry
  the same operation and remain visible in telemetry. They may not substitute
  different content or decisions.

### Bounded autonomy

The agent may autonomously change soft research strategy:

- search phrases and operators;
- synonyms, aliases, entities, and subtopics;
- source-specific query phrasing;
- query ordering and effort allocation;
- source weights within configured bounds;
- whether to stop an unproductive source lane;
- story clustering and presentation depth.

The agent may not silently change hard constraints:

- private-source permissions;
- selected private collections or Gmail senders;
- must-have terms;
- explicit exclusions;
- the user's maximum lookback window;
- delivery recipients or schedules;
- resource and time ceilings.

Changes to hard constraints require an explicit user instruction.

## 3. Current baseline

The 0.1 application has broad source coverage and strong backend tests, but the
following issues constrain autonomy and speed:

- The refinement prompt requires exactly one question per turn.
- Runtime code appends or replaces questions from hard-coded lists.
- Duplicate detection compares normalized wording, not question intent.
- A generic pending field makes it difficult to associate answers with novel
  model-generated questions.
- Model failure silently enters a deterministic interview path.
- Search adaptation is largely based on low result count rather than result
  quality, novelty, authority, or coverage.
- General expansion queries are copied across sources instead of being planned
  independently for each source.
- A starved source can restart the full pipeline even when the brief already
  meets its total target.
- Recent builds had a 10.7-minute median, a 38.2-minute maximum, and a 60% full
  retry rate in the reviewed sample.
- A representative build used 113 model calls and 533,459 tokens.
- The Admin library payload can exceed 19 MB and is repeatedly fetched during a
  running build.
- Exploration and legacy digest records disagree about the current brief.
- Exploration-stage agent decisions are created but not persisted.
- Feedback primarily adjusts late ranking instead of improving future strategy.

These measurements form the initial 0.2 performance baseline. A repeatable
benchmark will replace manual sampling in Milestone 0.

## 4. Target architecture

### Research Planner

Owns the research objective and decides what to do next. Its action vocabulary
is deliberately small:

```text
infer
ask
probe_search
revise_strategy
start_build
report_blocker
```

The planner maintains:

- objective and intended use;
- hard constraints and their provenance;
- inferred preferences with confidence;
- open, asked, resolved, and reopened uncertainties;
- current versioned search strategy;
- observations from search probes;
- a bounded action and model-call budget.

### Source Search Controller

Executes source-specific probe loops through tools:

```text
inspect_strategy
probe_source
inspect_probe_results
replace_queries
split_query
narrow_query
broaden_query
add_source_angle
adjust_source_budget
stop_source
finalize_strategy
```

Each source is planned independently. Web, podcasts, Reddit, markets, foreign
media, academic sources, Gmail, and local collections should not receive the
same generic expansions.

### Brief Builder

Consumes a finalized strategy version. It remains deterministic around budgets,
privacy, cancellation, fetching, validation, and persistence, while delegating
research judgments to explicit agent actions.

### Brief Evaluator

Reviews the completed result against the objective and previous brief:

- objective coverage;
- source authority and diversity;
- novelty;
- story duplication;
- unsupported or weakly supported claims;
- query yield and cost;
- source-lane failure;
- user feedback;
- change from the prior brief.

It produces a proposed strategy delta for the next run.

### Strategy Memory

Stores topic-scoped, versioned learning:

- successful and unsuccessful query hypotheses;
- entities and angles that produced included stories;
- source and domain preferences;
- repeated negative signals;
- user corrections;
- confidence, supporting event count, and last-confirmed time;
- promotion or rollback history for strategy versions.

Memory is evidence-backed and reversible. A single click cannot permanently
rewrite a topic strategy.

## 5. Core records

Extend SQLite with focused records rather than storing the agent loop only in a
large JSON progress blob.

### `research_sessions`

- `session_id`
- `topic_id`
- `objective`
- `intended_use`
- `status`
- `active_strategy_version`
- `action_budget`
- `model_call_budget`
- timestamps

### `research_uncertainties`

- `uncertainty_id`
- `session_id`
- `kind`
- `question_text`
- `reason`
- `expected_information_gain`
- `status`: open, asked, resolved, reopened, dismissed
- `answer`
- `answer_provenance`
- timestamps

Questions are deduplicated by `kind` and objective, not text.

### `agent_actions`

- `action_id`
- `session_id`
- `exploration_id`
- `agent`
- `action`
- `target`
- `input_summary`
- `observation`
- `reason`
- `expected_gain`
- `result`
- `model_name`
- `duration_ms`
- `token_usage`
- timestamp

### `query_attempts`

- `attempt_id`
- `strategy_version`
- `source`
- `query`
- `query_intent`
- `parent_attempt_id`
- `mutation_type`
- `result_count`
- `in_window_count`
- `estimated_relevance`
- `duplicate_rate`
- `authority_score`
- `included_count`
- `elapsed_ms`
- `stop_reason`

### `strategy_versions`

- `version_id`
- `topic_id`
- `parent_version_id`
- `profile_json`
- `change_summary`
- `evidence_json`
- `status`: draft, challenger, active, rolled_back
- timestamps

### `brief_evaluations`

- `evaluation_id`
- `exploration_id`
- `strategy_version`
- dimension scores
- findings
- proposed strategy delta
- accepted strategy delta
- timestamp

## 6. Milestones

### Milestone 0: engineering gates and benchmark

Estimated scope: 2-3 days.

Deliverables:

- Add CI for backend tests, Ruff, ESLint, frontend build, and API smoke tests.
- Fix the current Ruff and ESLint failures.
- Add a fixed suite of representative research requests.
- Capture per-run latency, tokens, model calls, query attempts, source yield,
  duplication, and final inclusion.
- Add a golden-output rubric evaluated without modifying production data.
- Correct stage timing so retries do not inflate unrelated stages.

Exit criteria:

- All gates pass from a clean checkout.
- One command produces the baseline performance and quality report.
- Every later milestone can be compared against the 0.1 baseline.

### Milestone 1: agentic interview

Estimated scope: 4-6 days.

Deliverables:

- Replace `AGENT_PENDING_FIELD` with a structured pending uncertainty.
- Change refinement output to an action contract containing:
  - action;
  - profile patch;
  - uncertainty identifier;
  - question and reason when action is `ask`;
  - expected information gain;
  - resolved uncertainties;
  - confidence.
- Remove `QUESTIONS`, `_QUESTION_VARIANTS`, `_deterministic_question`,
  `_strategy_deepening_question`, and forced-question postprocessing.
- Remove deterministic refinement fallback and embedded prompt fallback.
- Store each question's purpose and attach the user's answer directly to it.
- Permit the planner to infer, probe, or build without asking a question.
- Show inferred assumptions in the strategy panel without turning each one into
  a confirmation requirement.
- Preserve a failed session so it can resume after model recovery.

Question policy:

1. Ask only if the answer can materially change retrieval or output.
2. Do not ask an uncertainty already resolved.
3. Do not ask a semantic equivalent of an earlier question.
4. Reopen an uncertainty only after user contradiction or explicit revision.
5. Continue autonomously when no high-value uncertainty remains.

Exit criteria:

- Zero canned questions.
- Zero silent inference fallbacks.
- The same information need is asked at most once.
- At least 70% of clear benchmark requests proceed with no follow-up question.
- No request requires more than one question unless the benchmark marks multiple
  ambiguities as genuinely consequential.

### Milestone 2: adaptive source search

Estimated scope: 6-9 days.

Deliverables:

- Implement the Source Search Controller tool loop.
- Run small, bounded source probes before committing full lane budgets.
- Return structured observations for yield, relevance, duplication, authority,
  freshness, entity coverage, and source failures.
- Let the controller revise each source separately.
- Support narrow, broaden, split, synonym, entity, source-quality, native
  language, and stop actions.
- Reject query mutations that weaken hard constraints.
- Persist query lineage and inclusion outcomes.
- Replace threshold-only refinement such as `result_count < 3` with a
  multi-signal diagnosis.
- Remove blanket propagation of general expansions to every source.

Loop limits:

- Maximum three probe rounds per source.
- Stop early when expected gain is low.
- Respect a global wall-clock, query, and model-call budget.
- Never expand the user's recency window autonomously.

Exit criteria:

- Every displayed query has an intent and provenance.
- Every mutation records its observation and expected gain.
- High-volume but irrelevant results trigger revision.
- Repeated low-gain mutations terminate instead of looping.
- Relevant included results per executed query improve over baseline.

### Milestone 3: efficient build execution

Estimated scope: 5-8 days.

Deliverables:

- Retry only the failed or starved source lane.
- Reuse successful discovery, fetch, translation, and evaluation results.
- Separate required sources from preferred sources.
- Do not restart when the total target is already met and an optional source is
  empty.
- Pre-rank deterministically, then model-review only the target plus a buffer.
- Batch Librarian evaluation.
- Cache by content hash, model, prompt version, and task.
- Translate final survivors rather than all foreign candidates.
- Enforce the configured global article target after source floors.
- Cluster story-level duplicates before editorial work.

Exit criteria:

- Full retry rate below 10%.
- Median build below 4 minutes.
- p95 build below 10 minutes.
- Median model calls at or below 20.
- No reduction in benchmark quality.

### Milestone 4: self-evaluation and learning

Estimated scope: 6-9 days.

Deliverables:

- Run the Brief Evaluator after publication.
- Attribute included and rejected stories to their query attempts.
- Convert explicit feedback into topic-scoped learning evidence.
- Add reasons to feedback: useful angle, trusted source, too repetitive, too
  shallow, stale, off-topic, or low quality.
- Generate a proposed strategy delta after each scheduled brief.
- Automatically apply low-risk soft changes within configured bounds.
- Require user approval for hard-constraint changes.
- Add champion/challenger query plans with automatic rollback.
- Decay old inferred preferences and require repeated evidence for promotion.

Exit criteria:

- Every scheduled run produces an evaluation.
- Strategy changes cite evidence from one or more completed runs.
- A single feedback event cannot cause a durable large strategy change.
- Challengers are promoted only after repeated measurable improvement.
- Every promotion can be rolled back.

### Milestone 5: canonical product state and fast UI

Estimated scope: 5-7 days.

Deliverables:

- Make topic profiles and explorations the canonical product model.
- Point `/brief`, Admin Status, failures, review, and metrics to exploration
  records.
- Persist exploration audit, editorial, critic, and quality decisions.
- Paginate and summarize Admin library responses.
- Add a focused active-build progress stream.
- Avoid polling full history during builds.
- Display planner actions, query mutations, stops, and errors without exposing
  private content or raw chain-of-thought.
- Repair source labels, translation provenance, and unavailable-model selection.

Exit criteria:

- `/brief` resolves the latest completed exploration.
- Status is consistent across the home screen, Admin, library, and brief.
- Admin initial payload is under 150 KB.
- Active progress events are under 10 KB.
- The UI distinguishes retries, strategy changes, blockers, and terminal errors.

### Milestone 6: agentic product features

Estimated scope: 1-2 weeks.

Deliverables, in priority order:

1. Today dashboard with latest brief, state, issues, unread status, and feedback.
2. "What changed since last brief" using story and entity clusters.
3. Archive search using SQLite FTS5 over titles, summaries, entities, dates, and
   sources.
4. Concise, standard, and deep reading modes implemented as research and output
   budgets rather than cosmetic truncation.
5. Source-health dashboard with rolling success, latency, circuit state, and
   source-only retry.
6. A strategy-history view showing what the application learned, why it changed,
   and how to revert it.

## 7. API and streaming changes

The current refinement stream should evolve into a general research event
stream. Reader-facing events should include:

```text
session_started
assumption_inferred
uncertainty_opened
question_asked
question_answered
question_blocked_duplicate
probe_started
probe_observed
strategy_revised
source_stopped
build_started
evaluation_completed
strategy_promoted
blocker
done
```

Do not stream hidden reasoning. Stream concise action summaries, observations,
and decisions suitable for audit.

Recommended endpoints:

```text
POST /api/research/sessions
POST /api/research/sessions/{id}/messages
GET  /api/research/sessions/{id}
GET  /api/research/sessions/{id}/events
POST /api/research/sessions/{id}/resume
GET  /api/topics/{id}/strategies
POST /api/topics/{id}/strategies/{version}/activate
POST /api/topics/{id}/strategies/{version}/rollback
GET  /api/explorations/{id}/evaluation
```

## 8. Evaluation suite

The benchmark set should cover:

- a clear request requiring no interview;
- a genuinely ambiguous request requiring one question;
- a prompt that already specifies recency, depth, entities, and exclusions;
- paraphrased answers that previously caused repeated questions;
- broad results with low relevance;
- sparse results requiring source-specific revision;
- stale or duplicate-heavy results;
- foreign-language discovery;
- a private-source request;
- a model outage;
- invalid model JSON;
- a scheduled topic with prior feedback and a previous brief.

Assertions:

- no semantic duplicate questions;
- no invented fallback output;
- hard constraints remain unchanged;
- query changes are attributable;
- loops terminate within budget;
- model outage preserves resumable state;
- output quality is at least baseline;
- latency and model-call targets are met.

## 9. Migration and rollout

1. Keep 0.1 behavior intact on `main`.
2. Build 0.2 on `codex/agentic-v2`.
3. Add schema migrations that are additive until canonical-state cutover.
4. Run benchmark topics through 0.1 and 0.2 against the same fixtures.
5. Shadow scheduled-topic planning without publishing its output.
6. Review strategy traces and evaluator results.
7. Enable 0.2 for manual briefs.
8. Enable scheduled briefs after latency and quality gates pass.
9. Remove legacy refinement and digest paths only after successful cutover and
   a verified rollback snapshot.

## 10. Initial implementation slices

Keep each slice independently reviewable:

1. Version, schema, event vocabulary, and benchmark harness.
2. Structured uncertainty state and database persistence.
3. Planner action contract with fail-closed inference.
4. Removal of canned questions and deterministic interview fallback.
5. Semantic repeat prevention and regression tests.
6. Probe tool interface and one source implementation (`web_search`).
7. Query-attempt telemetry and strategy versioning.
8. Remaining source controllers.
9. Source-only retry and result reuse.
10. Brief evaluator, learning memory, and controlled promotion.
11. Canonical exploration APIs and progress streaming.
12. Today, change detection, archive search, and strategy history.

Each slice must include tests, migration handling, telemetry, and before/after
benchmark evidence.

## 11. Definition of done

Morning Dispatch 0.2 is ready when:

- a clear request can become a strong brief without user steering;
- the agent asks only consequential, non-repeated questions;
- inference failure never produces canned substitute behavior;
- search queries change in response to observed source results;
- all query changes and stops are auditable;
- completed briefs improve future strategy through evidence-backed learning;
- hard constraints and privacy boundaries are never changed autonomously;
- the system meets the latency, payload, retry, and model-call targets;
- exploration is the canonical product model;
- every automatic strategy change can be inspected and rolled back.
