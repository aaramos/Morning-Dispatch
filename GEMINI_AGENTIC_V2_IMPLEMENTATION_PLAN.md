# Gemini Implementation Plan: Morning Dispatch Agentic 0.2

Status: engineering handoff  
Target branch: `codex/agentic-v2`  
Base revision: `2bdce3b`  
Target version: `0.2.0`  
Product roadmap: [`AGENTIC_V2_PLAN.md`](./AGENTIC_V2_PLAN.md)

## 1. Purpose

This document is the implementation brief for converting Morning Dispatch from
a deterministic refinement wizard and mostly fixed build pipeline into a
bounded, auditable research agent.

It is written for Gemini or another coding agent working directly in this
repository. It divides the work into reviewable modules with explicit
dependencies, file boundaries, tests, and completion criteria.

Do not implement the entire plan in one change. Complete one module at a time,
verify it, and commit it before starting the next module.

## 2. Required product behavior

The finished application must:

1. Infer reasonable research defaults without asking the user to fill every
   profile field.
2. Ask only questions whose answers can materially improve the search or brief.
3. Never ask the same information need twice using different wording.
4. Permit a clear request to proceed with zero follow-up questions.
5. Never emit a canned question or substitute decision when inference fails.
6. Show a real, resumable error when a required model is unavailable.
7. Probe selected sources, inspect their results, and revise queries
   independently for each source.
8. React to poor relevance, duplication, authority, freshness, and coverage,
   not only low result count.
9. Reuse successful work and retry only the failed or starved source lane.
10. Evaluate completed briefs and use evidence to improve future strategy.
11. Keep every automatic strategy change inspectable, bounded, versioned, and
    reversible.
12. Preserve user privacy and all explicit hard constraints.
13. Meet the latency, retry, payload, and model-call targets in the product
    roadmap.

## 3. Rules Gemini must follow

### Repository and change discipline

- Work only on `codex/agentic-v2`.
- Preserve unrelated working-tree changes.
- Use additive database migrations until the final cutover module.
- Do not delete the legacy path until equivalent 0.2 behavior is covered by
  tests and a rollback path exists.
- Keep each module independently deployable or protected by an explicit
  version flag.
- Avoid broad formatting or renaming changes unrelated to the active module.
- Do not introduce a new model provider, hosted service, vector database, or
  frontend framework unless the module explicitly requires it.
- Reuse the existing model-routing, SQLite, FastAPI, React, SSE, and testing
  infrastructure where practical.

### Intelligence and failure policy

- Deterministic code may validate schemas, enforce budgets, protect privacy,
  merge data, cancel work, and preserve hard constraints.
- Deterministic code may not write substitute questions, queries, summaries, or
  agent decisions.
- Do not add "graceful" semantic fallback behavior.
- A transient network retry may repeat the same operation. It must not silently
  replace the operation with different content or a different decision source.
- A malformed model response gets one structured repair attempt. If repair
  fails, persist a resumable blocker and return the real error.
- A missing model or prompt is an unavailable capability, not permission to use
  a question bank.
- Never persist or display hidden chain-of-thought. Persist concise observations,
  action summaries, reasons, confidence, and outcomes.

### Verification after every module

Run the narrow tests for the module, then:

```bash
uv run pytest backend/tests -q
uv run ruff check backend scripts
npm run lint
npm run build
git diff --check
```

If an existing unrelated failure is present, document it with exact output. Do
not create new failures or weaken checks to make the module pass.

Each module handoff must report:

- files changed;
- schema changes;
- behavior added or removed;
- tests added;
- commands run and results;
- benchmark deltas when relevant;
- known follow-up work;
- the commit hash.

## 4. Existing implementation that must be understood first

Before writing code, read these files:

### Refinement and strategy

- `config/prompts.yaml`
- `backend/app/services/refinement.py`
- `backend/app/services/refinement_stream.py`
- `backend/app/services/refinement_session.py`
- `backend/app/services/profile_patch.py`
- `backend/app/services/strategy_refinement.py`
- `frontend/src/components/RefinementPanel.tsx`
- `frontend/src/components/StrategyRefinementModal.tsx`
- `frontend/src/components/StrategyReviewCard.tsx`

Current defects to preserve in regression tests:

- The prompt requires a question on every turn.
- `_refinement_reply_with_required_question` forces a question into the reply.
- `_deterministic_question` and `_strategy_deepening_question` provide canned
  substitutes.
- `_question_was_recently_asked` compares normalized wording, not question
  purpose.
- `_field_from_question` attempts to infer the question category from keywords
  after the question was generated.
- `_astream_fallback` enters the deterministic session engine after model
  failure.

### Search and discovery

- `backend/agents/discovery/runner.py`
- `backend/agents/discovery/adapters.py`
- `backend/agents/discovery/query_refiner.py`
- `backend/agents/discovery/types.py`
- `backend/agents/discovery/web_search.py`
- `backend/agents/discovery/foreign_media.py`
- `backend/agents/discovery/markets.py`
- `backend/agents/discovery/reddit_expander.py`

Current defects to preserve in regression tests:

- `expand_search_strategy` creates general expansions that are copied into
  multiple selected sources.
- Several adapters revise queries only when the result count is below a small
  threshold.
- Query mutations are not represented as durable parent/child attempts with
  measured outcomes.
- Query refinement failure frequently returns an empty list and silently
  continues.

### Build, evaluation, and feedback

- `backend/app/services/explore.py`
- `backend/app/services/exploration_progress.py`
- `backend/agents/librarian/enrichment.py`
- `backend/agents/source_audit.py`
- `backend/agents/editorial_decisions.py`
- `backend/agents/critic.py`
- `backend/agents/brief_quality.py`
- `backend/app/db/feedback.py`
- `backend/app/services/reporting.py`

Current defects to preserve in regression tests:

- Any starved selected source can trigger a complete second build attempt.
- Successful discovery and model work are not fully reused during that retry.
- Model enrichment creates large per-article queues.
- Inclusion limits do not enforce the configured global reading target.
- Agent decisions from the exploration pipeline are generated but discarded.
- Feedback mainly adjusts late ranking rather than future strategy.

### APIs and frontend

- `backend/app/api/routes.py`
- `backend/app/api/admin.py`
- `backend/app/db/explorations.py`
- `backend/app/db/digests.py`
- `backend/app/db/metrics.py`
- `frontend/src/App.tsx`
- `frontend/src/components/admin/AdminApp.tsx`
- `frontend/src/lib/types.ts`
- `frontend/src/lib/appHelpers.ts`

Current defects to preserve in regression tests:

- `/brief` and Admin Status still rely on legacy digest records.
- Admin library responses contain full detail and can be very large.
- Active-build polling repeatedly downloads historical data.
- The user cannot inspect a concise history of agent actions and strategy
  changes.

## 5. Dependency graph

Implement modules in this order:

```text
Module 0: Gates and benchmark
        |
        v
Module 1: Research domain and persistence
        |
        v
Module 2: Planner and policy engine
        |
        v
Module 3: Agentic interview
        |
        +-------------------+
        |                   |
        v                   v
Module 4: Search loop   Module 6: Evaluation and memory
        |
        v
Module 5: Efficient build execution
        |
        +-------------------+
                            v
                 Module 7: Canonical APIs and events
                            |
                            v
                 Module 8: Agentic frontend
                            |
                            v
                 Module 9: Migration and cutover
```

Module 6 may begin after Module 2's types and policy engine are stable, but it
must not be activated until query-attempt attribution from Module 4 exists.

## 6. Module 0: Engineering gates and benchmark

### Goal

Create a trustworthy baseline so later claims of faster or better output can be
verified.

### Add

- `.github/workflows/ci.yml`
- `scripts/benchmark_agentic_v2.py`
- `backend/tests/fixtures/agentic_v2/`
- `backend/tests/test_agentic_v2_benchmark.py`
- A machine-readable benchmark result schema.

### Modify

- Existing files responsible for current Ruff and ESLint failures.
- Project documentation only as required to explain benchmark execution.

### Benchmark scenarios

Include at least:

1. A clear current-events request requiring no question.
2. A genuinely ambiguous request where one question changes retrieval.
3. A request that already states recency, sources, entities, exclusions, and
   desired depth.
4. An interview containing paraphrased answers that previously caused repeated
   questions.
5. A source with many irrelevant results.
6. A source with fewer than three results.
7. A duplicate-heavy result set.
8. A foreign-language source plan.
9. A private-source plan.
10. Model unavailable and invalid-output cases.

### Record

- wall-clock time by stage and attempt;
- total and per-agent model calls;
- prompt and completion tokens;
- query attempts by source;
- fetched, relevant, included, duplicate, and excluded counts;
- source-lane status;
- final article count;
- objective coverage rubric;
- interview question count and uncertainty identifiers;
- payload sizes for primary frontend endpoints.

### Tests

- Benchmark fixtures must be deterministic and offline by default.
- A separate opt-in command may exercise live inference and live sources.
- Stage timing must distinguish attempts rather than measuring from the original
  build start.

### Exit criteria

- Existing checks are green.
- `scripts/benchmark_agentic_v2.py` produces a JSON report from one command.
- Baseline values are saved without production database mutation.

### Commit boundary

`test(agentic-v2): add quality and performance baseline`

## 7. Module 1: Research domain and persistence

### Goal

Introduce stable domain objects and additive SQLite records for planner state,
uncertainties, agent actions, strategy versions, query attempts, and brief
evaluations.

### Add

- `backend/agents/research/__init__.py`
- `backend/agents/research/types.py`
- `backend/agents/research/policy.py`
- `backend/app/db/research.py`
- `backend/tests/test_research_persistence.py`
- `backend/tests/test_research_policy.py`

### Modify

- `backend/app/db/core.py`
- `backend/app/db/database.py`
- `backend/app/db/schema.py` if it remains the canonical schema declaration.

### Required types

```text
ResearchSession
ResearchObjective
ResearchConstraint
ResearchUncertainty
PlannerAction
PlannerDecision
AgentAction
SearchStrategyVersion
QueryAttempt
SourceObservation
BriefEvaluation
StrategyDelta
```

Use enums or validated literals for statuses and action names. Do not pass
unvalidated arbitrary dictionaries between the new modules.

### Required tables

```text
research_sessions
research_uncertainties
agent_actions
strategy_versions
query_attempts
brief_evaluations
strategy_memory_evidence
```

The detailed fields and statuses are defined in `AGENTIC_V2_PLAN.md`.

### Policy engine

Classify fields into:

- hard user constraints;
- soft user preferences;
- agent-inferred preferences;
- system resource constraints.

Every mutation must pass through one function:

```python
apply_strategy_delta(
    current: SearchStrategyVersion,
    delta: StrategyDelta,
    authority: ChangeAuthority,
) -> StrategyMutationResult
```

The result must list applied, rejected, and approval-required changes.

### Migration rules

- Migrations must be idempotent.
- Existing refinement sessions and explorations remain readable.
- Do not migrate or delete production records yet.
- Add indexes for session, topic, exploration, strategy version, source, and
  timestamps.

### Tests

- Round-trip every domain object.
- Re-running initialization leaves the schema unchanged.
- Agent authority cannot change hard constraints.
- Explicit user authority can change hard constraints.
- Strategy versions are immutable after activation.
- Rollback activates an existing prior version rather than mutating history.

### Exit criteria

- The new persistence layer is usable without changing live refinement behavior.
- No existing database tests regress.

### Commit boundary

`feat(agentic-v2): add research state and strategy versioning`

## 8. Module 2: Planner and policy engine

### Goal

Create a bounded planner that chooses whether to infer, ask, probe, revise,
build, or report a blocker.

### Add

- `backend/agents/research/planner.py`
- `backend/agents/research/prompts.py`
- `backend/agents/research/repair.py`
- `backend/tests/test_research_planner.py`
- `backend/tests/test_research_planner_failures.py`

### Modify

- `config/prompts.yaml`
- `backend/app/services/model_routing.py`

### Planner contract

The model must produce a validated object equivalent to:

```json
{
  "action": "infer|ask|probe_search|revise_strategy|start_build|report_blocker",
  "profile_patch": {},
  "uncertainty": {
    "id": "stable-purpose-id",
    "kind": "source_quality_preference",
    "target": "research plan",
    "question": "Which evidence should carry the most weight?",
    "reason": "The answer changes source ranking.",
    "expected_information_gain": 0.72
  },
  "resolved_uncertainty_ids": [],
  "strategy_delta": {},
  "confidence": 0.84,
  "summary": "Concise user-safe action summary"
}
```

`uncertainty` is present only for `ask`. `strategy_delta` is present only for
actions that change the strategy.

### Planner rules

- Prefer inference when a reasonable default is low risk.
- Ask only if the answer can materially change retrieval or output.
- Consider the complete list of asked and resolved uncertainty purposes.
- Never ask merely because a schema field is empty.
- Use `start_build` when the objective and hard constraints are sufficient.
- Use `probe_search` when a small observation can replace a user question.
- Use `report_blocker` when a required capability is unavailable.
- Stay within configured action and model-call budgets.

### Structured repair

- Validate model output once.
- On validation failure, send the validation errors and original response to one
  repair call.
- Validate the repaired response.
- If still invalid, persist a blocker and return an error.
- Do not call a deterministic question or query generator.

### Tests

- Clear request returns `start_build` or `probe_search`, not `ask`.
- Genuine ambiguity returns one high-value uncertainty.
- Already answered uncertainty is never returned.
- Planner cannot alter hard constraints.
- Missing model returns a blocker.
- Invalid response followed by invalid repair returns a blocker.
- Budget exhaustion terminates with an explicit stop reason.

### Exit criteria

- Planner decisions are persisted as `agent_actions`.
- The planner can be exercised independently of the current UI.

### Commit boundary

`feat(agentic-v2): add bounded research planner`

## 9. Module 3: Agentic interview

### Goal

Replace the deterministic interview control flow with planner decisions and
stable uncertainty tracking.

### Add

- `backend/app/services/research_session.py`
- `backend/app/services/research_stream.py`
- `backend/tests/test_agentic_interview.py`
- `backend/tests/test_agentic_interview_repetition.py`
- `backend/tests/test_agentic_interview_outages.py`

### Modify

- `backend/app/api/routes.py`
- `backend/app/services/refinement_stream.py`
- `backend/app/services/refinement_session.py`
- `backend/app/services/profile_patch.py`
- `config/prompts.yaml`
- `frontend/src/lib/types.ts`
- `frontend/src/components/RefinementPanel.tsx`

### Remove from the active 0.2 path

- Required one-question-per-turn prompt instructions.
- `QUESTIONS`
- `_QUESTION_VARIANTS`
- `_deterministic_question`
- `_strategy_deepening_question`
- `_refinement_reply_with_required_question`
- `_astream_fallback`
- Generic `AGENT_PENDING_FIELD` handling.
- Keyword-based reverse classification of newly generated questions.

The functions may remain temporarily for the explicit 0.1 path during
migration, but 0.2 code must not import or call them.

### Duplicate prevention

Each question must carry:

- `uncertainty_id`;
- semantic `kind`;
- `target`;
- reason;
- expected information gain.

Before displaying a question:

1. Reject an uncertainty already resolved.
2. Reject one already asked and awaiting an answer.
3. Reject a purpose-equivalent uncertainty that only changes wording.
4. Allow reopening only after a contradictory user statement or explicit
   request to revisit the subject.
5. If rejected, return control to the planner. Do not insert a replacement
   question from application code.

Attach the answer directly to its uncertainty identifier.

### Streaming behavior

Emit user-safe events:

```text
session_started
assumption_inferred
uncertainty_opened
question_asked
question_answered
question_blocked_duplicate
strategy_revised
build_started
blocker
done
```

Never stream a question token to the user until the structured decision has
been completely validated and deduplicated. This prevents a repeated question
from appearing before postprocessing can remove it.

### Compatibility

- Keep current topic-profile output compatible with `explore.save_topic_profile`.
- Preserve Gmail sender approval as an explicit user authorization step.
- Gmail discovery may be performed by a tool action, but the application must
  not infer approval for a sender.
- Preserve source selection and recency controls from the UI as explicit user
  authority.

### Tests

- Exact duplicate question is blocked.
- Paraphrased duplicate question is blocked.
- Answer is attached to the correct uncertainty.
- A contradiction reopens the uncertainty once.
- Clear initial request produces no question.
- Model outage displays a resumable blocker and no substitute prose.
- Invalid output displays no partial question.
- Gmail approval remains explicit.

### Exit criteria

- Zero active canned-question paths in 0.2.
- Zero silent inference fallback paths in 0.2.
- Benchmark interview question targets pass.

### Commit boundary

`feat(agentic-v2): replace refinement wizard with planner interview`

## 10. Module 4: Adaptive per-source search

### Goal

Let the application observe and revise source-specific searches through a
bounded tool loop.

### Add

- `backend/agents/research/search_controller.py`
- `backend/agents/research/search_tools.py`
- `backend/agents/research/observations.py`
- `backend/agents/research/query_policy.py`
- `backend/tests/test_search_controller.py`
- `backend/tests/test_query_lineage.py`
- `backend/tests/test_source_observations.py`

### Modify

- `backend/agents/discovery/runner.py`
- `backend/agents/discovery/adapters.py`
- `backend/agents/discovery/query_refiner.py`
- Individual adapter files as each source is migrated.

### Tool interface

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

Tools return structured results and never decide the next action themselves.

### Source observation

Every probe must report:

- result count;
- in-window count;
- unique URL and story-cluster count;
- estimated topic relevance;
- source authority or source-type mix;
- duplicate rate;
- entity and facet coverage;
- language or regional fit;
- error and timeout information;
- elapsed time;
- query budget consumed.

### Query lineage

Persist:

- source;
- query;
- intent;
- parent query attempt;
- mutation type;
- observation that caused mutation;
- expected gain;
- measured result;
- stop reason;
- final included article count.

### Migration order

1. `web_search`
2. `google_news`
3. `reddit`
4. `podcasts`
5. `foreign_media`
6. `academic`
7. `regulatory`
8. `hacker_news`
9. `youtube`
10. `markets`
11. `collections`
12. `gmail`

Private sources require policy and privacy tests before activation.

### Loop policy

- At most three probe rounds per source.
- At most the configured total query and model-call budget.
- Stop when expected gain falls below threshold.
- Do not widen the recency window.
- Do not remove must-have terms.
- Do not enable an unselected private source.
- Do not copy one generic expansion into every source.
- A high result count with poor relevance or high duplication requires
  diagnosis just as a low result count does.

### Tests

- Sparse results trigger a source-specific revision.
- Abundant irrelevant results trigger narrowing or replacement.
- Duplicate-heavy results trigger query diversification.
- High-quality coverage terminates without gratuitous expansion.
- Hard constraints survive every mutation.
- Same failed mutation is not repeated.
- Controller terminates at every budget boundary.
- Query attempts are attributable to final included stories.

### Exit criteria

- `web_search` passes the full controller contract before other sources migrate.
- All migrated sources produce query lineage.
- Legacy blanket expansion is inactive for migrated sources.

### Commit boundaries

Use one commit for controller infrastructure and one commit per source family,
for example:

```text
feat(agentic-v2): add adaptive search controller
feat(agentic-v2): migrate web and google news search loops
feat(agentic-v2): migrate community search loops
feat(agentic-v2): migrate private and specialist source loops
```

## 11. Module 5: Efficient build execution

### Goal

Remove expensive full-pipeline retries and unnecessary per-item model work while
preserving output quality.

### Add

- `backend/app/services/exploration_executor.py`
- `backend/app/services/source_retry.py`
- `backend/app/services/pipeline_budget.py`
- `backend/app/services/story_clustering.py`
- `backend/tests/test_source_only_retry.py`
- `backend/tests/test_pipeline_reuse.py`
- `backend/tests/test_story_clustering.py`

### Modify

- `backend/app/services/explore.py`
- `backend/agents/librarian/enrichment.py`
- `backend/app/services/brief_settings.py`
- `backend/app/services/exploration_progress.py`

### Refactor boundary

Extract orchestration from `explore.py` only as required for:

- attempt state;
- source-only retry;
- reuse of prior stage outputs;
- budget accounting;
- deterministic final target enforcement.

Do not combine this module with an unrelated rewrite of rendering or every
adapter.

### Required behavior

- Classify selected sources as required or preferred.
- Retry only a failed required lane.
- Reuse successful discovery, fetch, translation, enrichment, and audit work.
- Stop retrying if the source-only attempt cannot produce measurable gain.
- Do not restart when the brief already meets its target and only a preferred
  source is empty.
- Deterministically pre-rank all candidates.
- Model-review only the configured target plus a small buffer.
- Batch Librarian items rather than queueing one model request per article.
- Cache by content hash, model, prompt version, and task.
- Translate only candidates that survive early ranking.
- Cluster story duplicates before editorial work.
- Enforce the configured global visible-item target after source floors.

### Progress

Record stage durations separately for each attempt. A later attempt must not
inflate the first attempt's discovery duration.

### Tests

- Optional source starvation does not retry.
- Required source starvation retries only that source.
- Successful source outputs are reused byte-for-byte.
- No retry occurs after budget exhaustion.
- Final count matches the configured target.
- Source floors and hard requested-source requirements remain satisfied.
- Duplicate clusters contribute one canonical story unless the reading mode
  explicitly permits alternatives.

### Performance exit criteria

- Full retry rate below 10%.
- Median model calls at or below 20 on the benchmark.
- Median build below 4 minutes.
- p95 build below 10 minutes.
- Quality rubric does not regress.

### Commit boundary

`perf(agentic-v2): add source-only retries and bounded build execution`

## 12. Module 6: Brief evaluation and strategy memory

### Goal

Use completed-run evidence and user feedback to improve later runs without
allowing one signal to destabilize the strategy.

### Add

- `backend/agents/research/evaluator.py`
- `backend/agents/research/strategy_memory.py`
- `backend/agents/research/experiments.py`
- `backend/tests/test_brief_evaluator.py`
- `backend/tests/test_strategy_memory.py`
- `backend/tests/test_strategy_experiments.py`

### Modify

- `backend/app/db/feedback.py`
- `backend/app/services/explore.py`
- `backend/app/services/reporting.py`
- Feedback API types and brief feedback UI.

### Evaluation dimensions

- objective coverage;
- evidence quality;
- source diversity;
- novelty versus prior brief;
- story duplication;
- unsupported claims;
- query efficiency;
- source failures;
- reading-target adherence;
- user feedback;
- model and time cost.

### Feedback improvements

Extend binary useful/not-useful feedback with optional reasons:

```text
useful_angle
trusted_source
good_depth
too_repetitive
too_shallow
too_stale
off_topic
low_quality_source
```

Do not force the user to choose a reason.

### Learning policy

- Store feedback and run outcomes as evidence events.
- Require repeated evidence before durable promotion.
- Bound source-weight changes.
- Decay old inferred preferences.
- Keep explicit user corrections stronger than inferred behavior.
- Never learn a hard constraint from implicit feedback.
- Produce a `StrategyDelta` and pass it through the policy engine.

### Champion/challenger

- Keep one active champion strategy.
- Test at most one bounded challenger per scheduled topic.
- Compare on the same evaluation dimensions.
- Promote only after repeated measurable improvement.
- Persist the promotion evidence.
- Roll back by activating the prior immutable version.

### Tests

- One negative click cannot ban a source.
- Repeated topic-scoped signals produce a bounded preference change.
- User correction overrides inferred memory.
- Hard constraints never change from feedback.
- Challenger cannot become active without sufficient evidence.
- Rollback restores the exact prior strategy.

### Exit criteria

- Every completed scheduled run has an evaluation.
- Every automatic change cites persisted evidence.
- Every active strategy can be rolled back.

### Commit boundary

`feat(agentic-v2): add evidence-backed strategy learning`

## 13. Module 7: Canonical APIs and research events

### Goal

Make explorations and versioned strategies the single product truth, expose
compact research events, and eliminate oversized polling.

### Add

- `backend/app/services/research_events.py`
- `backend/app/api/research.py`
- `backend/tests/test_research_api.py`
- `backend/tests/test_research_events.py`
- `backend/tests/test_api_payload_bounds.py`

### Modify

- `backend/app/main.py`
- `backend/app/api/routes.py`
- `backend/app/api/admin.py`
- `backend/app/db/explorations.py`
- `backend/app/db/metrics.py`
- `backend/app/services/exploration_progress.py`

### Endpoints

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

### Event contract

Events contain:

- event type;
- session or exploration identifier;
- timestamp;
- status;
- concise action summary;
- observation or blocker;
- public metadata required by the UI.

Events must not contain:

- hidden reasoning;
- credentials;
- private document text;
- Gmail message bodies;
- raw model prompts containing private content.

### Canonical state

- `/brief` resolves the latest completed exploration for the relevant topic.
- Admin Status derives current and recent activity from explorations.
- Persist audit, editorial, critic, and quality decisions for explorations.
- Legacy digest records remain readable only for migration.

### Payloads

- Add paginated summary endpoints.
- Keep full candidate and reasoning detail behind an explicit detail endpoint.
- Use SSE for active-session and active-build events.
- Use ETags or compact status polling only as a fallback transport, not as
  substitute agent behavior.

### Tests

- `/brief` returns the latest completed exploration.
- Home, Admin, library, and brief identify the same current run.
- Admin initial payload remains under 150 KB in a large fixture.
- Progress events remain under 10 KB.
- Private source content never appears in research events.
- Exploration agent decisions appear in metrics.

### Exit criteria

- Exploration is canonical.
- No active page polls the full library during a build.

### Commit boundary

`feat(agentic-v2): make explorations canonical and stream research events`

## 14. Module 8: Agentic frontend

### Goal

Make autonomy legible without turning the product into a developer trace viewer.

### Add

- `frontend/src/components/research/ResearchSessionPanel.tsx`
- `frontend/src/components/research/AgentActivity.tsx`
- `frontend/src/components/research/StrategyHistory.tsx`
- `frontend/src/components/research/TodayDashboard.tsx`
- Focused hooks under `frontend/src/hooks/`.

### Modify

- `frontend/src/App.tsx`
- `frontend/src/lib/types.ts`
- `frontend/src/lib/appHelpers.ts`
- `frontend/src/components/RefinementPanel.tsx`
- `frontend/src/components/ConfirmationPanel.tsx`
- `frontend/src/components/admin/AdminApp.tsx`
- `frontend/src/styles.css`

### Interview experience

- Show the agent's current interpretation and strategy.
- Show inferred assumptions as editable statements, not mandatory questions.
- Display a question only when the backend emits validated `question_asked`.
- Keep the build action available when no blocker exists.
- When inference fails, show the real blocker and a Resume action.
- Never display a starter or fallback question.

### Research activity

Show concise events such as:

- "Testing a narrower Web query because initial results were mostly vendor
  marketing."
- "Stopped Reddit after two low-gain attempts."
- "Reused 42 previously fetched articles; retried Podcasts only."

Do not expose chain-of-thought or raw private source content.

### Product surfaces

Implement in this order:

1. Research session panel.
2. Active build activity.
3. Strategy history and rollback.
4. Today dashboard.
5. "What changed since last brief."
6. Archive search.
7. Reading modes and source health.

### UX corrections included in this module

- Replace the 365-entry recency selectors with compact units and validated
  numeric input or presets.
- Show the actual configured model even when it is unavailable.
- Paginate and search large Admin lists.
- Correct source labels and translation provenance.

### Tests

- Component tests for zero-question, one-question, blocker, resume, strategy
  revision, and rollback states.
- Browser flow for a clear request that builds without a question.
- Browser flow proving a paraphrased repeated question never renders.
- Payload and reconnect behavior for SSE.
- Accessibility checks for status announcements and controls.

### Exit criteria

- Users can understand what the application changed and why.
- Normal use does not require Admin.
- No UI path invents substitute text for a backend error.

### Commit boundaries

Use one commit per product surface rather than one frontend mega-commit.

## 15. Module 9: Migration, shadowing, and cutover

### Goal

Safely activate 0.2 and remove obsolete behavior only after evidence proves
equivalence or improvement.

### Add

- Explicit `MORNING_DISPATCH_RESEARCH_VERSION=1|2` configuration.
- Shadow-mode configuration for scheduled topics.
- Migration report and rollback command.
- Cutover tests.

### Version flag rules

- The flag selects a complete versioned behavior path.
- It must not silently switch from 2 to 1 after a model or runtime failure.
- A version-2 failure remains a version-2 blocker.
- The current version is visible in Admin Status and run metadata.

### Rollout

1. Run the 0.1 and 0.2 offline benchmark suites.
2. Run 0.2 planning in shadow mode for scheduled topics without publishing.
3. Compare query lineage, evaluation scores, latency, and model calls.
4. Review hard-constraint and privacy audit results.
5. Enable manual 0.2 briefs.
6. Enable scheduled 0.2 briefs.
7. Keep one release rollback window.
8. Archive the old refinement and digest paths after the rollback snapshot is
   verified.

### Cutover gates

- Zero canned-question calls in 0.2.
- Zero semantic fallback calls in 0.2.
- Zero repeated uncertainty purposes in benchmark and shadow sessions.
- At least 70% of clear requests use zero follow-up questions.
- Hard-constraint preservation is 100%.
- Full retry rate is below 10%.
- Median model calls are at or below 20.
- Median build is below 4 minutes and p95 below 10 minutes.
- Admin initial payload is below 150 KB.
- Active events are below 10 KB.
- Quality is at least the 0.1 baseline.
- Rollback is tested.

### Exit criteria

- 0.2 is the default.
- Legacy records remain readable.
- Legacy active code is removed in a separate reviewed commit.

### Commit boundary

`release: activate Morning Dispatch agentic 0.2`

## 16. Cross-module test matrix

| Behavior | Unit | Integration | Browser | Benchmark |
|---|---:|---:|---:|---:|
| Clear request asks no question | Planner | Session API | Yes | Yes |
| Genuine ambiguity asks once | Planner | Session API | Yes | Yes |
| Paraphrased duplicate blocked | Deduper | Stream | Yes | Yes |
| Model outage shows blocker | Planner | Session API | Yes | Yes |
| Hard constraint preserved | Policy | Search/build | — | Yes |
| Source query adapts to observation | Controller | Discovery | Activity view | Yes |
| Loop terminates within budget | Controller | Discovery | — | Yes |
| Source-only retry reuses work | Executor | Exploration | Activity view | Yes |
| Feedback creates bounded learning | Memory | Next run | History view | Yes |
| Strategy rollback is exact | Persistence | API | Yes | — |
| Exploration is canonical | Database | API | Yes | — |
| Payload limits hold | — | API | Browser network | Yes |

## 17. Pull request and commit strategy

Do not wait until all modules are complete to create a reviewable history.

Recommended sequence:

1. Baseline and CI.
2. Research types, persistence, and policy.
3. Planner.
4. Interview replacement.
5. Search-controller infrastructure.
6. Source-family migrations.
7. Efficient executor.
8. Evaluation and memory.
9. Canonical API and events.
10. Frontend surfaces.
11. Cutover.

Each commit should:

- have one behavioral purpose;
- include tests;
- avoid unrelated cleanup;
- leave the branch runnable;
- describe migration impact;
- include benchmark evidence when behavior or performance changes.

## 18. Stop conditions

Gemini must stop the active module and report the blocker when:

- the current branch is not `codex/agentic-v2`;
- the worktree contains overlapping unknown edits;
- a required model is unavailable for a live verification;
- a schema migration risks destructive data loss;
- the requested change requires weakening a privacy boundary;
- an implementation would silently reactivate canned questions or semantic
  fallback behavior;
- the full suite reveals a new regression that cannot be isolated safely;
- the module would require a new external service not authorized by this plan.

Do not bypass a stop condition with mock production behavior. Offline fixtures
are appropriate for tests, but live capability claims require live proof.

## 19. Gemini kickoff prompt

Use the following prompt to start implementation:

```text
You are implementing Morning Dispatch Agentic 0.2 in
/Users/macstudio/Apps/personal_intel on branch codex/agentic-v2.

Read AGENTIC_V2_PLAN.md and GEMINI_AGENTIC_V2_IMPLEMENTATION_PLAN.md completely.
Then inspect the repository files listed under "Existing implementation that
must be understood first."

Implement exactly one module at a time, beginning with Module 0. Before editing,
report:
1. the active module,
2. the exact files you expect to change,
3. the tests and acceptance criteria for that module,
4. any overlapping working-tree changes.

Do not implement later modules early. Do not invent canned questions, semantic
fallbacks, substitute AI output, or silent version fallback. Preserve hard user
constraints and privacy boundaries. Required model failure must produce a real,
resumable blocker.

After implementation, run the module tests and the repository-wide checks
specified in this plan. Report exact results, benchmark changes, remaining
risks, and the commit hash before proceeding.
```

## 20. Final definition of done

The implementation is complete only when:

- clear requests proceed without unnecessary user direction;
- questions are consequential, non-repeated, and purpose-tracked;
- model failure never produces canned substitute behavior;
- queries adapt independently to observed source results;
- agent actions and query lineage are auditable;
- pipeline retries are targeted and successful work is reused;
- completed briefs improve later strategy through bounded evidence-backed
  learning;
- explicit constraints and privacy controls remain authoritative;
- automatic strategy changes are versioned and reversible;
- exploration is the canonical product model;
- the UI exposes useful action summaries without private content or hidden
  reasoning;
- all cutover gates pass.
