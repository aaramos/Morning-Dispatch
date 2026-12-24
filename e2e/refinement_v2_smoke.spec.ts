import { expect, test } from "@playwright/test";

// Deterministic source readiness: the app fetches GET /api/explore/source-status
// asynchronously in loadStatics() (App.tsx:396). Without mocking it, tests that
// go straight from page.goto to interacting lose the race against the real
// backend round-trip, and startFlow() opens the EnableSourceModal because a null
// status is treated as "no sources enabled". Only web_search is exercised here.
// See t_84e6a712.
test.beforeEach(async ({ page }) => {
  await page.route("**/api/explore/source-status", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        sources: {
          web_search: { label: "Web Search", enabled: true, setup_required: false, reason: null },
        },
      }),
    });
  });
});

// Wait for source readiness before interacting. The app fetches source-status
// asynchronously; clicking "Start conversation" before it resolves opens the
// EnableSourceModal (null status == "no sources enabled"). The Web source chip
// exposes readiness via data-source-state (available/selected). See t_84e6a712.
async function waitForWebSearchReady(page: import("@playwright/test").Page) {
  await expect(
    page.locator('button[data-source-state="available"], button[data-source-state="selected"]').filter({ hasText: "Web" }),
  ).toBeVisible();
}

const exploration = {
  exploration_id: "e2e-agentic-exploration",
  topic_id: "e2e-agentic-topic",
  mode: "show_now",
  research_version: 2,
  source_selection: { web_search: true },
  progress: {
    pipeline: { discovery: "done", done: "done" },
    sources: {},
    brief: {
      title: "Agentic 0.2 E2E Brief",
      html_path: "/api/explore/explorations/e2e-agentic-exploration/brief/html",
      candidate_count: 3,
    },
  },
  status: "complete",
  brief_ref: "e2e-agentic-exploration.html",
  emailed: false,
  started_at: "2026-07-27T12:00:00Z",
  finished_at: "2026-07-27T12:01:00Z",
};

test("uses the canonical V2 interview facade and triggers the normal build UI", async ({ page }) => {
  let buildPayload: Record<string, unknown> | null = null;
  await page.route("**/api/explore/topic-profiles/build", async (route) => {
    buildPayload = route.request().postDataJSON() as Record<string, unknown>;
    await route.fulfill({
      status: 202,
      contentType: "application/json",
      body: JSON.stringify({
        topic_profile: {
          topic_id: exploration.topic_id,
          statement: "Open-source AI agent frameworks",
          profile: buildPayload,
          schedule: null,
          created_at: "2026-07-27T12:00:00Z",
          updated_at: "2026-07-27T12:00:00Z",
        },
        exploration: { ...exploration, status: "queued", progress: { queue: { status: "queued" } } },
      }),
    });
  });
  await page.route("**/api/explore/explorations/e2e-agentic-exploration", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(exploration),
    });
  });
  await page.route("**/api/explore/explorations/e2e-agentic-exploration/brief/html", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "text/html",
      body: "<html><body><h1>Agentic 0.2 E2E Brief</h1></body></html>",
    });
  });

  await page.goto("/");
  const stableVersion = page.getByRole("button", { name: /V1 Stable/i });
  const previewVersion = page.getByRole("button", { name: /V2 Preview/i });
  await expect(stableVersion).toHaveAttribute("aria-pressed", "true");
  await previewVersion.click();
  await expect(previewVersion).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByRole("heading", { name: "Research pulse" })).toBeVisible();
  await expect(
    page.getByRole("listitem").filter({ hasText: "Web" }).getByText("Ready"),
  ).toBeVisible();
  await expect(page.getByRole("heading", { name: "What should Dispatch research?" })).toBeVisible();
  await page.getByLabel("Research request").fill(
    "Open-source AI agent frameworks",
  );
  await page.getByRole("button", { name: "Start conversation" }).click();

  await expect(page.getByTestId("agentic-research-workspace")).toBeVisible();
  const workspace = page.getByTestId("agentic-research-workspace");
  await expect(workspace.getByRole("heading", { name: "Conversation with Dispatch" })).toBeVisible();
  // The hidden "Current interpretation" textarea can hold the same text.
  await expect(
    workspace.getByRole("paragraph").filter({ hasText: "Open-source AI agent frameworks" }),
  ).toBeVisible();
  await expect(
    workspace.getByText("Should this brief favor technical depth or a concise overview?"),
  ).toBeVisible();
  await expect(workspace.getByLabel("Current interpretation")).toBeHidden();
  await workspace.getByText("Review or adjust what Dispatch inferred").click();
  await workspace.getByLabel("Current interpretation").fill("Production-grade agent framework reliability");
  await workspace.getByLabel("Must include").fill("evaluation harnesses");
  await page.getByPlaceholder("Reply naturally…").fill("Favor technical depth.");
  await page.getByRole("button", { name: "Send" }).click();
  await expect.poll(() => buildPayload).not.toBeNull();
  expect(String(buildPayload?.refinement_session_id || "")).not.toEqual("");
  expect(buildPayload?.research_version).toBe(2);
  expect(buildPayload?.scope).toBe("Production-grade agent framework reliability");
  expect(buildPayload?.must_have_terms).toEqual(["evaluation harnesses"]);
  await expect(page).toHaveURL(/e2e-agentic-exploration\/brief\/html/);
  await expect(page.getByRole("heading", { name: "Agentic 0.2 E2E Brief" })).toBeVisible();
});

test("shows a retryable V2 blocker when startup fails before session creation", async ({ page }) => {
  let streamPayload: Record<string, unknown> | null = null;
  await page.route("**/api/explore/refinement-sessions/stream", async (route) => {
    streamPayload = route.request().postDataJSON() as Record<string, unknown>;
    await route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      body: 'data: {"event":"blocker","session_id":"unstarted","research_version":2,"summary":"The V2 planner could not start."}\n\n',
    });
  });

  await page.goto("/");
  await waitForWebSearchReady(page);
  await page.getByRole("button", { name: /V2 Preview/i }).click();
  await expect(page.getByRole("button", { name: /V2 Preview/i })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await page.getByLabel("Research request").fill(
    "A V2 request that encounters an outage",
  );
  await page.getByRole("button", { name: "Start conversation" }).click();

  const workspace = page.getByTestId("agentic-research-workspace");
  await expect(workspace).toBeVisible();
  await expect(workspace.getByRole("alert")).toContainText(
    "The V2 planner could not start.",
  );
  await expect(workspace.getByRole("alert")).not.toContainText("fallback");
  await expect(
    workspace.locator(".research-conversation").getByText(
      "The V2 planner could not start.",
    ),
  ).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Retry V2" })).toBeVisible();
  expect(streamPayload?.research_version).toBe(2);
  await expect(page.getByRole("button", { name: /V2 Preview/i })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await expect(page.getByRole("button", { name: /V1 Stable/i })).toHaveAttribute(
    "aria-pressed",
    "false",
  );
  await expect
    .poll(() => page.evaluate(() => localStorage.getItem("morning_dispatch_research_version")))
    .toBe("2");
});

test("starts a clear V2 request without rendering an interview question", async ({ page }) => {
  let buildPayload: Record<string, unknown> | null = null;
  const profile = {
    statement: "AI infrastructure launches in the last 24 hours",
    scope: "AI infrastructure launches in the last 24 hours",
    source_selection: { web_search: true },
    lookback_hours: 24,
  };
  await page.route("**/api/explore/refinement-sessions/stream", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      body: [
        {
          event: "session_started",
          session_id: "clear-session",
          research_version: 2,
          statement: profile.statement,
          status: "active",
          profile,
        },
        {
          event: "assistant_message",
          session_id: "clear-session",
          research_version: 2,
          action_kind: "start_build",
          message_id: "clear-build-message",
          content: "I understand the request and have enough detail to begin the research.",
        },
        {
          event: "build_started",
          session_id: "clear-session",
          research_version: 2,
          action_kind: "start_build",
          summary: "The request is clear and ready to build.",
          profile,
        },
        {
          event: "done",
          session_id: "clear-session",
          research_version: 2,
          status: "ready",
          profile,
        },
      ].map((event) => `data: ${JSON.stringify(event)}\n\n`).join(""),
    });
  });
  await page.route("**/api/explore/topic-profiles/build", async (route) => {
    buildPayload = route.request().postDataJSON() as Record<string, unknown>;
    await route.fulfill({
      status: 202,
      contentType: "application/json",
      body: JSON.stringify({
        topic_profile: {
          topic_id: "clear-topic",
          statement: profile.statement,
          profile: buildPayload,
          schedule: null,
          created_at: "2026-07-27T12:00:00Z",
          updated_at: "2026-07-27T12:00:00Z",
        },
        exploration: {
          ...exploration,
          exploration_id: "clear-exploration",
          topic_id: "clear-topic",
          status: "queued",
          progress: { queue: { status: "queued" } },
        },
      }),
    });
  });

  await page.goto("/");
  await waitForWebSearchReady(page);
  await page.getByRole("button", { name: /V2 Preview/i }).click();
  await page.getByLabel("Research request").fill(profile.statement);
  await page.getByRole("button", { name: "Start conversation" }).click();

  await expect.poll(() => buildPayload).not.toBeNull();
  await expect(page.getByText(/answer will materially change/i)).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Send" })).toHaveCount(0);
  expect(buildPayload?.refinement_session_id).toBe("clear-session");
  expect(buildPayload?.research_version).toBe(2);
});

test("keeps V2 selected and retries a failed build as V2", async ({ page }) => {
  const profile = {
    statement: "Reliability failures in production AI agents",
    scope: "Reliability failures in production AI agents",
    source_selection: { web_search: true },
  };
  const failedExploration = {
    ...exploration,
    exploration_id: "failed-v2-exploration",
    topic_id: "failed-v2-topic",
    status: "failed",
    brief_ref: null,
    progress: {
      pipeline: { done: "failed" },
      agentic_inference: {
        status: "blocked",
        semantic_fallback_count: 0,
      },
      agentic_blocker: {
        status: "blocked",
        stage: "librarian",
        code: "invalid_response",
        model_status: "schema_error",
        attempts: 2,
        safe_to_retry: true,
        semantic_fallback_used: false,
      },
      error: "raw provider failure details",
    },
  };
  let rebuildPayload: Record<string, unknown> | null = null;

  await page.route("**/api/explore/refinement-sessions/stream", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      body: [
        {
          event: "session_started",
          session_id: "failed-v2-session",
          research_version: 2,
          statement: profile.statement,
          status: "active",
          profile,
        },
        {
          event: "build_started",
          session_id: "failed-v2-session",
          research_version: 2,
          action_kind: "start_build",
          summary: "Ready to build.",
          profile,
        },
        {
          event: "done",
          session_id: "failed-v2-session",
          research_version: 2,
          status: "ready",
          profile,
        },
      ].map((event) => `data: ${JSON.stringify(event)}\n\n`).join(""),
    });
  });
  await page.route("**/api/explore/topic-profiles/build", async (route) => {
    await route.fulfill({
      status: 202,
      contentType: "application/json",
      body: JSON.stringify({
        topic_profile: {
          topic_id: failedExploration.topic_id,
          statement: profile.statement,
          profile,
          schedule: null,
          created_at: "2026-07-28T12:00:00Z",
          updated_at: "2026-07-28T12:00:00Z",
        },
        exploration: {
          ...failedExploration,
          status: "queued",
          progress: { queue: { status: "queued" } },
        },
      }),
    });
  });
  await page.route(
    "**/api/explore/explorations/failed-v2-exploration/rebuild",
    async (route) => {
      rebuildPayload = route.request().postDataJSON() as Record<string, unknown>;
      await route.fulfill({
        status: 202,
        contentType: "application/json",
        body: JSON.stringify({
          exploration: {
            ...failedExploration,
            status: "queued",
            progress: { queue: { status: "queued" } },
          },
        }),
      });
    },
  );
  await page.route(
    "**/api/explore/explorations/failed-v2-exploration",
    async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(failedExploration),
      });
    },
  );

  await page.goto("/");
  await waitForWebSearchReady(page);
  await page.getByRole("button", { name: /V2 Preview/i }).click();
  await page.getByLabel("Research request").fill(
    profile.statement,
  );
  await page.getByRole("button", { name: "Start conversation" }).click();

  const blocker = page.getByRole("alert").filter({ hasText: "V2 build paused" });
  await expect(blocker).toContainText(
    "Librarian could not complete the required AI step after 2 attempts.",
  );
  await expect(blocker).not.toContainText("raw provider failure details");
  await expect(page.getByRole("button", { name: /V2 Preview/i })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await expect(page.getByRole("button", { name: /V1 Stable/i })).toHaveAttribute(
    "aria-pressed",
    "false",
  );

  await blocker.getByRole("button", { name: "Retry V2" }).click();
  await expect.poll(() => rebuildPayload).not.toBeNull();
  expect(rebuildPayload?.research_version).toBe(2);
});

test("persists an explicit V2 choice while the deployment default remains V1", async ({ page }) => {
  await page.route("**/api/admin/status", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        system: {
          research_version: 1,
          supported_research_versions: [1, 2],
          per_request_research_version: true,
        },
      }),
    });
  });

  await page.goto("/");
  await expect(page.getByRole("button", { name: /V1 Stable/i })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await page.getByRole("button", { name: /V2 Preview/i }).click();
  await page.reload();

  await expect(page.getByRole("button", { name: /V2 Preview/i })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await expect
    .poll(() => page.evaluate(() => localStorage.getItem("morning_dispatch_research_version")))
    .toBe("2");

  await page.getByRole("button", { name: /V1 Stable/i }).click();
  await expect(page.getByRole("button", { name: /V1 Stable/i })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await page.reload();
  await expect(page.getByRole("button", { name: /V1 Stable/i })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await expect
    .poll(() => page.evaluate(() => localStorage.getItem("morning_dispatch_research_version")))
    .toBe("1");
});

test("does not render a paraphrased duplicate uncertainty on the next V2 turn", async ({ page }) => {
  let streamCalls = 0;
  let buildPayload: Record<string, unknown> | null = null;
  const profile = {
    statement: "Quantum computing progress",
    scope: "Quantum computing progress",
    source_selection: { web_search: true },
  };
  await page.route("**/api/explore/refinement-sessions/stream", async (route) => {
    streamCalls += 1;
    const events = streamCalls === 1
      ? [
          {
            event: "session_started",
            session_id: "dedupe-session",
            research_version: 2,
            statement: profile.statement,
            status: "active",
            profile,
          },
          {
            event: "assistant_message",
            session_id: "dedupe-session",
            research_version: 2,
            action_kind: "ask",
            message_id: "depth-question-message",
            content: "I can tune this for a technical or concise audience.\n\nShould the brief favor technical depth or a concise overview?",
          },
          {
            event: "question_asked",
            session_id: "dedupe-session",
            research_version: 2,
            action_kind: "ask",
            uncertainty_id: "uncertainty-depth",
            kind: "depth_preference",
            target: "depth",
            purpose_key: "depth_preference",
            question: "Should the brief favor technical depth or a concise overview?",
            reason: "The answer changes retrieval depth.",
            expected_information_gain: 0.8,
          },
        ]
      : [
          {
            event: "question_answered",
            session_id: "dedupe-session",
            research_version: 2,
            uncertainty_id: "uncertainty-depth",
            summary: "The depth preference was answered.",
            profile: { ...profile, depth: "technical" },
          },
          {
            event: "question_blocked_duplicate",
            session_id: "dedupe-session",
            research_version: 2,
            uncertainty_id: "different-id-same-purpose",
            summary: "A paraphrased duplicate uncertainty was blocked.",
            profile: { ...profile, depth: "technical" },
          },
          {
            event: "assistant_message",
            session_id: "dedupe-session",
            research_version: 2,
            action_kind: "start_build",
            message_id: "dedupe-build-message",
            content: "I’ve incorporated the technical-depth preference and can start the research.",
          },
          {
            event: "build_started",
            session_id: "dedupe-session",
            research_version: 2,
            action_kind: "start_build",
            summary: "The plan is ready after the answer.",
            profile: { ...profile, depth: "technical" },
          },
        ];
    await route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      body: events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(""),
    });
  });
  await page.route("**/api/explore/topic-profiles/build", async (route) => {
    buildPayload = route.request().postDataJSON() as Record<string, unknown>;
    await route.fulfill({
      status: 202,
      contentType: "application/json",
      body: JSON.stringify({
        topic_profile: {
          topic_id: "dedupe-topic",
          statement: profile.statement,
          profile: buildPayload,
          schedule: null,
          created_at: "2026-07-27T12:00:00Z",
          updated_at: "2026-07-27T12:00:00Z",
        },
        exploration: {
          ...exploration,
          exploration_id: "dedupe-exploration",
          topic_id: "dedupe-topic",
          status: "queued",
          progress: { queue: { status: "queued" } },
        },
      }),
    });
  });

  await page.goto("/");
  await waitForWebSearchReady(page);
  await page.getByRole("button", { name: /V2 Preview/i }).click();
  await page.getByLabel("Research request").fill(profile.statement);
  await page.getByRole("button", { name: "Start conversation" }).click();
  await expect(
    page.getByTestId("agentic-research-workspace").getByText(
      "Should the brief favor technical depth or a concise overview?",
    ).first(),
  ).toBeVisible();

  await page.getByPlaceholder("Reply naturally…").fill("Use technical depth.");
  await page.getByRole("button", { name: "Send" }).click();

  await expect.poll(() => buildPayload).not.toBeNull();
  await expect(page.getByText("Which technical depth should it use?")).toHaveCount(0);
  await expect(
    page.getByText("A paraphrased duplicate uncertainty was blocked."),
  ).toBeVisible();
  expect(streamCalls).toBe(2);
});

test("rolls back to an exact prior strategy version and refreshes history", async ({ page }) => {
  const topicId = "e2e-strategy-topic";
  let activeVersionId = "strategy-v2";
  let rollbackTarget: string | null = null;
  const strategyVersions = () => [
    {
      version_id: "strategy-v1",
      version_number: 1,
      created_at: "2026-07-26T12:00:00Z",
      is_active: activeVersionId === "strategy-v1",
      profile_snapshot: { depth: "concise", must_have_terms: ["evaluation"] },
    },
    {
      version_id: "strategy-v2",
      version_number: 2,
      created_at: "2026-07-27T12:00:00Z",
      is_active: activeVersionId === "strategy-v2",
      profile_snapshot: { depth: "technical", must_have_terms: ["evaluation"] },
    },
  ];

  await page.addInitScript(({ storedTopicId }) => {
    window.localStorage.setItem("morning_dispatch_research_version", "2");
    window.localStorage.setItem(
      "morning_dispatch_active_conversation",
      JSON.stringify({
        saved_at: Date.now(),
        flow: "refining",
        statement: "Production AI evaluation",
        submittedInterest: "Production AI evaluation",
        session: null,
        agenticSession: {
          session_id: "e2e-strategy-session",
          statement: "Production AI evaluation",
          profile: {
            statement: "Production AI evaluation",
            scope: "Production AI evaluation",
            must_have_terms: ["evaluation"],
            source_selection: { web_search: true },
          },
          status: "active",
          topic_id: storedTopicId,
          research_version: 2,
          created_at: "2026-07-27T12:00:00Z",
          updated_at: "2026-07-27T12:00:00Z",
        },
        agenticUncertainty: null,
        agenticBlocker: null,
        agenticProfileEdits: {},
        agentActivity: [],
        strategyVersions: [],
        answer: "",
        topicProfile: null,
        draft: { lookback_hours: 24, sourceScopeTouched: true },
        sourceSelection: { web_search: true },
        foreignRegionsDraft: [],
        refinementTargetExplorationId: null,
      }),
    );
  }, { storedTopicId: topicId });

  await page.route(`**/api/research/topics/${topicId}/strategies`, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(strategyVersions()),
    });
  });
  await page.route(
    `**/api/research/topics/${topicId}/strategies/strategy-v1/rollback`,
    async (route) => {
      rollbackTarget = "strategy-v1";
      activeVersionId = "strategy-v1";
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(strategyVersions()[0]),
      });
    },
  );

  await page.goto("/");
  const history = page.getByRole("region", { name: "Research history" });
  const workspace = page.getByTestId("agentic-research-workspace");
  await expect(workspace).toBeVisible();
  await workspace.getByText("View agent decisions and strategy history").click();
  await expect(workspace.getByText("Version 2")).toBeVisible();
  await expect(
    workspace.getByRole("button", { name: "Roll back to strategy version 1" }),
  ).toBeVisible();

  await workspace.getByRole(
    "button",
    { name: "Roll back to strategy version 1" },
  ).click();

  await expect.poll(() => rollbackTarget).toBe("strategy-v1");
  await expect(
    workspace.getByText("Version 1").locator("..").getByText("Active"),
  ).toBeVisible();
  await expect(history).toHaveCount(0);
});
