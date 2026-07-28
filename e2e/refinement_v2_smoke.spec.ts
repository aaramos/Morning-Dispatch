import { expect, test } from "@playwright/test";

const exploration = {
  exploration_id: "e2e-agentic-exploration",
  topic_id: "e2e-agentic-topic",
  mode: "show_now",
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

  const webSource = page.getByRole("button", { name: "🌐 Web" });
  // Wait for source-status hydration. Clicking while status is still null
  // toggles the default Web selection off instead of selecting it.
  await expect(webSource).toHaveAttribute("aria-pressed", "true");
  await page.getByPlaceholder("Describe what you're interested in?").fill(
    "Open-source AI agent frameworks",
  );
  await page.getByRole("button", { name: "Submit" }).click();

  await expect(page.getByTestId("agentic-research-workspace")).toBeVisible();
  const workspace = page.getByTestId("agentic-research-workspace");
  await expect(workspace.getByRole("heading", { name: "Agentic Research Session" })).toBeVisible();
  await expect(workspace.getByRole("heading", { name: "What I understand" })).toBeVisible();
  await workspace.getByLabel("Current interpretation").fill("Production-grade agent framework reliability");
  await workspace.getByLabel("Must include").fill("evaluation harnesses");
  await expect(page.getByText("Should this brief favor technical depth or a concise overview?")).toBeVisible();
  await page.getByPlaceholder("Type your response...").fill("Favor technical depth.");
  await page.getByRole("button", { name: "Submit Answer" }).click();
  await expect.poll(() => buildPayload).not.toBeNull();
  expect(String(buildPayload?.refinement_session_id || "")).not.toEqual("");
  expect(buildPayload?.scope).toBe("Production-grade agent framework reliability");
  expect(buildPayload?.must_have_terms).toEqual(["evaluation harnesses"]);
  await expect(page).toHaveURL(/e2e-agentic-exploration\/brief\/html/);
  await expect(page.getByRole("heading", { name: "Agentic 0.2 E2E Brief" })).toBeVisible();
});

test("shows a retryable V2 blocker when startup fails before session creation", async ({ page }) => {
  await page.route("**/api/explore/refinement-sessions/stream", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      body: 'data: {"event":"blocker","session_id":"unstarted","research_version":2,"summary":"The V2 planner could not start."}\n\n',
    });
  });

  await page.goto("/");
  await page.getByRole("button", { name: /V2 Preview/i }).click();
  await expect(page.getByRole("button", { name: /V2 Preview/i })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await expect(page.getByRole("button", { name: "🌐 Web" })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await page.getByPlaceholder("Describe what you're interested in?").fill(
    "A V2 request that encounters an outage",
  );
  await page.getByRole("button", { name: "Submit" }).click();

  const workspace = page.getByTestId("agentic-research-workspace");
  await expect(workspace).toBeVisible();
  await expect(workspace.getByRole("alert")).toContainText("The V2 planner could not start.");
  await expect(
    workspace.getByText("The V2 planner could not start.").first(),
  ).toBeVisible();
  await expect(page.getByRole("button", { name: "Retry V2" })).toBeVisible();
});
