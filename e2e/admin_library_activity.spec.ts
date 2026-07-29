import { expect, test } from "@playwright/test";

const baseExploration = {
  topic_id: "topic-baja",
  mode: "show_now",
  research_version: 2,
  source_selection: { web_search: true },
  brief_ref: null,
  emailed: false,
  started_at: "2026-07-29T03:58:32Z",
  finished_at: null,
};

test("keeps active and recently failed explorations visible outside the archive", async ({ page }) => {
  await page.route("**/api/admin/status", (route) => route.fulfill({
    status: 200,
    contentType: "application/json",
    body: JSON.stringify({
      health: { headline: "Admin ready" },
      model: { catalog: { models: [], selected_local_model: null } },
    }),
  }));
  await page.route("**/api/explore/source-status", (route) => route.fulfill({
    status: 200,
    contentType: "application/json",
    body: JSON.stringify({ sources: {} }),
  }));
  await page.route("**/api/admin/brief-settings", (route) => route.fulfill({
    status: 200,
    contentType: "application/json",
    body: JSON.stringify({
      defaults: {
        lookback_hours: 168,
        content_limits: {
          total_items: 600,
          target_items: 30,
          lead_items: 6,
          quality_floor: "standard",
          per_source: {},
        },
      },
      pipeline_limits: {},
    }),
  }));
  await page.route("**/api/admin/gmail/allowlist", (route) => route.fulfill({
    status: 200,
    contentType: "application/json",
    body: JSON.stringify({ senders: [] }),
  }));
  await page.route("**/api/admin/library?*", (route) => route.fulfill({
    status: 200,
    contentType: "application/json",
    body: JSON.stringify({
      explorations: [],
      deleted_explorations: [],
      topics: [],
      digests: [],
      legacy_digests: [],
      meta: {
        page: 1,
        page_size: 25,
        search: "",
        totals: { explorations: 2 },
        has_more: false,
        payload_bytes: 1_000,
        payload_limit_bytes: 153_600,
        truncated_for_payload: false,
      },
    }),
  }));
  await page.route("**/api/admin/library/activity", (route) => route.fulfill({
    status: 200,
    contentType: "application/json",
    body: JSON.stringify({
      items: [{
        ...baseExploration,
        exploration_id: "run-active",
        display_name: "Baja bus itinerary",
        status: "running",
        queue_position: null,
        current_stage: "rank",
        elapsed_seconds: 72,
        heartbeat_at: "2026-07-29T03:59:44Z",
        latest_event: { sequence: 4, summary: "Ranking candidate stories." },
        progress: {
          pipeline: { discovery: "done", fetch: "done", rank: "running" },
          sources: {
            web_search: {
              status: "completed",
              candidate_count: 99,
              elapsed_ms: 6_580,
            },
          },
        },
      }],
      recent_items: [{
        ...baseExploration,
        exploration_id: "run-failed",
        display_name: "Earlier Baja attempt",
        status: "failed",
        finished_at: "2026-07-29T04:02:32Z",
        queue_position: null,
        current_stage: null,
        elapsed_seconds: 240,
        heartbeat_at: "2026-07-29T04:02:32Z",
        latest_event: { sequence: 11, summary: "Build failed." },
        progress: {
          pipeline: { discovery: "done", rank: "failed", done: "failed" },
          agentic_blocker: {
            status: "blocked",
            stage: "librarian",
            code: "model_timeout",
            attempts: 1,
            model_status: "timeout",
            safe_to_retry: true,
            semantic_fallback_used: false,
          },
        },
      }],
      meta: {
        active_count: 1,
        returned: 1,
        recent_count: 1,
        truncated: false,
        poll_after_ms: 60_000,
        payload_bytes: 2_000,
      },
    }),
  }));

  await page.goto("/admin?tab=library");

  await expect(page.getByRole("heading", { name: "Active explorations" })).toBeVisible();
  await expect(page.getByText("1 running · 0 queued")).toBeVisible();
  await expect(page.getByText("Baja bus itinerary")).toBeVisible();
  await expect(page.getByText(/1m 12s elapsed/)).toBeVisible();
  await expect(page.getByText(/99 candidates/)).toBeVisible();
  await expect(page.getByRole("heading", { name: "Recently finished" })).toBeVisible();
  await expect(page.getByText("Earlier Baja attempt")).toBeVisible();
  await expect(page.getByText("No brief generated")).toBeVisible();
  await expect(page.getByText(/Librarian stopped after 1 attempt/)).toBeVisible();
});
