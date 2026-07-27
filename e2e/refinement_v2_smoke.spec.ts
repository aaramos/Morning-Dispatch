import { test, expect } from "@playwright/test";

test.describe("Agentic 0.2 Refinement Vertical Slice Smoke Test", () => {
  test("submits research request via canonical /api/explore/refinement-sessions facade", async ({ request }) => {
    // 1. Submit clear research request to canonical API endpoint
    const response = await request.post("/api/explore/refinement-sessions", {
      data: {
        statement: "Comprehensive research on quantum computing hardware developments in 2026",
      },
    });

    expect(response.status()).toBe(201);
    const data = await response.json();

    // 2. Validate response has valid structural session or research_version format
    expect(data.session_id || data.session?.session_id).toBeTruthy();

    if (data.first_action) {
      // Version 2 response contract
      const action = data.first_action;
      expect(["infer", "ask", "probe_search", "revise_strategy", "start_build", "report_blocker"]).toContain(action.action_kind);

      if (action.action_kind === "ask") {
        expect(action.uncertainty).toBeTruthy();
        expect(action.uncertainty.purpose_key || action.uncertainty.kind).toBeTruthy();
      }
    }
  });
});
