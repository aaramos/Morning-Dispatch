import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { Exploration } from "../lib/types";
import { ProgressPanel } from "./ProgressPanel";

const failedV2Exploration: Exploration = {
  exploration_id: "v2-failed",
  topic_id: "topic-v2",
  mode: "show_now",
  research_version: 2,
  source_selection: { web_search: true },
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
    error: "raw provider details must not be shown",
  },
  status: "failed",
  brief_ref: null,
  emailed: false,
  started_at: "2026-07-28T12:00:00Z",
  finished_at: "2026-07-28T12:01:00Z",
};

describe("ProgressPanel", () => {
  it("renders a safe V2 blocker and retries the same version", () => {
    const onRetryV2 = vi.fn();

    render(
      <ProgressPanel
        exploration={failedV2Exploration}
        sourceSelection={failedV2Exploration.source_selection}
        onRetryV2={onRetryV2}
      />,
    );

    expect(screen.getByRole("alert").textContent).toContain("V2 build paused");
    expect(screen.getByRole("alert").textContent).toContain(
      "Librarian could not complete the required AI step after 2 attempts.",
    );
    expect(screen.queryByText("raw provider details must not be shown")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Retry V2" }));
    expect(onRetryV2).toHaveBeenCalledTimes(1);
  });
});
