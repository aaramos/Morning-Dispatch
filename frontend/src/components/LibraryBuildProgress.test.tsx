import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { Exploration } from "../lib/types";
import { LibraryBuildProgress } from "./LibraryBuildProgress";

function failedExploration(): Exploration {
  return {
    exploration_id: "run-1",
    topic_id: "topic-1",
    mode: "show_now",
    research_version: 2,
    source_selection: { web_search: true },
    status: "failed",
    brief_ref: null,
    emailed: false,
    started_at: "2026-07-29T03:58:32Z",
    finished_at: "2026-07-29T04:02:32Z",
    progress: {
      pipeline: {
        discovery: "done",
        fetch: "done",
        summarize: "done",
        audit: "pending",
        rank: "running",
        review: "pending",
        done: "failed",
      },
      sources: {
        web_search: {
          status: "partial",
          candidate_count: 99,
          elapsed_ms: 6_580,
          message: "Adaptive source search used its bounded query budget.",
        },
        reddit: {
          status: "skipped",
          candidate_count: 0,
          message: "Source was turned off.",
        },
      },
      error: "Required librarian inference blocked (model_timeout:timeout)",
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
  };
}

describe("LibraryBuildProgress", () => {
  it("shows the real terminal failure and normalizes a stale running stage", () => {
    const { container } = render(
      <LibraryBuildProgress exploration={failedExploration()} />,
    );

    expect(screen.getByText("Build failed")).toBeTruthy();
    expect(screen.getByText(/Librarian model processing timed out/)).toBeTruthy();
    expect(screen.getByText(/Librarian stopped after 1 attempt/)).toBeTruthy();
    expect(screen.getByText(/99 candidates/)).toBeTruthy();
    expect(screen.queryByText(/Reddit/)).toBeNull();
    expect(container.querySelectorAll(".pipeline-pill.failed").length).toBe(2);
  });
});
