import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { AdminLibraryActivityItem } from "./adminLibrary";
import { ActiveExplorationsPanel } from "./ActiveExplorationsPanel";

function activeItem(status: "queued" | "running"): AdminLibraryActivityItem {
  return {
    exploration_id: `run-${status}`,
    topic_id: "topic-1",
    display_name: "Baja bus itinerary",
    mode: "show_now",
    research_version: 2,
    source_selection: { web_search: true },
    status,
    brief_ref: null,
    emailed: false,
    started_at: "2026-07-29T03:58:32Z",
    finished_at: null,
    queue_position: status === "queued" ? 2 : null,
    current_stage: status === "running" ? "rank" : null,
    elapsed_seconds: 72,
    heartbeat_at: "2026-07-29T03:59:44Z",
    latest_event: {
      sequence: 4,
      summary: status === "queued" ? "Waiting for the active build." : "Ranking candidate stories.",
    },
    progress: {
      queue: { status },
      pipeline: { discovery: "done", rank: status === "running" ? "running" : "pending" },
    },
  };
}

describe("ActiveExplorationsPanel", () => {
  it("shows queue position, live activity, elapsed time, and cancel control", () => {
    const onCancel = vi.fn();
    render(
      <ActiveExplorationsPanel
        items={[activeItem("running"), activeItem("queued")]}
        recentItems={[]}
        lastUpdatedAt={Date.now()}
        connectionError={null}
        busy={false}
        onCancel={onCancel}
      />,
    );

    expect(screen.getByText("1 running · 1 queued")).toBeTruthy();
    expect(screen.getByText(/1m 12s elapsed/)).toBeTruthy();
    expect(screen.getByText(/Queue position 2/)).toBeTruthy();
    expect(screen.getByText(/Ranking candidate stories/)).toBeTruthy();
    fireEvent.click(screen.getAllByRole("button", { name: "Stop build" })[0]);
    expect(onCancel).toHaveBeenCalledWith("run-running");
  });

  it("discloses polling failures instead of silently hiding them", () => {
    render(
      <ActiveExplorationsPanel
        items={[]}
        recentItems={[]}
        lastUpdatedAt={null}
        connectionError="Network error"
        busy={false}
        onCancel={() => undefined}
      />,
    );

    expect(screen.getByRole("alert").textContent).toContain("Progress updates interrupted");
    expect(screen.getByText(/No explorations are currently building/)).toBeTruthy();
  });

  it("keeps a recent failure visible when no brief was generated", () => {
    const failed = {
      ...activeItem("running"),
      status: "failed" as const,
      finished_at: "2026-07-29T04:02:32Z",
      brief_ref: null,
      progress: {
        pipeline: { rank: "failed", done: "failed" },
        error: "Required librarian inference blocked",
      },
    };
    render(
      <ActiveExplorationsPanel
        items={[]}
        recentItems={[failed]}
        lastUpdatedAt={Date.now()}
        connectionError={null}
        busy={false}
        onCancel={() => undefined}
      />,
    );

    expect(screen.getByText("Recently finished")).toBeTruthy();
    expect(screen.getByText("No brief generated")).toBeTruthy();
    expect(screen.getByText("Build failed")).toBeTruthy();
  });
});
