import { describe, expect, it } from "vitest";
import type { Exploration, LibraryResponse } from "../../lib/types";
import {
  mergeLibraryActivity,
  type AdminLibraryActivity,
  type AdminLibraryActivityItem,
} from "./adminLibrary";

function exploration(
  exploration_id: string,
  status: Exploration["status"],
): Exploration {
  return {
    exploration_id,
    topic_id: "topic-1",
    mode: "show_now",
    research_version: 1,
    source_selection: { web_search: true },
    progress: { queue: { status } },
    status,
    brief_ref: null,
    emailed: false,
    started_at: "2026-07-27T12:00:00Z",
    finished_at: null,
  };
}

function activityExploration(
  exploration_id: string,
  status: Exploration["status"],
): AdminLibraryActivityItem {
  return {
    ...exploration(exploration_id, status),
    display_name: "Test exploration",
    queue_position: status === "queued" ? 1 : null,
    current_stage: status === "running" ? "discovery" : null,
    elapsed_seconds: 10,
    heartbeat_at: "2026-07-27T12:00:10Z",
    latest_event: null,
  };
}

function library(item: Exploration): LibraryResponse {
  return {
    explorations: [item],
    deleted_explorations: [],
    topics: [],
    digests: [],
    legacy_digests: [],
  };
}

describe("mergeLibraryActivity", () => {
  it("updates an active row from the compact polling response", () => {
    const activity: AdminLibraryActivity = {
      items: [activityExploration("run-1", "running")],
      meta: {
        active_count: 1,
        returned: 1,
        truncated: false,
        poll_after_ms: 2200,
        payload_bytes: 500,
      },
    };

    const result = mergeLibraryActivity(
      library(exploration("run-1", "queued")),
      activity,
    );

    expect(result.library.explorations[0].status).toBe("running");
    expect(result.terminalDetected).toBe(false);
  });

  it("requests one full refresh when an active build leaves a complete snapshot", () => {
    const activity: AdminLibraryActivity = {
      items: [],
      meta: {
        active_count: 0,
        returned: 0,
        truncated: false,
        poll_after_ms: 2200,
        payload_bytes: 100,
      },
    };

    expect(
      mergeLibraryActivity(
        library(exploration("run-1", "running")),
        activity,
      ).terminalDetected,
    ).toBe(true);
  });

  it("does not infer completion from a truncated activity page", () => {
    const activity: AdminLibraryActivity = {
      items: [],
      meta: {
        active_count: 5,
        returned: 0,
        truncated: true,
        poll_after_ms: 2200,
        payload_bytes: 100,
      },
    };

    expect(
      mergeLibraryActivity(
        library(exploration("run-1", "running")),
        activity,
      ).terminalDetected,
    ).toBe(false);
  });
});
