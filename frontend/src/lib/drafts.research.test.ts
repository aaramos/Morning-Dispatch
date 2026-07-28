import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  clearResearchContinuity,
  loadResearchContinuity,
  saveResearchContinuity,
} from "./drafts";

describe("research continuity snapshots", () => {
  beforeEach(() => {
    const values = new Map<string, string>();
    Object.defineProperty(window, "localStorage", {
      configurable: true,
      value: {
        clear: () => values.clear(),
        getItem: (key: string) => values.get(key) ?? null,
        key: (index: number) => [...values.keys()][index] ?? null,
        get length() { return values.size; },
        removeItem: (key: string) => values.delete(key),
        setItem: (key: string, value: string) => values.set(key, value),
      } satisfies Storage,
    });
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-07-27T12:00:00Z"));
    clearResearchContinuity();
  });
  afterEach(() => vi.useRealTimers());

  it("restores agent activity and strategy history after session state is cleared", () => {
    saveResearchContinuity({
      statement: "Production AI agents",
      topicId: "topic-1",
      agentActivity: [{
        id: "activity-1",
        timestamp: "2026-07-27T11:59:00Z",
        summary: "Revised the source strategy",
        action_kind: "strategy_revised",
      }],
      strategyVersions: [{
        version_id: "strategy-2",
        version_number: 2,
        created_at: "2026-07-27T11:58:00Z",
        is_active: true,
        profile_snapshot: { depth: "practitioner" },
      }],
    });

    expect(loadResearchContinuity()).toEqual({
      statement: "Production AI agents",
      topicId: "topic-1",
      agentActivity: [expect.objectContaining({ id: "activity-1" })],
      strategyVersions: [expect.objectContaining({ version_id: "strategy-2" })],
    });
  });
});
