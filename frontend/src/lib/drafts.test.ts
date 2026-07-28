import { beforeAll, beforeEach, describe, expect, it } from "vitest";

import {
  isInternalResearchFailureMessage,
  loadResearchVersionPreference,
  saveResearchVersionPreference,
  userSafeAgentActivitySummary,
} from "./drafts";

describe("research version preference", () => {
  beforeAll(() => {
    const values = new Map<string, string>();
    Object.defineProperty(window, "localStorage", {
      configurable: true,
      value: {
        get length() {
          return values.size;
        },
        clear: () => values.clear(),
        getItem: (key: string) => values.get(key) ?? null,
        key: (index: number) => [...values.keys()][index] ?? null,
        removeItem: (key: string) => values.delete(key),
        setItem: (key: string, value: string) => values.set(key, String(value)),
      } satisfies Storage,
    });
  });

  beforeEach(() => {
    window.localStorage.clear();
  });

  it("persists V1 and V2 selections", () => {
    saveResearchVersionPreference(2);
    expect(loadResearchVersionPreference()).toBe(2);

    saveResearchVersionPreference(1);
    expect(loadResearchVersionPreference()).toBe(1);
  });

  it("ignores missing or malformed stored values", () => {
    expect(loadResearchVersionPreference()).toBeNull();

    window.localStorage.setItem("morning_dispatch_research_version", "preview");
    expect(loadResearchVersionPreference()).toBeNull();
  });

  it("identifies internal orchestration failures that must not enter chat", () => {
    expect(isInternalResearchFailureMessage(
      "The research agent reached its autonomous action limit.",
    )).toBe(true);
    expect(isInternalResearchFailureMessage(
      "The research planner reached its configured search probe budget.",
    )).toBe(true);
    expect(isInternalResearchFailureMessage(
      "Are you planning a short border trip or the full peninsula?",
    )).toBe(false);
    expect(userSafeAgentActivitySummary(
      "report_blocker",
      "The research agent reached its autonomous action limit.",
    )).toBe("Planning attempt paused");
  });
});
