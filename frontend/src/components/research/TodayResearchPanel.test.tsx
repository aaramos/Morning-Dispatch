import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Exploration, SourceStatusResponse } from "../../lib/types";
import { defaultSourceSelection } from "../../lib/types";
import { TodayResearchPanel } from "./TodayResearchPanel";

const runningExploration: Exploration = {
  exploration_id: "exploration-1",
  topic_id: "topic-1",
  mode: "show_now",
  research_version: 2,
  source_selection: { web_search: true },
  progress: {
    pipeline: { discovery: "done", editorial: "running" },
    sources: { web_search: { status: "done", candidate_count: 12 } },
  },
  status: "running",
  brief_ref: null,
  emailed: false,
  started_at: "2026-07-27T10:00:00-07:00",
  finished_at: null,
};

const sourceStatus: SourceStatusResponse = {
  sources: {
    web_search: { label: "Web", enabled: true, setup_required: false, reason: null },
    foreign_media: { label: "Foreign media", enabled: false, setup_required: false, reason: null },
    gmail: { label: "Gmail", enabled: false, setup_required: false, reason: null },
    podcasts: { label: "Podcasts", enabled: false, setup_required: false, reason: null },
    youtube: { label: "YouTube", enabled: false, setup_required: false, reason: null },
    collections: { label: "Collections", enabled: false, setup_required: false, reason: null },
    markets: { label: "Markets", enabled: false, setup_required: false, reason: null },
    reddit: { label: "Reddit", enabled: false, setup_required: false, reason: null },
    google_news: { label: "Google News", enabled: false, setup_required: false, reason: null },
    academic: { label: "Academic", enabled: false, setup_required: false, reason: null },
    regulatory: { label: "Regulatory", enabled: false, setup_required: false, reason: null },
    hacker_news: { label: "Hacker News", enabled: false, setup_required: false, reason: null },
  },
};

describe("TodayResearchPanel", () => {
  it("shows current stage, source results, and selected source health", () => {
    render(
      <TodayResearchPanel
        explorations={[runningExploration]}
        activeExploration={runningExploration}
        sourceStatus={sourceStatus}
        sourceSelection={defaultSourceSelection}
        now={new Date("2026-07-27T12:00:00-07:00")}
      />,
    );

    expect(screen.getByRole("heading", { name: "Research pulse" })).toBeTruthy();
    expect(screen.getByText("editorial: running")).toBeTruthy();
    expect(screen.getByText("done · 12 candidates")).toBeTruthy();
    expect(screen.getByText("Ready")).toBeTruthy();
  });
});
