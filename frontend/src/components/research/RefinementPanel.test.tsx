import { render, screen } from "@testing-library/react";
import { describe, it, expect } from "vitest";
import React from "react";
import { ResearchSessionPanel } from "./ResearchSessionPanel";

describe("RefinementPanel Component", () => {
  it("renders version 2 research session panel when session version is 2", () => {
    const v2Session = {
      research_version: 2 as const,
      session: {
        session_id: "s_v2_1",
        statement: "Quantum AI research",
        profile: {},
        status: "active",
        created_at: "2026-07-27T12:00:00Z",
        updated_at: "2026-07-27T12:00:00Z",
      },
      first_action: {
        id: "act_1",
        session_id: "s_v2_1",
        action_kind: "start_build" as const,
        summary: "Clear request proceeding to build",
      },
    };

    render(
      <ResearchSessionPanel
        statement={v2Session.session.statement}
        onSubmitAnswer={() => {}}
        onStartBuild={() => {}}
      />
    );

    expect(screen.getByText("Agentic Research Session")).toBeTruthy();
    expect(screen.getByText("Quantum AI research")).toBeTruthy();
    expect(screen.getByText("Proceed & Build Brief")).toBeTruthy();
  });
});
