import { render, screen } from "@testing-library/react";
import { describe, it, expect } from "vitest";
import React from "react";
import { AgentActivity } from "./AgentActivity";

describe("AgentActivity", () => {
  it("renders empty state message when no items exist", () => {
    render(<AgentActivity items={[]} />);
    expect(screen.getByText("No agent activity recorded yet.")).toBeTruthy();
  });

  it("renders activity log items", () => {
    const items = [
      {
        id: "act_1",
        timestamp: "2026-07-27T12:00:00Z",
        summary: "Inferred assumption: focus on latest LLMs",
        action_kind: "infer",
      },
    ];

    render(<AgentActivity items={items} />);
    expect(screen.getByText("Agent Action History")).toBeTruthy();
    expect(screen.getByText("infer")).toBeTruthy();
    expect(screen.getByText("Inferred assumption: focus on latest LLMs")).toBeTruthy();
  });
});
