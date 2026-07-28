import { render, screen, fireEvent } from "@testing-library/react";
import { describe, it, expect, vi } from "vitest";
import React from "react";
import { ResearchSessionPanel } from "./ResearchSessionPanel";

describe("ResearchSessionPanel", () => {
  it("renders statement and build button when no questions or blockers exist", () => {
    const onBuild = vi.fn();
    render(
      <ResearchSessionPanel
        statement="Research AI market"
        onSubmitAnswer={() => {}}
        onStartBuild={onBuild}
      />
    );

    expect(screen.getByText("Agentic Research Session")).toBeTruthy();
    expect(screen.getByText("Research AI market")).toBeTruthy();

    const buildBtn = screen.getByText("Proceed & Build Brief");
    fireEvent.click(buildBtn);
    expect(onBuild).toHaveBeenCalledTimes(1);
  });

  it("renders open uncertainty question and submits response", () => {
    const onSubmit = vi.fn();
    render(
      <ResearchSessionPanel
        statement="Research AI market"
        uncertainty={{
          id: "unc_depth_1",
          kind: "depth_preference",
          target: "depth",
          purpose_key: "depth_preference",
          question: "Would you prefer a deep technical breakdown?",
          reason: "Selects article detail level",
          expected_information_gain: 0.8,
          state: "open",
        }}
        onSubmitAnswer={onSubmit}
        onStartBuild={() => {}}
      />
    );

    expect(screen.getByText("Would you prefer a deep technical breakdown?")).toBeTruthy();
    const input = screen.getByPlaceholderText("Type your response...");
    fireEvent.change(input, { target: { value: "Yes deep dive" } });

    const submitBtn = screen.getByText("Submit Answer");
    fireEvent.click(submitBtn);

    expect(onSubmit).toHaveBeenCalledWith("Yes deep dive", "unc_depth_1");
  });

  it("renders resumable blocker and triggers resume handler", () => {
    const onResume = vi.fn();
    render(
      <ResearchSessionPanel
        statement="Research AI market"
        blocker="Refinement model is offline"
        onSubmitAnswer={() => {}}
        onStartBuild={() => {}}
        onClearBlocker={onResume}
      />
    );

    expect(screen.getByText("Resumable Blocker")).toBeTruthy();
    expect(screen.getByText("Refinement model is offline")).toBeTruthy();

    const resumeBtn = screen.getByText("Resume Session");
    fireEvent.click(resumeBtn);
    expect(onResume).toHaveBeenCalledTimes(1);
  });

  it("renders editable inferred assumptions and emits profile patches", () => {
    const onProfileChange = vi.fn();
    render(
      <ResearchSessionPanel
        statement="Research AI market"
        profile={{
          scope: "AI infrastructure vendors",
          depth: "practitioner",
          lookback_hours: 168,
          recency_weighting: "recent",
          keywords: ["agents", "evaluation"],
          must_have_terms: ["reliability"],
          exclusions: ["consumer chatbots"],
        }}
        onProfileChange={onProfileChange}
        onSubmitAnswer={() => {}}
        onStartBuild={() => {}}
      />,
    );

    expect(screen.getByRole("heading", { name: "What I understand" })).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Current interpretation"), {
      target: { value: "Production agent reliability" },
    });
    expect(onProfileChange).toHaveBeenCalledWith({ scope: "Production agent reliability" });

    const mustInclude = screen.getByLabelText("Must include");
    fireEvent.change(mustInclude, { target: { value: "evaluations, reliability" } });
    fireEvent.blur(mustInclude);
    expect(onProfileChange).toHaveBeenCalledWith({
      must_have_terms: ["evaluations", "reliability"],
    });

    fireEvent.click(screen.getByRole("button", { name: "30d" }));
    expect(onProfileChange).toHaveBeenCalledWith({
      lookback_hours: 720,
      recency_weighting: "recent",
    });
  });
});
