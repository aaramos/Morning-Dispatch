import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import React from "react";
import { ResearchSessionPanel } from "./ResearchSessionPanel";

const messages = [
  { id: "user-1", role: "user" as const, content: "Research reliable AI agents" },
  {
    id: "assistant-1",
    role: "assistant" as const,
    content: "I’ll focus on evidence from production systems and recent evaluations.",
  },
];

describe("ResearchSessionPanel", () => {
  it("renders the user and Dispatch as a conversation without a manual build bypass", () => {
    render(
      <ResearchSessionPanel
        statement="Research reliable AI agents"
        messages={messages}
        onSubmitAnswer={() => {}}
      />,
    );

    expect(screen.getByText("Conversation with Dispatch")).toBeTruthy();
    expect(screen.getByText("Research reliable AI agents")).toBeTruthy();
    expect(screen.getByText(/focus on evidence from production systems/)).toBeTruthy();
    expect(screen.queryByText("Proceed & Build Brief")).toBeNull();
    expect(screen.queryByText("Current interpretation")).toBeNull();
  });

  it("accepts one natural reply when Dispatch has an open uncertainty", () => {
    const onSubmit = vi.fn();
    render(
      <ResearchSessionPanel
        statement="Research AI market"
        messages={[
          { id: "user-1", role: "user", content: "Research AI market" },
          {
            id: "assistant-1",
            role: "assistant",
            content: "I can make this useful for either builders or investors. Which audience matters most?",
          },
        ]}
        uncertainty={{
          id: "unc_depth_1",
          kind: "depth_preference",
          target: "research_depth",
          purpose_key: "depth_preference",
          question: "Which audience matters most?",
          reason: "Changes source selection and depth",
          expected_information_gain: 0.8,
          state: "open",
        }}
        onSubmitAnswer={onSubmit}
      />,
    );

    expect(screen.getByText(/Which audience matters most/)).toBeTruthy();
    const input = screen.getByPlaceholderText("Reply naturally…");
    fireEvent.change(input, { target: { value: "Engineering leaders" } });
    fireEvent.click(screen.getByText("Send"));

    expect(onSubmit).toHaveBeenCalledWith("Engineering leaders", "unc_depth_1");
    expect(screen.queryByText("Selects article detail level")).toBeNull();
  });

  it("keeps failures conversational and allows an explicit retry", () => {
    const onRetry = vi.fn();
    render(
      <ResearchSessionPanel
        statement="Research AI market"
        messages={[
          { id: "user-1", role: "user", content: "Research AI market" },
          {
            id: "assistant-1",
            role: "assistant",
            content: "The planner returned an invalid action payload twice.",
          },
        ]}
        blocker="The planner returned an invalid action payload twice."
        profile={{ scope: "AI infrastructure vendors" }}
        onSubmitAnswer={() => {}}
        onClearBlocker={onRetry}
        blockerActionLabel="Retry planner"
      />,
    );

    expect(screen.getByText("The planner returned an invalid action payload twice.")).toBeTruthy();
    expect(screen.getByText("Dispatch paused")).toBeTruthy();
    expect(screen.getByText(/Retry this planning step/)).toBeTruthy();
    expect(screen.queryByText(/fallback/i)).toBeNull();
    expect(screen.queryByText("Review or adjust what Dispatch inferred")).toBeNull();
    fireEvent.click(screen.getByText("Retry planner"));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it("keeps inferred assumptions collapsed and optional", () => {
    const onProfileChange = vi.fn();
    render(
      <ResearchSessionPanel
        statement="Research AI market"
        messages={messages}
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
      />,
    );

    const details = screen.getByText("Review or adjust what Dispatch inferred");
    expect(details.closest("details")?.open).toBe(false);
    fireEvent.click(details);
    expect(details.closest("details")?.open).toBe(true);

    fireEvent.change(screen.getByLabelText("Current interpretation"), {
      target: { value: "Production agent reliability" },
    });
    expect(onProfileChange).toHaveBeenCalledWith({ scope: "Production agent reliability" });
  });
});
