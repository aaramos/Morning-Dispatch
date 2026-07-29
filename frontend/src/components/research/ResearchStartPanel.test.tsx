import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import React from "react";
import { ResearchStartPanel } from "./ResearchStartPanel";

describe("ResearchStartPanel", () => {
  it("starts V2 as a conversation instead of presenting a requirements form", () => {
    const onChange = vi.fn();
    const onSubmit = vi.fn((event: React.FormEvent<HTMLFormElement>) => event.preventDefault());
    render(
      <ResearchStartPanel
        statement="Track important AI releases"
        busy={false}
        onStatementChange={onChange}
        onSubmit={onSubmit}
      />,
    );

    expect(screen.getByRole("heading", { name: "What should Dispatch research?" })).toBeTruthy();
    const request = screen.getByLabelText("Research request");
    expect(screen.getByDisplayValue("Track important AI releases")).toBeTruthy();
    expect(request.getAttribute("rows")).toBe("9");
    expect(screen.queryByText("Current interpretation")).toBeNull();
    expect(screen.queryByText("Reading level")).toBeNull();
    expect(screen.queryByText("Source window")).toBeNull();

    fireEvent.change(request, {
      target: { value: "Track reliable agent systems" },
    });
    expect(onChange).toHaveBeenCalledWith("Track reliable agent systems");

    fireEvent.click(screen.getByRole("button", { name: "Start conversation" }));
    expect(onSubmit).toHaveBeenCalledTimes(1);
  });
});
