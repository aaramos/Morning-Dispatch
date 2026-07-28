import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { ResearchVersionToggle } from "./ResearchVersionToggle";

describe("ResearchVersionToggle", () => {
  it("selects V2 for the next conversation", () => {
    const onChange = vi.fn();
    render(
      <ResearchVersionToggle
        value={1}
        onChange={onChange}
      />,
    );

    expect(screen.getByRole("button", { name: /V1 Stable/i }).getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByRole("group", { name: /Research engine/i })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /V2 Preview/i }));
    expect(onChange).toHaveBeenCalledWith(2);
  });

  it("does not emit a redundant change for the selected version", () => {
    const onChange = vi.fn();
    render(<ResearchVersionToggle value={2} onChange={onChange} />);

    fireEvent.click(screen.getByRole("button", { name: /V2 Preview/i }));

    expect(onChange).not.toHaveBeenCalled();
  });

  it("cannot switch an active session", () => {
    const onChange = vi.fn();
    render(
      <ResearchVersionToggle
        value={2}
        disabled
        onChange={onChange}
      />,
    );

    const stableButton = screen.getByRole("button", { name: /V1 Stable/i });
    expect(stableButton.hasAttribute("disabled")).toBe(true);
    expect(
      screen.getByText(/Reset the current conversation before switching/i),
    ).toBeTruthy();
    fireEvent.click(stableButton);
    expect(onChange).not.toHaveBeenCalled();
  });
});
