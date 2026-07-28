import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { RecencyControl } from "./RecencyControl";

describe("RecencyControl", () => {
  it("uses a compact numeric input instead of hundreds of options", () => {
    const onChange = vi.fn();
    render(<RecencyControl value={168} onChange={onChange} />);

    const amount = screen.getByLabelText("Recency amount");
    expect(amount.getAttribute("type")).toBe("number");
    expect(screen.getAllByRole("option")).toHaveLength(2);

    fireEvent.change(amount, { target: { value: "14" } });
    expect(onChange).toHaveBeenCalledWith(336);
  });

  it("provides accessible presets and an unlimited state", () => {
    const onChange = vi.fn();
    render(<RecencyControl label="Source window" value={720} onChange={onChange} />);

    expect(screen.getByRole("group", { name: "Source window" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "30d" }).getAttribute("aria-pressed")).toBe("true");
    fireEvent.click(screen.getByLabelText("Unlimited"));
    expect(onChange).toHaveBeenCalledWith(null);
  });
});
