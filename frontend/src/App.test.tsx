import { render, screen } from "@testing-library/react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import React from "react";
import App from "./App";

describe("App Root Integration", () => {
  beforeEach(() => {
    vi.stubGlobal("fetch", vi.fn().mockImplementation((url: string) => {
      if (url.includes("/explorations")) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve([]),
        });
      }
      if (url.includes("/sources/status")) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ sources: {} }),
        });
      }
      if (url.includes("/digest-profiles")) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve([]),
        });
      }
      return Promise.resolve({
        ok: true,
        json: () => Promise.resolve([]),
      });
    }));
  });

  it("renders main dashboard header and exploration form", () => {
    render(<App />);
    expect(screen.getByText("Dispatch")).toBeTruthy();
    expect(screen.getByRole("group", { name: "Research engine version" })).toBeTruthy();
    expect(screen.getByRole("button", { name: /V1 Stable/i }).getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByPlaceholderText(/Describe what you're interested in/i)).toBeTruthy();
  });
});
