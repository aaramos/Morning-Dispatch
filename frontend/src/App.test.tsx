import { render, screen } from "@testing-library/react";
import { describe, it, expect, vi } from "vitest";
import React from "react";
import App from "./App";

describe("App Root Integration", () => {
  it("renders main dashboard header and exploration form", () => {
    render(<App />);
    expect(screen.getByText("Personal Intelligence")).toBeTruthy();
    expect(screen.getByPlaceholderText(/Enter a topic or research statement/i)).toBeTruthy();
  });
});
