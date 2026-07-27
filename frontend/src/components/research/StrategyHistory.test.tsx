import { render, screen, fireEvent } from "@testing-library/react";
import { describe, it, expect, vi } from "vitest";
import React from "react";
import { StrategyHistory } from "./StrategyHistory";

describe("StrategyHistory", () => {
  it("renders strategy versions and handles rollback", () => {
    const onRollback = vi.fn();
    const versions = [
      {
        version_id: "top_v2",
        version_number: 2,
        created_at: "2026-07-27T12:10:00Z",
        is_active: true,
        profile_snapshot: {},
      },
      {
        version_id: "top_v1",
        version_number: 1,
        created_at: "2026-07-27T12:00:00Z",
        is_active: false,
        profile_snapshot: {},
      },
    ];

    render(<StrategyHistory versions={versions} onRollback={onRollback} />);

    expect(screen.getByText("Version 2")).toBeTruthy();
    expect(screen.getByText("Active")).toBeTruthy();
    expect(screen.getByText("Version 1")).toBeTruthy();

    const rollbackBtn = screen.getByText("Rollback");
    fireEvent.click(rollbackBtn);

    expect(onRollback).toHaveBeenCalledWith("top_v1");
  });
});
