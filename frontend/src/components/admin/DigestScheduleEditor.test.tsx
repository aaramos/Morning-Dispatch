import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { DigestScheduleEditor } from "./DigestScheduleEditor";

describe("DigestScheduleEditor", () => {
  it("selects the research engine for future scheduled runs", () => {
    const onDraftChange = vi.fn();
    render(
      <DigestScheduleEditor
        draft={{
          topicId: "topic-1",
          preset: "daily",
          time: "08:00",
          scheduledResearchVersion: 1,
          emailEnabled: false,
          recipients: [],
          newRecipient: "",
        }}
        busy={false}
        onDraftChange={onDraftChange}
        onAddRecipient={vi.fn()}
        onRemoveRecipient={vi.fn()}
        onSave={vi.fn()}
        onCancel={vi.fn()}
      />,
    );

    fireEvent.change(
      screen.getByRole("combobox", { name: "Scheduled research engine" }),
      { target: { value: "2" } },
    );

    expect(onDraftChange).toHaveBeenCalledWith(
      expect.objectContaining({ scheduledResearchVersion: 2 }),
    );
  });
});
