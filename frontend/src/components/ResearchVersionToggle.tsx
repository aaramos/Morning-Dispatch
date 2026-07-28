import { useId } from "react";

export type ResearchVersion = 1 | 2;

export function ResearchVersionToggle({
  value,
  disabled = false,
  onChange,
}: {
  value: ResearchVersion;
  disabled?: boolean;
  onChange: (version: ResearchVersion) => void;
}) {
  const descriptionId = useId();
  const description = disabled
    ? "Reset the current conversation before switching research engines."
    : "Choose the research engine for the next new conversation.";

  return (
    <fieldset
      className="research-version-control"
      disabled={disabled}
      aria-label="Research engine version"
      aria-describedby={descriptionId}
    >
      <legend className="research-version-label">Research engine</legend>
      <div className="research-version-toggle">
        <button
          type="button"
          className={value === 1 ? "active" : ""}
          aria-pressed={value === 1}
          disabled={disabled}
          onClick={() => {
            if (value !== 1) onChange(1);
          }}
        >
          V1 <small>Stable</small>
        </button>
        <button
          type="button"
          className={value === 2 ? "active preview" : ""}
          aria-pressed={value === 2}
          disabled={disabled}
          onClick={() => {
            if (value !== 2) onChange(2);
          }}
        >
          V2 <small>Preview</small>
        </button>
      </div>
      <span id={descriptionId} className="screen-reader-status">
        {description}
      </span>
    </fieldset>
  );
}
