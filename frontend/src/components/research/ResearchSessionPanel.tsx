import React, { useEffect, useState } from "react";
import type { ResearchUncertainty, TopicProfile } from "../../lib/types";
import { RecencyControl } from "../RecencyControl";

type InterpretationPatch = Partial<Pick<
  TopicProfile,
  "scope" | "depth" | "lookback_hours" | "recency_weighting" | "keywords" | "exclusions" | "must_have_terms"
>>;

function cleanList(value: string): string[] {
  return [...new Set(value.split(/[,;\n]/).map((item) => item.trim()).filter(Boolean))];
}

export function ResearchSessionPanel({
  statement,
  uncertainty,
  blocker,
  profile,
  onProfileChange,
  onSubmitAnswer,
  onStartBuild,
  onClearBlocker,
  blockerActionLabel = "Resume Session",
}: {
  statement: string;
  uncertainty?: ResearchUncertainty | null;
  blocker?: string | null;
  profile?: Partial<TopicProfile> | null;
  onProfileChange?: (patch: InterpretationPatch) => void;
  onSubmitAnswer: (answer: string, uncertaintyId?: string) => void;
  onStartBuild: () => void;
  onClearBlocker?: () => void;
  blockerActionLabel?: string;
}) {
  const [answerInput, setAnswerInput] = useState("");
  const keywordValue = (profile?.keywords ?? []).join(", ");
  const mustHaveValue = (profile?.must_have_terms ?? []).join(", ");
  const exclusionValue = (profile?.exclusions ?? []).join(", ");
  const [keywordInput, setKeywordInput] = useState(keywordValue);
  const [mustHaveInput, setMustHaveInput] = useState(mustHaveValue);
  const [exclusionInput, setExclusionInput] = useState(exclusionValue);

  useEffect(() => setKeywordInput(keywordValue), [keywordValue]);
  useEffect(() => setMustHaveInput(mustHaveValue), [mustHaveValue]);
  useEffect(() => setExclusionInput(exclusionValue), [exclusionValue]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!answerInput.trim()) return;
    onSubmitAnswer(answerInput.trim(), uncertainty?.id);
    setAnswerInput("");
  };

  return (
    <section className="research-session-panel" aria-labelledby="research-session-heading">
      <div className="research-session-heading">
        <h3 id="research-session-heading">Agentic Research Session</h3>
        <p>{statement}</p>
      </div>

      {profile && (
        <section className="research-interpretation" aria-labelledby="research-interpretation-heading">
          <div className="research-interpretation-heading">
            <div>
              <h4 id="research-interpretation-heading">What I understand</h4>
              <p>These are working assumptions, not fixed instructions. Edit anything before building.</p>
            </div>
            <span>Editable</span>
          </div>
          <label>
            Current interpretation
            <textarea
              value={String(profile.scope ?? statement)}
              onChange={(event) => onProfileChange?.({ scope: event.target.value })}
              disabled={!onProfileChange}
              rows={3}
            />
          </label>
          <div className="research-assumption-grid">
            <label>
              Reading level
              <select
                value={profile.depth === "practitioner" ? "practitioner" : "informed-generalist"}
                onChange={(event) => onProfileChange?.({ depth: event.target.value })}
                disabled={!onProfileChange}
              >
                <option value="informed-generalist">Informed overview</option>
                <option value="practitioner">Practitioner depth</option>
              </select>
            </label>
            <RecencyControl
              label="Source window"
              value={profile.lookback_hours === undefined ? 168 : profile.lookback_hours}
              onChange={(lookbackHours) => onProfileChange?.({
                lookback_hours: lookbackHours,
                recency_weighting: lookbackHours === null
                  ? "all_available"
                  : lookbackHours <= 48 ? "breaking" : lookbackHours >= 8760 ? "last_year" : "recent",
              })}
              compact
            />
          </div>
          <label>
            Search angles
            <input
              type="text"
              value={keywordInput}
              onChange={(event) => setKeywordInput(event.target.value)}
              onBlur={() => onProfileChange?.({ keywords: cleanList(keywordInput) })}
              disabled={!onProfileChange}
              placeholder="Themes, entities, and angles"
            />
          </label>
          <div className="research-assumption-grid">
            <label>
              Must include
              <input
                type="text"
                value={mustHaveInput}
                onChange={(event) => setMustHaveInput(event.target.value)}
                onBlur={() => onProfileChange?.({ must_have_terms: cleanList(mustHaveInput) })}
                disabled={!onProfileChange}
                placeholder="Required terms"
              />
            </label>
            <label>
              Exclude
              <input
                type="text"
                value={exclusionInput}
                onChange={(event) => setExclusionInput(event.target.value)}
                onBlur={() => onProfileChange?.({ exclusions: cleanList(exclusionInput) })}
                disabled={!onProfileChange}
                placeholder="Noise to leave out"
              />
            </label>
          </div>
        </section>
      )}

      {blocker && (
        <div className="research-session-blocker" role="alert">
          <strong>Resumable Blocker</strong>
          <p>{blocker}</p>
          {onClearBlocker && (
            <button
              type="button"
              onClick={onClearBlocker}
            >
              {blockerActionLabel}
            </button>
          )}
        </div>
      )}

      {uncertainty && uncertainty.state === "open" && (
        <form onSubmit={handleSubmit} className="research-question">
          <div>
            <span className="research-question-kind">
              {uncertainty.kind}
            </span>
            <label htmlFor={`research-answer-${uncertainty.id}`}>{uncertainty.question}</label>
            <p>{uncertainty.reason}</p>
          </div>
          <input
            id={`research-answer-${uncertainty.id}`}
            type="text"
            value={answerInput}
            onChange={(e) => setAnswerInput(e.target.value)}
            placeholder="Type your response..."
          />
          <button type="submit">
            Submit Answer
          </button>
        </form>
      )}

      {!blocker && (
        <div className="research-session-actions">
          <button type="button" onClick={onStartBuild}>
            Proceed & Build Brief
          </button>
        </div>
      )}
    </section>
  );
}
