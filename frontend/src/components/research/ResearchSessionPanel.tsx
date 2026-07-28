import React, { useEffect, useState } from "react";
import type {
  AgenticConversationMessage,
  ResearchUncertainty,
  TopicProfile,
} from "../../lib/types";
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
  messages,
  uncertainty,
  blocker,
  profile,
  working = false,
  onProfileChange,
  onSubmitAnswer,
  onClearBlocker,
  blockerActionLabel = "Try again",
}: {
  statement: string;
  messages: AgenticConversationMessage[];
  uncertainty?: ResearchUncertainty | null;
  blocker?: string | null;
  profile?: Partial<TopicProfile> | null;
  working?: boolean;
  onProfileChange?: (patch: InterpretationPatch) => void;
  onSubmitAnswer: (answer: string, uncertaintyId?: string) => void;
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

  const visibleMessages = messages.length
    ? messages
    : [{ id: "initial-request", role: "user" as const, content: statement }];
  const modelUnavailable = Boolean(
    blocker && /(?:refinement|local|configured) model|model (?:request|health|route)/i.test(blocker),
  );

  const handleSubmit = (event: React.FormEvent) => {
    event.preventDefault();
    if (!answerInput.trim() || working) return;
    onSubmitAnswer(answerInput.trim(), uncertainty?.id);
    setAnswerInput("");
  };

  return (
    <section className="research-session-panel" aria-labelledby="research-session-heading">
      <div className="research-conversation-heading">
        <div>
          <p>V2 Preview</p>
          <h2 id="research-session-heading">Conversation with Dispatch</h2>
        </div>
        <span className={working ? "status-pill working" : "status-pill"}>
          {working ? "Thinking" : blocker ? "Paused" : uncertainty ? "Your turn" : "Ready"}
        </span>
      </div>

      <div className="research-conversation" aria-live="polite">
        {visibleMessages.map((message) => (
          <div
            className={`chat-turn ${message.role}`}
            data-message-id={message.id}
            key={message.id}
          >
            <div className={`chat-avatar ${message.role === "assistant" ? "ai" : "me"}`}>
              {message.role === "assistant" ? "D" : "You"}
            </div>
            <div className="chat-bubble2">
              <p>{message.content}</p>
            </div>
          </div>
        ))}
        {working ? (
          <div className="chat-turn status-turn" aria-label="Dispatch is thinking">
            <div className="chat-avatar ai">D</div>
            <div className="chat-model-waiting">
              <span className="typing-dots small" aria-hidden="true">
                <span />
                <span />
                <span />
              </span>
              Dispatch is thinking…
            </div>
          </div>
        ) : null}
      </div>

      {blocker ? (
        <div className="research-session-blocker" role="alert">
          <strong>{modelUnavailable ? "AI model unavailable" : "Dispatch paused"}</strong>
          <span>{blocker}</span>
          {onClearBlocker ? (
            <button type="button" onClick={onClearBlocker}>
              {blockerActionLabel}
            </button>
          ) : null}
        </div>
      ) : null}

      {uncertainty && uncertainty.state === "open" && !blocker ? (
        <form onSubmit={handleSubmit} className="research-reply-composer">
          <label className="visually-hidden" htmlFor={`research-answer-${uncertainty.id}`}>
            Reply to Dispatch
          </label>
          <input
            id={`research-answer-${uncertainty.id}`}
            type="text"
            value={answerInput}
            onChange={(event) => setAnswerInput(event.target.value)}
            placeholder="Reply naturally…"
            autoFocus
          />
          <button type="submit" disabled={working || !answerInput.trim()}>
            Send
          </button>
        </form>
      ) : null}

      {profile && !blocker && !working ? (
        <details className="research-assumptions">
          <summary>Review or adjust what Dispatch inferred</summary>
          <section className="research-interpretation" aria-labelledby="research-interpretation-heading">
            <div className="research-interpretation-heading">
              <div>
                <h4 id="research-interpretation-heading">Working assumptions</h4>
                <p>Optional controls. The conversation remains the primary interface.</p>
              </div>
              <span>Optional</span>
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
                  onChange={(event) => onProfileChange?.({
                    depth: event.target.value as TopicProfile["depth"],
                  })}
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
        </details>
      ) : null}
    </section>
  );
}
