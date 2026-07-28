import type { FormEvent } from "react";

export function ResearchStartPanel({
  statement,
  busy,
  onStatementChange,
  onSubmit,
}: {
  statement: string;
  busy: boolean;
  onStatementChange: (value: string) => void;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
}) {
  return (
    <section className="agentic-start-panel" aria-labelledby="agentic-start-heading">
      <div className="agentic-start-copy">
        <p className="agentic-start-eyebrow">V2 Preview</p>
        <h1 id="agentic-start-heading">What should Dispatch research?</h1>
        <p>
          Describe the outcome you want. Dispatch will infer sensible defaults,
          respond in conversation, and ask only when an answer would materially
          change the research.
        </p>
      </div>
      <form className="agentic-start-composer" onSubmit={onSubmit}>
        <label className="visually-hidden" htmlFor="agentic-research-request">
          Research request
        </label>
        <textarea
          id="agentic-research-request"
          value={statement}
          onChange={(event) => onStatementChange(event.target.value)}
          placeholder="For example: Track meaningful releases in open-weight AI models and explain what practitioners think actually matters."
          rows={5}
          autoFocus
        />
        <div className="agentic-start-submit">
          <span>No questionnaire. Dispatch will respond first.</span>
          <button type="submit" disabled={busy || !statement.trim()}>
            {busy ? "Thinking…" : "Start conversation"}
          </button>
        </div>
      </form>
    </section>
  );
}
