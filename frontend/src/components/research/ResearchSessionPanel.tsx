import React, { useState } from "react";
import { ResearchUncertainty } from "../../lib/types";

export function ResearchSessionPanel({
  statement,
  uncertainty,
  blocker,
  onSubmitAnswer,
  onStartBuild,
  onClearBlocker,
  blockerActionLabel = "Resume Session",
}: {
  statement: string;
  uncertainty?: ResearchUncertainty | null;
  blocker?: string | null;
  onSubmitAnswer: (answer: string, uncertaintyId?: string) => void;
  onStartBuild: () => void;
  onClearBlocker?: () => void;
  blockerActionLabel?: string;
}) {
  const [answerInput, setAnswerInput] = useState("");

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!answerInput.trim()) return;
    onSubmitAnswer(answerInput.trim(), uncertainty?.id);
    setAnswerInput("");
  };

  return (
    <div className="p-6 bg-slate-900 border border-slate-800 rounded-xl space-y-6">
      <div className="space-y-1">
        <h3 className="text-base font-semibold text-slate-100">
          Agentic Research Session
        </h3>
        <p className="text-xs text-slate-400 font-mono">{statement}</p>
      </div>

      {blocker && (
        <div className="p-4 bg-amber-950/50 border border-amber-500/50 rounded-lg space-y-2">
          <div className="flex items-center gap-2 text-amber-400 font-medium text-xs">
            <span>Resumable Blocker</span>
          </div>
          <p className="text-xs text-amber-200">{blocker}</p>
          {onClearBlocker && (
            <button
              onClick={onClearBlocker}
              className="px-3 py-1.5 text-xs bg-amber-800 hover:bg-amber-700 text-amber-100 font-medium rounded transition-colors"
            >
              {blockerActionLabel}
            </button>
          )}
        </div>
      )}

      {uncertainty && uncertainty.state === "open" && (
        <form onSubmit={handleSubmit} className="space-y-3 p-4 bg-slate-800/40 border border-slate-700/60 rounded-lg">
          <div className="space-y-1">
            <span className="text-[10px] font-mono uppercase tracking-wider text-indigo-400">
              {uncertainty.kind}
            </span>
            <p className="text-sm text-slate-100 font-medium">{uncertainty.question}</p>
            <p className="text-xs text-slate-400">{uncertainty.reason}</p>
          </div>
          <input
            type="text"
            value={answerInput}
            onChange={(e) => setAnswerInput(e.target.value)}
            placeholder="Type your response..."
            className="w-full px-3 py-2 text-xs bg-slate-950 border border-slate-800 rounded-md text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-500"
          />
          <button
            type="submit"
            className="px-4 py-1.5 text-xs font-medium bg-indigo-600 hover:bg-indigo-500 text-white rounded-md transition-colors"
          >
            Submit Answer
          </button>
        </form>
      )}

      {!blocker && (
        <div className="flex items-center justify-end">
          <button
            onClick={onStartBuild}
            className="px-5 py-2.5 text-xs font-semibold bg-emerald-600 hover:bg-emerald-500 text-white rounded-lg transition-colors shadow-sm"
          >
            Proceed & Build Brief
          </button>
        </div>
      )}
    </div>
  );
}
