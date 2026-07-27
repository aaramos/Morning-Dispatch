import React from "react";

export type ActivityItem = {
  id: string;
  timestamp: string;
  summary: string;
  action_kind: string;
  uncertainty_id?: string;
};

export function AgentActivity({ items }: { items: ActivityItem[] }) {
  if (items.length === 0) {
    return (
      <div className="p-4 text-sm text-slate-400 italic">
        No agent activity recorded yet.
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
        Agent Action History
      </h4>
      <div className="space-y-2 max-h-60 overflow-y-auto">
        {items.map((item) => (
          <div
            key={item.id}
            className="p-3 bg-slate-800/60 border border-slate-700/50 rounded-lg text-xs flex items-start justify-between gap-3"
          >
            <div className="space-y-1">
              <span className="inline-block px-2 py-0.5 text-[10px] font-mono rounded bg-slate-700 text-slate-300">
                {item.action_kind}
              </span>
              <p className="text-slate-200">{item.summary}</p>
            </div>
            <span className="text-[10px] text-slate-500 font-mono whitespace-nowrap">
              {new Date(item.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
