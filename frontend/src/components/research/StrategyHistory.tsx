import React from "react";

export type StrategyVersionItem = {
  version_id: string;
  version_number: number;
  created_at: string;
  is_active: boolean;
  profile_snapshot: Record<string, unknown>;
};

export function StrategyHistory({
  versions,
  onRollback,
}: {
  versions: StrategyVersionItem[];
  onRollback: (versionId: string) => void;
}) {
  return (
    <div className="space-y-3">
      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
        Strategy Versions
      </h4>
      <div className="space-y-2">
        {versions.map((v) => (
          <div
            key={v.version_id}
            className={`p-3 border rounded-lg flex items-center justify-between text-xs ${
              v.is_active
                ? "bg-indigo-950/40 border-indigo-500/50"
                : "bg-slate-900/40 border-slate-800"
            }`}
          >
            <div>
              <div className="flex items-center gap-2">
                <span className="font-semibold text-slate-200">
                  Version {v.version_number}
                </span>
                {v.is_active && (
                  <span className="px-1.5 py-0.5 text-[10px] rounded bg-indigo-500/20 text-indigo-300 font-medium">
                    Active
                  </span>
                )}
              </div>
              <p className="text-[10px] text-slate-400 mt-0.5 font-mono">
                {new Date(v.created_at).toLocaleString()}
              </p>
            </div>
            {!v.is_active && (
              <button
                onClick={() => onRollback(v.version_id)}
                className="px-2.5 py-1 text-[11px] font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 rounded transition-colors"
              >
                Rollback
              </button>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
