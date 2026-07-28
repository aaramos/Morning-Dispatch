import React from "react";
import type { StrategyVersionRecord } from "../../lib/types";

export type StrategyVersionItem = StrategyVersionRecord;

export function StrategyHistory({
  versions,
  onRollback,
}: {
  versions: StrategyVersionItem[];
  onRollback: (versionId: string) => void;
}) {
  return (
    <section className="strategy-history" aria-labelledby="strategy-history-heading">
      <h4 id="strategy-history-heading">Strategy versions</h4>
      {versions.length === 0 ? (
        <p className="strategy-history-empty">No saved strategy versions yet.</p>
      ) : (
        <ol className="strategy-history-list">
        {versions.map((v) => (
          <li
            key={v.version_id}
            className={`strategy-history-item${v.is_active ? " active" : ""}`}
          >
            <div>
              <div className="strategy-history-title">
                <span>
                  Version {v.version_number}
                </span>
                {v.is_active && (
                  <span className="strategy-active-badge">
                    Active
                  </span>
                )}
              </div>
              <time dateTime={v.created_at}>{new Date(v.created_at).toLocaleString()}</time>
            </div>
            {!v.is_active && (
              <button
                type="button"
                onClick={() => onRollback(v.version_id)}
                aria-label={`Roll back to strategy version ${v.version_number}`}
              >
                Rollback
              </button>
            )}
          </li>
        ))}
        </ol>
      )}
    </section>
  );
}
