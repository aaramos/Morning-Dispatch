import React from "react";
import type { AgentActivityRecord } from "../../lib/types";

export type ActivityItem = AgentActivityRecord;

export function AgentActivity({ items }: { items: ActivityItem[] }) {
  if (items.length === 0) {
    return (
      <section className="agent-activity agent-activity-empty" aria-labelledby="agent-activity-heading">
        <h4 id="agent-activity-heading">Agent Action History</h4>
        No agent activity recorded yet.
      </section>
    );
  }

  return (
    <section className="agent-activity" aria-labelledby="agent-activity-heading">
      <h4 id="agent-activity-heading">Agent Action History</h4>
      <ol className="agent-activity-list" aria-live="polite">
        {items.map((item) => (
          <li key={item.id} className="agent-activity-item">
            <div className="agent-activity-copy">
              <span className="agent-activity-kind">
                {item.action_kind}
              </span>
              <p>{item.summary}</p>
            </div>
            <time dateTime={item.timestamp}>
              {new Date(item.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
            </time>
          </li>
        ))}
      </ol>
    </section>
  );
}
