import { briefPath, formatElapsed, openPath } from "../../lib/appHelpers";
import { formatStage } from "../../lib/display";
import { LibraryBuildProgress } from "../LibraryBuildProgress";
import type { AdminLibraryActivityItem } from "./adminLibrary";

export function ActiveExplorationsPanel(props: {
  items: AdminLibraryActivityItem[];
  recentItems: AdminLibraryActivityItem[];
  lastUpdatedAt: number | null;
  connectionError: string | null;
  busy: boolean;
  onCancel: (explorationId: string) => void;
}) {
  const runningCount = props.items.filter((item) => item.status === "running").length;
  const queuedCount = props.items.filter((item) => item.status === "queued").length;
  const updateLabel = props.lastUpdatedAt
    ? `Updated ${new Date(props.lastUpdatedAt).toLocaleTimeString([], { hour: "numeric", minute: "2-digit", second: "2-digit" })}`
    : "Connecting to build activity…";

  return (
    <section className="active-explorations-panel" aria-labelledby="active-explorations-title">
      <div className="active-explorations-heading">
        <div>
          <p className="section-kicker">Build activity</p>
          <h2 id="active-explorations-title">Active explorations</h2>
        </div>
        <div className="active-explorations-summary" aria-live="polite">
          <strong>{runningCount} running · {queuedCount} queued</strong>
          <small>{updateLabel}</small>
        </div>
      </div>

      {props.connectionError ? (
        <div className="activity-connection-warning" role="alert">
          <strong>Progress updates interrupted</strong>
          <span>The last known state remains below. Dispatch is retrying the connection automatically.</span>
        </div>
      ) : null}

      {props.items.length ? (
        <div className="active-exploration-list">
          {props.items.map((item) => (
            <article className="active-exploration-card" key={item.exploration_id}>
              <div className="active-exploration-card-heading">
                <div>
                  <strong>{item.display_name}</strong>
                  <small>
                    V{item.research_version}
                    {" · "}
                    {item.status === "queued" && item.queue_position
                      ? `Queue position ${item.queue_position}`
                      : `${formatElapsed(item.elapsed_seconds * 1000)} elapsed`}
                  </small>
                </div>
                <span className={`status-pill ${item.status}`}>
                  {formatStage(item.status)}
                </span>
              </div>
              {item.latest_event?.summary ? (
                <p className="active-exploration-event">
                  <strong>Latest:</strong> {item.latest_event.summary}
                </p>
              ) : null}
              <LibraryBuildProgress exploration={item} />
              <div className="button-row">
                <button
                  type="button"
                  className="secondary-action destructive"
                  disabled={props.busy}
                  onClick={() => props.onCancel(item.exploration_id)}
                >
                  Stop build
                </button>
              </div>
            </article>
          ))}
        </div>
      ) : (
        <p className="active-explorations-empty">No explorations are currently building or waiting in the queue.</p>
      )}
      {props.recentItems.length ? (
        <div className="recent-explorations">
          <h3>Recently finished</h3>
          <div className="active-exploration-list">
            {props.recentItems.map((item) => (
              <article className="active-exploration-card" key={`recent-${item.exploration_id}`}>
                <div className="active-exploration-card-heading">
                  <div>
                    <strong>{item.display_name}</strong>
                    <small>
                      V{item.research_version}
                      {" · "}
                      {item.finished_at
                        ? new Date(item.finished_at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })
                        : "Finished"}
                    </small>
                  </div>
                  <span className={`status-pill ${item.status}`}>
                    {formatStage(item.status)}
                  </span>
                </div>
                <LibraryBuildProgress exploration={item} />
                <div className="button-row">
                  {briefPath(item) ? (
                    <button
                      type="button"
                      onClick={() => openPath(briefPath(item))}
                    >
                      Open brief
                    </button>
                  ) : (
                    <span className="no-brief-label">No brief generated</span>
                  )}
                </div>
              </article>
            ))}
          </div>
        </div>
      ) : null}
    </section>
  );
}
