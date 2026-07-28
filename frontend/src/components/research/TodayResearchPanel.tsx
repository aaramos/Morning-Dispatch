import type { Exploration, SourceKey, SourceStatusResponse } from "../../lib/types";

function happenedToday(timestamp: string | null | undefined, now: Date): boolean {
  if (!timestamp) return false;
  const value = new Date(timestamp);
  return (
    value.getFullYear() === now.getFullYear()
    && value.getMonth() === now.getMonth()
    && value.getDate() === now.getDate()
  );
}

function readableStage(stage: string): string {
  return stage.replaceAll("_", " ");
}

export function TodayResearchPanel({
  explorations,
  activeExploration,
  sourceStatus,
  sourceSelection,
  now = new Date(),
}: {
  explorations: Exploration[];
  activeExploration?: Exploration | null;
  sourceStatus: SourceStatusResponse | null;
  sourceSelection: Record<SourceKey, boolean>;
  now?: Date;
}) {
  const todaysExplorations = explorations.filter((item) => happenedToday(item.started_at, now));
  const completed = todaysExplorations.filter((item) => item.status === "complete").length;
  const failed = todaysExplorations.filter((item) => item.status === "failed").length;
  const active = activeExploration
    ?? todaysExplorations.find((item) => item.status === "queued" || item.status === "running")
    ?? null;
  const pipeline = Object.entries(active?.progress.pipeline ?? {});
  const currentStage = [...pipeline].reverse().find(([, status]) => status !== "done");
  const selectedSourceHealth = Object.entries(sourceSelection)
    .filter(([, selected]) => selected)
    .map(([key]) => {
      const sourceKey = key as SourceKey;
      return { key: sourceKey, status: sourceStatus?.sources[sourceKey] };
    });

  return (
    <section className="today-research" aria-labelledby="today-research-heading">
      <div className="today-research-heading">
        <div>
          <span>Today</span>
          <h2 id="today-research-heading">Research pulse</h2>
        </div>
        {active ? <span className="today-active-badge">{active.status}</span> : null}
      </div>
      <div className="today-research-metrics" aria-label="Today's research totals">
        <div><strong>{completed}</strong><span>completed</span></div>
        <div><strong>{failed}</strong><span>needs attention</span></div>
        <div><strong>{active ? 1 : 0}</strong><span>active now</span></div>
      </div>

      {active ? (
        <div className="active-research" aria-live="polite">
          <div>
            <strong>Active build</strong>
            <span>
              {currentStage
                ? `${readableStage(currentStage[0])}: ${readableStage(currentStage[1])}`
                : active.status === "queued" ? "Waiting to start" : "Finalizing"}
            </span>
          </div>
          {pipeline.length ? (
            <ol aria-label="Build stages">
              {pipeline.map(([stage, status]) => (
                <li key={stage} data-status={status}>
                  <span aria-hidden="true" />
                  {readableStage(stage)}
                  <small>{readableStage(status)}</small>
                </li>
              ))}
            </ol>
          ) : null}
          {Object.keys(active.progress.sources ?? {}).length ? (
            <ul className="active-source-results" aria-label="Active source results">
              {Object.entries(active.progress.sources ?? {}).map(([source, result]) => (
                <li key={source}>
                  <span>{readableStage(source)}</span>
                  <small>{readableStage(result.status)} · {result.candidate_count} candidates</small>
                </li>
              ))}
            </ul>
          ) : null}
        </div>
      ) : (
        <p className="today-research-idle">No build is running. Start a research request when you are ready.</p>
      )}

      <div className="source-health">
        <h3>Selected source health</h3>
        {selectedSourceHealth.length ? (
          <ul>
            {selectedSourceHealth.map(({ key, status }) => (
              <li key={key}>
                <span className={`source-health-dot ${status?.enabled ? "available" : "unavailable"}`} aria-hidden="true" />
                <span>{status?.label ?? readableStage(key)}</span>
                <small>
                  {!status
                    ? "Checking"
                    : status.enabled ? "Ready" : status.setup_required ? "Setup required" : status.reason ?? "Unavailable"}
                </small>
              </li>
            ))}
          </ul>
        ) : (
          <p>No sources selected.</p>
        )}
      </div>
    </section>
  );
}
