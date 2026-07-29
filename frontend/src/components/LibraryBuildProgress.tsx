import { formatSourceLabel, formatStage, isModelDegraded, modelDegradedMessage, progressDetail, progressHeadline } from "../lib/display";
import type { Exploration } from "../lib/types";

const PIPELINE_STAGES = ["discovery", "fetch", "summarize", "audit", "rank", "review", "done"];
const PROBLEM_SOURCE_STATES = new Set(["failed", "timed_out", "partial"]);

function pipelineState(exploration: Exploration, stage: string): string {
  const state = exploration.progress.pipeline?.[stage] ?? "pending";
  if (exploration.status === "failed" && state === "running") return "failed";
  return state;
}

function sourceDetail(data: NonNullable<Exploration["progress"]["sources"]>[string]): string {
  const details: string[] = [formatStage(data.status)];
  if (data.candidate_count > 0) details.push(`${data.candidate_count} candidates`);
  if ((data.elapsed_ms ?? 0) > 0) {
    const seconds = Math.max(1, Math.round(Number(data.elapsed_ms) / 1000));
    details.push(seconds >= 60 ? `${Math.floor(seconds / 60)}m ${seconds % 60}s` : `${seconds}s`);
  }
  return details.join(" · ");
}

export function LibraryBuildProgress(props: { exploration: Exploration }) {
  const sources = Object.entries(props.exploration.progress.sources ?? {})
    .filter(([, data]) => !["disabled", "skipped"].includes(data.status))
    .sort(([, left], [, right]) => {
      const leftRank = PROBLEM_SOURCE_STATES.has(left.status) ? 0 : left.status === "running" ? 1 : 2;
      const rightRank = PROBLEM_SOURCE_STATES.has(right.status) ? 0 : right.status === "running" ? 1 : 2;
      return leftRank - rightRank;
    })
    .slice(0, 12);
  const failed = props.exploration.status === "failed";
  return (
    <div className={`library-progress ${failed ? "failed" : ""}`} role={failed ? "alert" : "status"}>
      <div className="library-progress-top">
        <strong>{progressHeadline(props.exploration)}</strong>
        <span>{isModelDegraded(props.exploration) ? "Needs attention" : formatStage(props.exploration.status)}</span>
      </div>
      <p>{progressDetail(props.exploration)}</p>
      <div className="pipeline-row compact">
        {PIPELINE_STAGES.map((stage) => (
          <span className={`pipeline-pill ${pipelineState(props.exploration, stage)}`} key={stage}>
            {formatStage(stage)}
          </span>
        ))}
      </div>
      {sources.length ? (
        <div className="library-source-row">
          {sources.map(([source, data]) => (
            <span className={PROBLEM_SOURCE_STATES.has(data.status) ? "problem" : ""} key={source}>
              <strong>{formatSourceLabel(source)}</strong>
              {sourceDetail(data)}
              {data.message ? <small>{data.message}</small> : null}
            </span>
          ))}
        </div>
      ) : null}
      {failed && props.exploration.progress.agentic_blocker ? (
        <p className="warning-text">
          {formatStage(props.exploration.progress.agentic_blocker.stage)} stopped after{" "}
          {props.exploration.progress.agentic_blocker.attempts} attempt
          {props.exploration.progress.agentic_blocker.attempts === 1 ? "" : "s"}.
          {props.exploration.progress.agentic_blocker.safe_to_retry ? " This build can be retried." : ""}
        </p>
      ) : null}
      {isModelDegraded(props.exploration) ? (
        <p className="warning-text">{modelDegradedMessage(props.exploration)}</p>
      ) : null}
    </div>
  );
}
