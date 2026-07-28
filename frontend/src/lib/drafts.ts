import type {
  ConfirmationDraft,
  AgenticConversationMessage,
  FlowState,
  AgenticResearchSessionResponse,
  AgentActivityRecord,
  RefinementSession,
  ResearchUncertainty,
  SourceKey,
  StrategyVersionRecord,
  TopicProfile,
  TopicProfileResponse,
} from "./types";

const interestDraftCookieName = "morning_dispatch_interest_draft";
const interestDraftTtlSeconds = 60 * 60;
export const interestDraftTtlMs = interestDraftTtlSeconds * 1000;
const activeConversationStorageKey = "morning_dispatch_active_conversation";
const researchVersionPreferenceKey = "morning_dispatch_research_version";
const researchContinuityStorageKey = "morning_dispatch_research_continuity";
export const activeConversationTtlMs = 15 * 60 * 1000;
export const researchContinuityTtlMs = 7 * 24 * 60 * 60 * 1000;

export function isInternalResearchFailureMessage(content: string): boolean {
  return /(?:autonomous action limit|configured .+ budget|probe budget|planner (?:is|was|returned|repeated)|research agent reached)/i.test(
    content,
  );
}

export function userSafeAgentActivitySummary(
  actionKind: string,
  summary: string,
): string {
  return actionKind === "report_blocker" || isInternalResearchFailureMessage(summary)
    ? "Planning attempt paused"
    : summary;
}

export function loadResearchVersionPreference(): 1 | 2 | null {
  try {
    const value = window.localStorage.getItem(researchVersionPreferenceKey);
    return value === "1" ? 1 : value === "2" ? 2 : null;
  } catch {
    return null;
  }
}

export function saveResearchVersionPreference(version: 1 | 2): void {
  try {
    window.localStorage.setItem(researchVersionPreferenceKey, String(version));
  } catch {
    // The in-memory selection still works when storage is unavailable.
  }
}

export type ActiveConversationSnapshot = {
  flow: Extract<FlowState, "refining" | "confirm">;
  statement: string;
  submittedInterest: string;
  session: RefinementSession | null;
  agenticSession?: AgenticResearchSessionResponse["session"] | null;
  agenticUncertainty?: ResearchUncertainty | null;
  agenticBlocker?: string | null;
  agenticMessages?: AgenticConversationMessage[];
  agenticProfileEdits?: Partial<TopicProfile>;
  agentActivity?: AgentActivityRecord[];
  strategyVersions?: StrategyVersionRecord[];
  answer: string;
  topicProfile: TopicProfileResponse | null;
  draft: ConfirmationDraft;
  sourceSelection: Record<SourceKey, boolean>;
  foreignRegionsDraft: string[];
  refinementTargetExplorationId: string | null;
};

export type ResearchContinuitySnapshot = {
  statement: string;
  topicId: string | null;
  agentActivity: AgentActivityRecord[];
  strategyVersions: StrategyVersionRecord[];
};

type StoredActiveConversation = ActiveConversationSnapshot & {
  saved_at: number;
};

type StoredResearchContinuity = ResearchContinuitySnapshot & {
  saved_at: number;
};

export function loadInterestDraft(): string {
  const rawCookie = document.cookie
    .split("; ")
    .find((cookie) => cookie.startsWith(`${interestDraftCookieName}=`));
  if (!rawCookie) return "";
  try {
    const payload = JSON.parse(decodeURIComponent(rawCookie.split("=").slice(1).join("="))) as {
      statement?: string;
      expires_at?: number;
    };
    if (!payload.expires_at || payload.expires_at <= Date.now()) {
      clearInterestDraft();
      return "";
    }
    return typeof payload.statement === "string" ? payload.statement : "";
  } catch {
    clearInterestDraft();
    return "";
  }
}

export function saveInterestDraft(statement: string): void {
  const cleanStatement = statement.trim() ? statement : "";
  if (!cleanStatement) {
    clearInterestDraft();
    return;
  }
  const payload = encodeURIComponent(JSON.stringify({
    statement: cleanStatement,
    expires_at: Date.now() + interestDraftTtlMs,
  }));
  document.cookie = `${interestDraftCookieName}=${payload}; Max-Age=${interestDraftTtlSeconds}; Path=/; SameSite=Lax`;
}

export function clearInterestDraft(): void {
  document.cookie = `${interestDraftCookieName}=; Max-Age=0; Path=/; SameSite=Lax`;
}

function isActiveFlow(flow: unknown): flow is ActiveConversationSnapshot["flow"] {
  return flow === "refining" || flow === "confirm";
}

export function loadActiveConversationDraft(): ActiveConversationSnapshot | null {
  try {
    const raw = window.localStorage.getItem(activeConversationStorageKey);
    if (!raw) return null;
    const payload = JSON.parse(raw) as Partial<StoredActiveConversation>;
    if (!payload.saved_at || Date.now() - payload.saved_at > activeConversationTtlMs) {
      clearActiveConversationDraft();
      return null;
    }
    if (!isActiveFlow(payload.flow) || !payload.draft || !payload.sourceSelection) {
      clearActiveConversationDraft();
      return null;
    }
    return {
      flow: payload.flow,
      statement: typeof payload.statement === "string" ? payload.statement : "",
      submittedInterest: typeof payload.submittedInterest === "string" ? payload.submittedInterest : "",
      session: payload.session ?? null,
      agenticSession: payload.agenticSession ?? null,
      agenticUncertainty: payload.agenticUncertainty ?? null,
      agenticBlocker: typeof payload.agenticBlocker === "string" ? payload.agenticBlocker : null,
      agenticMessages: Array.isArray(payload.agenticMessages)
        ? payload.agenticMessages.filter(
            (message): message is AgenticConversationMessage => (
              typeof message?.id === "string"
              && (message?.role === "assistant" || message?.role === "user")
              && typeof message?.content === "string"
              && (
                message.role === "user"
                || !isInternalResearchFailureMessage(message.content)
              )
            ),
          ).slice(-40)
        : [],
      agenticProfileEdits: payload.agenticProfileEdits ?? {},
      agentActivity: Array.isArray(payload.agentActivity)
        ? payload.agentActivity.map((activity) => ({
            ...activity,
            summary: userSafeAgentActivitySummary(
              String(activity.action_kind || ""),
              String(activity.summary || ""),
            ),
          }))
        : [],
      strategyVersions: Array.isArray(payload.strategyVersions) ? payload.strategyVersions : [],
      answer: typeof payload.answer === "string" ? payload.answer : "",
      topicProfile: payload.topicProfile ?? null,
      draft: payload.draft,
      sourceSelection: payload.sourceSelection,
      foreignRegionsDraft: Array.isArray(payload.foreignRegionsDraft) ? payload.foreignRegionsDraft : [],
      refinementTargetExplorationId: typeof payload.refinementTargetExplorationId === "string"
        ? payload.refinementTargetExplorationId
        : null,
    };
  } catch {
    clearActiveConversationDraft();
    return null;
  }
}

export function loadResearchContinuity(): ResearchContinuitySnapshot | null {
  try {
    const raw = window.localStorage.getItem(researchContinuityStorageKey);
    if (!raw) return null;
    const payload = JSON.parse(raw) as Partial<StoredResearchContinuity>;
    if (!payload.saved_at || Date.now() - payload.saved_at > researchContinuityTtlMs) {
      clearResearchContinuity();
      return null;
    }
    if (!Array.isArray(payload.agentActivity) || !Array.isArray(payload.strategyVersions)) {
      clearResearchContinuity();
      return null;
    }
    return {
      statement: typeof payload.statement === "string" ? payload.statement : "",
      topicId: typeof payload.topicId === "string" ? payload.topicId : null,
      agentActivity: payload.agentActivity.map((activity) => ({
        ...activity,
        summary: userSafeAgentActivitySummary(
          String(activity.action_kind || ""),
          String(activity.summary || ""),
        ),
      })),
      strategyVersions: payload.strategyVersions,
    };
  } catch {
    clearResearchContinuity();
    return null;
  }
}

export function saveResearchContinuity(snapshot: ResearchContinuitySnapshot): void {
  try {
    window.localStorage.setItem(researchContinuityStorageKey, JSON.stringify({
      ...snapshot,
      agentActivity: snapshot.agentActivity.slice(-100),
      strategyVersions: snapshot.strategyVersions.slice(0, 25),
      saved_at: Date.now(),
    } satisfies StoredResearchContinuity));
  } catch {
    // The current research view remains available when browser storage is unavailable.
  }
}

export function clearResearchContinuity(): void {
  try {
    window.localStorage.removeItem(researchContinuityStorageKey);
  } catch {
    // Best effort.
  }
}

export function saveActiveConversationDraft(snapshot: ActiveConversationSnapshot): void {
  try {
    window.localStorage.setItem(activeConversationStorageKey, JSON.stringify({
      ...snapshot,
      saved_at: Date.now(),
    } satisfies StoredActiveConversation));
  } catch {
    // Storage can fail in private or quota-limited contexts; the in-memory chat should keep working.
  }
}

export function clearActiveConversationDraft(): void {
  try {
    window.localStorage.removeItem(activeConversationStorageKey);
  } catch {
    // Best effort.
  }
}

export function loadSessionValue<T>(key: string, fallback: T): T {
  try {
    const raw = window.sessionStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}
