import type { Exploration, LibraryResponse } from "../../lib/types";

export type AdminLibraryMeta = {
  page: number;
  page_size: number;
  search: string;
  status?: string | null;
  totals: Record<string, number>;
  has_more: boolean;
  payload_bytes: number;
  payload_limit_bytes: number;
  truncated_for_payload: boolean;
};

export type AdminLibraryResponse = LibraryResponse & {
  meta: AdminLibraryMeta;
};

export type AdminLibraryActivityItem = Exploration & {
  display_name: string;
  queue_position: number | null;
  current_stage: string | null;
  elapsed_seconds: number;
  heartbeat_at: string;
  latest_event: {
    sequence?: number;
    timestamp?: string;
    event?: string;
    summary?: string;
    status?: string;
  } | null;
};

export type AdminLibraryActivity = {
  items: AdminLibraryActivityItem[];
  recent_items?: AdminLibraryActivityItem[];
  meta: {
    active_count: number;
    returned: number;
    recent_count?: number;
    truncated: boolean;
    poll_after_ms: number;
    payload_bytes: number;
    server_time?: string;
  };
};

export function mergeLibraryActivity(
  library: LibraryResponse,
  activity: AdminLibraryActivity,
): { library: LibraryResponse; terminalDetected: boolean } {
  const activeById = new Map(
    activity.items.map((item) => [item.exploration_id, item]),
  );
  const previousActive = library.explorations.filter(
    (item) => item.status === "queued" || item.status === "running",
  );
  const updatedExplorations = library.explorations.map(
    (item) => activeById.get(item.exploration_id) ?? item,
  );
  for (const item of activity.items) {
    if (!updatedExplorations.some(
      (existing) => existing.exploration_id === item.exploration_id,
    )) {
      updatedExplorations.unshift(item);
    }
  }
  const updatedDigests = library.digests.map((topic) => {
    const active = activity.items.find((item) => item.topic_id === topic.topic_id);
    return active ? { ...topic, latest_exploration: active } : topic;
  });
  const completeSnapshot = !activity.meta.truncated
    && activity.meta.returned === activity.meta.active_count;
  const terminalDetected = completeSnapshot && previousActive.some(
    (item) => !activeById.has(item.exploration_id),
  );
  return {
    library: {
      ...library,
      explorations: updatedExplorations,
      digests: updatedDigests,
    },
    terminalDetected,
  };
}
