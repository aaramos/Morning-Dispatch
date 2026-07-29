import { useEffect, useRef, useState } from "react";

import { api } from "../../lib/api";
import type { AdminLibraryActivity } from "./adminLibrary";

const DEFAULT_POLL_MS = 2_200;

export type AdminLibraryActivityState = {
  activity: AdminLibraryActivity | null;
  lastUpdatedAt: number | null;
  connectionError: string | null;
};

export function useAdminLibraryActivity(
  enabled: boolean,
  onTerminal: () => void,
): AdminLibraryActivityState {
  const [state, setState] = useState<AdminLibraryActivityState>({
    activity: null,
    lastUpdatedAt: null,
    connectionError: null,
  });
  const previousActiveIds = useRef<Set<string>>(new Set());

  useEffect(() => {
    if (!enabled) {
      previousActiveIds.current = new Set();
      return;
    }

    let stopped = false;
    let timer: number | null = null;

    const schedule = (delay: number) => {
      if (stopped) return;
      timer = window.setTimeout(() => {
        void poll();
      }, Math.max(750, delay));
    };

    const poll = async () => {
      try {
        const activity = await api<AdminLibraryActivity>("/api/admin/library/activity");
        if (stopped) return;
        const nextIds = new Set(activity.items.map((item) => item.exploration_id));
        const completeSnapshot = !activity.meta.truncated
          && activity.meta.returned === activity.meta.active_count;
        const terminalDetected = completeSnapshot
          && [...previousActiveIds.current].some((id) => !nextIds.has(id));
        previousActiveIds.current = nextIds;
        setState({
          activity,
          lastUpdatedAt: Date.now(),
          connectionError: null,
        });
        if (terminalDetected) onTerminal();
        schedule(activity.meta.poll_after_ms || DEFAULT_POLL_MS);
      } catch (error) {
        if (stopped) return;
        setState((current) => ({
          ...current,
          connectionError: error instanceof Error
            ? error.message
            : "Progress updates are temporarily unavailable.",
        }));
        schedule(DEFAULT_POLL_MS);
      }
    };

    void poll();
    return () => {
      stopped = true;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [enabled, onTerminal]);

  return state;
}
