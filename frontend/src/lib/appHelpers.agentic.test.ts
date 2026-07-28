import { describe, expect, it } from "vitest";
import { confirmedInterpretationFields, emptyDraft } from "./appHelpers";
import type { TopicProfile } from "./types";

function profile(patch: Partial<TopicProfile>): TopicProfile {
  return {
    topic_id: "topic-1",
    statement: "AI agents",
    scope: "AI agents",
    source_selection: { web_search: true },
    ...patch,
  };
}

describe("confirmedInterpretationFields", () => {
  it("preserves inferred V2 assumptions over untouched draft defaults", () => {
    const result = confirmedInterpretationFields(
      profile({
        scope: "Production-grade agent reliability",
        depth: "practitioner",
        recency_weighting: "breaking",
        lookback_hours: 24,
        exclusions: ["consumer chatbots"],
        must_have_terms: ["evaluations"],
      }),
      emptyDraft(),
      "AI agents",
    );

    expect(result).toEqual({
      scope: "Production-grade agent reliability",
      depth: "practitioner",
      recency_weighting: "breaking",
      lookback_hours: 24,
      exclusions: ["consumer chatbots"],
      must_have_terms: ["evaluations"],
    });
  });

  it("keeps an explicitly edited source window", () => {
    const draft = {
      ...emptyDraft(),
      recency_weighting: "last_year" as const,
      lookback_hours: 8760,
      sourceScopeTouched: true,
    };
    const result = confirmedInterpretationFields(
      profile({ recency_weighting: "breaking", lookback_hours: 24 }),
      draft,
      "AI agents",
    );

    expect(result.recency_weighting).toBe("last_year");
    expect(result.lookback_hours).toBe(8760);
  });
});
