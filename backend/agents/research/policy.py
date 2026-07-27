"""Policy engine for research strategy mutations and constraint enforcement."""

from __future__ import annotations

import copy
import uuid
from datetime import datetime, UTC
from typing import Tuple

from backend.agents.research.types import (
    ChangeAuthority,
    SearchStrategyVersion,
    StrategyDelta,
    StrategyMutationResult,
)


def apply_strategy_delta(
    current: SearchStrategyVersion,
    delta: StrategyDelta,
    authority: ChangeAuthority,
) -> Tuple[SearchStrategyVersion, StrategyMutationResult]:
    """Apply a strategy delta to produce a new version while enforcing authority rules.
    
    Hard user constraints set by USER authority cannot be overridden by AGENT authority.
    """
    result = StrategyMutationResult()
    new_profile = copy.deepcopy(current.profile_snapshot)
    new_query_configs = copy.deepcopy(current.query_configs)

    user_hard_sources = new_profile.get("user_hard_sources", {})
    explicit_fields = {
        str(field)
        for field in new_profile.get("_explicit_user_fields", [])
        if isinstance(field, str)
    }
    source_field = (
        "source_selection"
        if "source_selection" in new_profile
        else "sources"
        if "sources" in new_profile
        else "source_selection"
    )
    selected_sources = dict(new_profile.get(source_field) or {})

    # Process source adjustments
    for source, enabled in delta.adjust_sources.items():
        source_is_hard = (
            source in user_hard_sources
            or (
                source_field in explicit_fields
                and source in selected_sources
            )
        )
        if authority == ChangeAuthority.AGENT and source_is_hard:
            result.rejected_changes.append(
                f"Agent cannot modify hard user source constraint: {source}"
            )
            continue
        new_profile.setdefault(source_field, {})[source] = enabled
        if authority == ChangeAuthority.USER:
            user_hard_sources[source] = enabled
        result.applied_changes.append(f"Adjusted source {source} to {enabled}")

    new_profile["user_hard_sources"] = user_hard_sources

    # Process keyword additions
    for kw in delta.add_keywords:
        existing_kws = new_profile.setdefault("keywords", [])
        if kw not in existing_kws:
            existing_kws.append(kw)
            result.applied_changes.append(f"Added keyword: {kw}")

    # Process keyword removals
    for kw in delta.remove_keywords:
        existing_kws = new_profile.get("keywords", [])
        user_hard_keywords = {
            *new_profile.get("user_hard_keywords", []),
            *new_profile.get("must_have_terms", []),
            *new_profile.get("priority_terms", []),
        }
        if authority == ChangeAuthority.AGENT and kw in user_hard_keywords:
            result.rejected_changes.append(
                f"Agent cannot remove hard user keyword: {kw}"
            )
            continue
        if kw in existing_kws:
            existing_kws.remove(kw)
            result.applied_changes.append(f"Removed keyword: {kw}")

    # Process source weight adjustments
    for source, weight in delta.weight_adjustments.items():
        source_is_hard = (
            source in user_hard_sources
            or (
                source_field in explicit_fields
                and source in selected_sources
            )
        )
        if authority == ChangeAuthority.AGENT and source_is_hard:
            result.rejected_changes.append(
                f"Agent cannot reweight hard user source constraint: {source}"
            )
            continue
        new_query_configs.setdefault("source_weights", {})[source] = weight
        result.applied_changes.append(f"Set source weight for {source} to {weight}")

    # Create new immutable strategy version
    new_version_number = current.version_number + 1
    new_version_id = f"{current.topic_id}_v{new_version_number}_{uuid.uuid4().hex[:8]}"

    new_strategy = SearchStrategyVersion(
        version_id=new_version_id,
        topic_id=current.topic_id,
        version_number=new_version_number,
        created_at=datetime.now(UTC).isoformat(),
        profile_snapshot=new_profile,
        query_configs=new_query_configs,
        is_active=True,
    )

    return new_strategy, result
