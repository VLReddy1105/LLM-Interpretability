from __future__ import annotations

import math

from app.schemas.trace import SamplingCandidate


def replay_sampling(
    logits: list[float],
    token_ids: list[int],
    temperature: float,
    top_k: int,
    top_p: float,
) -> list[SamplingCandidate]:
    scaled = [(token_id, logit, logit / max(temperature, 1e-6)) for token_id, logit in zip(token_ids, logits, strict=True)]
    scaled.sort(key=lambda item: item[2], reverse=True)
    scaled = scaled[: max(1, min(top_k, len(scaled)))]
    peak = scaled[0][2]
    exponentials = [math.exp(item[2] - peak) for item in scaled]
    total = sum(exponentials)
    raw = [value / total for value in exponentials]

    cumulative = 0.0
    entries: list[tuple[int, float, float, float, bool]] = []
    for index, ((token_id, logit, _), probability) in enumerate(zip(scaled, raw, strict=True)):
        previous = cumulative
        cumulative += probability
        entries.append((token_id, logit, probability, cumulative, index == 0 or previous < top_p))
    eligible_mass = sum(probability for _, _, probability, _, eligible in entries if eligible)
    return [
        SamplingCandidate(
            token_id=token_id,
            logit=logit,
            probability=probability / eligible_mass if eligible else 0.0,
            cumulative_probability=cumulative_probability,
            eligible=eligible,
        )
        for token_id, logit, probability, cumulative_probability, eligible in entries
    ]
