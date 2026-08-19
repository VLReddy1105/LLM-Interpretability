from app.services.sampling import replay_sampling


def test_sampling_probabilities_are_normalized_after_filters():
    result = replay_sampling(
        logits=[13.7, 11.1, 10.8, 9.6],
        token_ids=[1, 2, 3, 4],
        temperature=0.7,
        top_k=3,
        top_p=0.9,
    )

    assert len(result) == 3
    assert result[0].token_id == 1
    assert sum(item.probability for item in result) == pytest.approx(1.0)
    assert any(not item.eligible for item in result) or len(result) == 1


def test_temperature_flattens_distribution():
    cold = replay_sampling([4, 2, 1], [1, 2, 3], 0.2, 3, 1)
    warm = replay_sampling([4, 2, 1], [1, 2, 3], 2.0, 3, 1)
    assert cold[0].probability > warm[0].probability


import pytest
