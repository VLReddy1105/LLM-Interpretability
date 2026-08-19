from uuid import uuid4

from app.schemas.trace import Provenance, TensorSummary
from app.tracing.tensor_store import InMemoryTensorStore


def test_tensor_payload_is_lazy_and_scoped_to_run():
    store = InMemoryTensorStore()
    run_id = uuid4()
    reference = store.put(
        run_id=run_id,
        generation_step=0,
        layer=14,
        component="self_attn.q_proj",
        name="q",
        payload=[[1.0, 2.0]],
        summary=TensorSummary(shape=[1, 2], dtype="float32", device="cpu", provenance=Provenance.FIXTURE),
    )

    assert reference.summary.shape == [1, 2]
    assert store.get(reference.tensor_id, run_id).payload == [[1.0, 2.0]]
    assert store.get(reference.tensor_id, uuid4()) is None
    assert store.for_run(run_id) == [reference]
    assert store.delete_run(run_id) == 1
