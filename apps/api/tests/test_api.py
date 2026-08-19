from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_mock_run_and_graph_contract():
    response = client.post("/api/runs", json={"prompt": "The capital of Germany is", "mode": "mock"})
    assert response.status_code == 201
    run = response.json()
    assert run["mode"] == "mock"
    assert run["status"] == "complete"
    assert run["model"]["kv_heads"] == 2

    graph = client.get(f"/api/runs/{run['run_id']}/graph")
    assert graph.status_code == 200
    body = graph.json()
    assert body["direction"] == "RIGHT"
    assert len([node for node in body["nodes"] if node["kind"] == "layer"]) == 24
