from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_policy_default():
    r = client.post("/policy", json={
        "sku": "SKU012",
        "demand_dist": {"lambda": 20.0},
        "costs": {"holding": 1.0, "stockout": 10.0, "ordering": 5.0},
    })
    assert r.status_code == 200
    body = r.json()
    assert body["recommended_action"] >= 0
    assert "frontier_position" in body
    assert "decision_aid_disclaimer" in body


def test_newsvendor_module():
    from inventory_rl.models import newsvendor_qty

    Q = newsvendor_qty(holding=1.0, stockout=10.0, demand_lambda=20.0)
    assert isinstance(Q, int)
    assert Q > 0


def test_ss_simulator_smoke():
    import numpy as np
    from inventory_rl.models import simulate_ss

    rng = np.random.default_rng(42)
    demand = rng.poisson(lam=20, size=100)
    out = simulate_ss(demand, s=20, S=80, holding=1.0, stockout=10.0, ordering=5.0)
    assert out["fill_rate"] > 0
    assert out["total_cost"] > 0
