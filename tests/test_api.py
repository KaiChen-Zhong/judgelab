"""FastAPI integration tests for JudgeLab REST API and Web Dashboard."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from judgelab.api.server import create_app


def test_api_endpoints(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "api_test.db")
    with TestClient(app) as client:
        # Dashboard HTML
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "JudgeLab" in r_html.text

        # Health & Judges
        r_health = client.get("/api/v1/health")
        assert r_health.status_code == 200
        assert "strong-deepseek-r1" in r_health.json()["judges"]

        # Rubrics
        r_rubrics = client.get("/api/v1/rubrics")
        assert r_rubrics.status_code == 200
        assert len(r_rubrics.json()) >= 2

        # Evaluate
        r_eval = client.post(
            "/api/v1/evaluate",
            json={"judge_name": "strong-deepseek-r1", "rubric_id": "agent_general_pointwise", "limit": 40},
        )
        assert r_eval.status_code == 200
        assert r_eval.json()["cohen_kappa_quadratic"]["value"] > 0.70

        # Cascade
        r_cas = client.post(
            "/api/v1/cascade/run",
            json={"tier1_judge": "calibrated-qwen3-8b", "tier2_judge": "strong-deepseek-r1", "limit": 40},
        )
        assert r_cas.status_code == 200
        assert r_cas.json()["summary"]["cost_reduction_pct"] > 20.0

        # Real-time AgentBench-Lite scoring endpoint
        r_score = client.post(
            "/api/v1/judge/score",
            json={
                "prompt": "查询订单物流并理赔",
                "response": "Step 1: 调用 get_order_shipping -> Step 2: 发起运费险理赔并通知用户。",
                "candidate_family": "gpt",
            },
        )
        assert r_score.status_code == 200
        assert 1 <= r_score.json()["score_1_to_5"] <= 5

        # Drift simulation
        r_drift = client.post(
            "/api/v1/drift/simulate",
            json={"judge_name": "strong-deepseek-r1", "drift_mean_shift": 0.5, "limit": 50},
        )
        assert r_drift.status_code == 200
        assert r_drift.json()["status"] in {"WARNING", "CRITICAL"}
