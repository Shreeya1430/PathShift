"""API integration tests for MD6 FastAPI backend."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "torch" in body
    assert "openslide_available" in body


def test_models_endpoint_reports_gated_honesty() -> None:
    r = client.get("/api/models")
    assert r.status_code == 200
    models = {m["id"]: m for m in r.json()["models"]}
    assert "uni" in models and "conch" in models and "phikon" in models
    assert "resnet50_imagenet" in models and "densenet121_imagenet" in models
    assert models["uni"]["gated"] is True
    assert models["conch"]["gated"] is True
    assert models["phikon"]["gated"] is False


def test_docs_reproducibility_endpoint() -> None:
    r = client.get("/api/docs/reproducibility")
    assert r.status_code == 200
    body = r.json()
    assert body["dataset_license"].startswith("CC0")
    assert len(body["integrity_guarantees"]) >= 4


def test_dataset_and_experiments_when_ready() -> None:
    health = client.get("/api/health").json()
    if health["dataset_ready"]:
        ds = client.get("/api/dataset/summary")
        assert ds.status_code == 200
        assert ds.json()["cohort"]["total_patches"] > 0
        patches = client.get("/api/dataset/patches?limit=5")
        assert patches.status_code == 200
        assert len(patches.json()["items"]) > 0
        first_id = patches.json()["items"][0]["image_id"]
        img_resp = client.get(f"/api/patches/{first_id}/image?stain=macenko")
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/png"

    if health["experiments_ready"]:
        slides = client.get("/api/slides").json()["slides"]
        first = slides[0]
        viewer = client.get(f"/api/slides/{first['slide_id']}/viewer").json()
        assert viewer["stage"] == first["stage"]
        assert viewer["slide_label"] == int(viewer["stage"] != "negative")
        for patch in viewer["patches"]:
            assert 0 <= patch["pred_prob"] <= 1
            if viewer["mil_slide_tumor_prob"] is None:
                assert patch["attention_weight"] is None
        for path in [
            "/api/experiments/summary",
            "/api/experiments/ablations",
            "/api/experiments/loco",
            "/api/experiments/few-shot",
            "/api/experiments/mil",
            "/api/experiments/errors",
            "/api/experiments/configs",
            "/api/experiments/jobs",
            "/api/insights/summary",
            "/api/predictions/history",
        ]:
            resp = client.get(path)
            assert resp.status_code == 200, f"Failed {path}: {resp.text}"

    if health["dataset_ready"]:
        patches = client.get("/api/dataset/patches?limit=1").json()["items"]
        if patches:
            cmp_r = client.get(f"/api/preprocessing/compare/{patches[0]['image_id']}?aug_seed=42")
            assert cmp_r.status_code == 200
            assert len(cmp_r.json()["variants"]) == 4
