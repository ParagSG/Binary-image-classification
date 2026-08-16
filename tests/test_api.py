"""Integration tests for the FastAPI service endpoints. Uses an in-memory
untrained model (injected directly, bypassing the startup file load) so these
tests don't depend on a real trained model.pt being present in CI.
"""
import io

from fastapi.testclient import TestClient
from PIL import Image

from app import main as app_main
from src.models.model import SimpleCNN

client = TestClient(app_main.app)


def setup_module(_module):
    # Inject an untrained model directly so /predict works without a weights file.
    app_main._model = SimpleCNN()
    app_main._model.eval()


def _sample_jpeg_bytes():
    img = Image.new("RGB", (256, 256), color=(10, 200, 30))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_health_endpoint_reports_model_loaded():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_endpoint_returns_label_and_probabilities():
    files = {"file": ("cat.jpg", _sample_jpeg_bytes(), "image/jpeg")}
    resp = client.post("/predict", files=files)
    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] in ("cat", "dog")
    assert set(body["probabilities"].keys()) == {"cat", "dog"}


def test_predict_endpoint_rejects_unsupported_content_type():
    files = {"file": ("note.txt", b"hello world", "text/plain")}
    resp = client.post("/predict", files=files)
    assert resp.status_code == 400


def test_predict_endpoint_rejects_corrupt_image():
    files = {"file": ("fake.jpg", b"not a real image", "image/jpeg")}
    resp = client.post("/predict", files=files)
    assert resp.status_code == 400


def test_metrics_endpoint_exposes_prometheus_format():
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "inference_requests_total" in resp.text


def test_version_endpoint_reports_app_version():
    resp = client.get("/version")
    assert resp.status_code == 200
    assert resp.json() == {"version": app_main.app.version}
