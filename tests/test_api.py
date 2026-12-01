"""API tests. Weights are random, so these check the plumbing, not accuracy."""
import base64
import io

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app.config import Settings  # noqa: E402
from app.factory import create_app  # noqa: E402
from app.model.load_model import build_model  # noqa: E402


def make_settings(weights_dir, max_upload_bytes: int = 5 * 1024 * 1024, enable_ui: bool = False) -> Settings:
    return Settings(
        weights_dir=weights_dir,
        default_model="full_cos",
        device="cpu",
        log_level="WARNING",
        max_upload_bytes=max_upload_bytes,
        enable_ui=enable_ui,
    )


def png_bytes(size: int = 64) -> bytes:
    array = (np.random.RandomState(0).rand(size, size) * 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def weights_dir(tmp_path):
    torch.manual_seed(0)
    for name in ("full_cos", "baseline_cos"):
        torch.save(build_model(name).state_dict(), tmp_path / f"{name}.pt")
    return tmp_path


def test_health_is_degraded_without_weights(tmp_path) -> None:
    client = TestClient(create_app(make_settings(tmp_path)))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "degraded"


def test_predict_is_unavailable_without_weights(tmp_path) -> None:
    client = TestClient(create_app(make_settings(tmp_path)))
    response = client.post("/predict", files={"image": ("s.png", png_bytes(), "image/png")})
    assert response.status_code == 503


def test_health_and_models_with_weights(weights_dir) -> None:
    client = TestClient(create_app(make_settings(weights_dir)))
    health = client.get("/health").json()
    assert health["status"] == "healthy"
    assert sorted(health["models_loaded"]) == ["baseline_cos", "full_cos"]
    assert health["default_model"] == "full_cos"
    assert client.get("/models").json()["default"] == "full_cos"


def test_predict_returns_segmentation(weights_dir) -> None:
    client = TestClient(create_app(make_settings(weights_dir)))
    response = client.post(
        "/predict",
        files={"image": ("slice.png", png_bytes(), "image/png")},
        data={"model": "baseline_cos"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["model_name"] == "baseline_cos"
    assert set(payload["classes"]) == {"kidney", "tumor", "cyst"}
    assert payload["disclaimer"]
    overlay = Image.open(io.BytesIO(base64.b64decode(payload["overlay_png"])))
    assert overlay.size == (256, 256) and overlay.mode == "RGB"
    mask = np.asarray(Image.open(io.BytesIO(base64.b64decode(payload["mask_png"]))))
    assert set(np.unique(mask)) <= {0, 1, 2, 3}


def test_predict_uses_default_model(weights_dir) -> None:
    client = TestClient(create_app(make_settings(weights_dir)))
    response = client.post("/predict", files={"image": ("slice.png", png_bytes(), "image/png")})
    assert response.status_code == 200
    assert response.json()["model_name"] == "full_cos"


def test_predict_rejects_unreadable_image(weights_dir) -> None:
    client = TestClient(create_app(make_settings(weights_dir)))
    response = client.post("/predict", files={"image": ("x.png", b"not-an-image", "image/png")})
    assert response.status_code == 400


def test_predict_rejects_unknown_model(weights_dir) -> None:
    client = TestClient(create_app(make_settings(weights_dir)))
    response = client.post(
        "/predict",
        files={"image": ("slice.png", png_bytes(), "image/png")},
        data={"model": "nope"},
    )
    assert response.status_code == 400


def test_predict_rejects_empty_upload(weights_dir) -> None:
    client = TestClient(create_app(make_settings(weights_dir)))
    response = client.post("/predict", files={"image": ("e.png", b"", "image/png")})
    assert response.status_code == 400


def test_predict_rejects_oversized_upload(weights_dir) -> None:
    client = TestClient(create_app(make_settings(weights_dir, max_upload_bytes=100)))
    response = client.post("/predict", files={"image": ("slice.png", png_bytes(), "image/png")})
    assert response.status_code == 413


def test_index_page_is_html(tmp_path) -> None:
    client = TestClient(create_app(make_settings(tmp_path, enable_ui=True)))
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Segment" in response.text


def test_v3_is_served_when_its_weights_exist(tmp_path) -> None:
    torch.manual_seed(0)
    torch.save(build_model("v3").state_dict(), tmp_path / "v3.pt")
    client = TestClient(create_app(make_settings(tmp_path)))
    assert "v3" in client.get("/health").json()["models_loaded"]
    response = client.post(
        "/predict", files={"image": ("slice.png", png_bytes(), "image/png")}, data={"model": "v3"}
    )
    assert response.status_code == 200 and response.json()["model_name"] == "v3"


def test_fau_resnet34_is_served_when_its_weights_exist(tmp_path) -> None:
    torch.manual_seed(0)
    torch.save(build_model("fau_resnet34").state_dict(), tmp_path / "fau_resnet34.pt")
    client = TestClient(create_app(make_settings(tmp_path)))
    assert "fau_resnet34" in client.get("/health").json()["models_loaded"]
    response = client.post(
        "/predict", files={"image": ("slice.png", png_bytes(), "image/png")}, data={"model": "fau_resnet34"}
    )
    assert response.status_code == 200 and response.json()["model_name"] == "fau_resnet34"
