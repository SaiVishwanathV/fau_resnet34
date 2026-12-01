"""Tests for the model definitions and weight loading (need PyTorch)."""
import pytest

torch = pytest.importorskip("torch")

from app.model.load_model import VARIANTS, ModelLoadError, build_model, load_weights  # noqa: E402


@pytest.mark.parametrize("name", list(VARIANTS))
def test_forward_shape(name: str) -> None:
    model = build_model(name).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 1, 256, 256))
    assert tuple(out.shape) == (1, 4, 256, 256)


@pytest.mark.parametrize("name", list(VARIANTS))
def test_weights_round_trip(name: str, tmp_path) -> None:
    path = tmp_path / f"{name}.pt"
    torch.save(build_model(name).state_dict(), path)
    model = load_weights(name, path, torch.device("cpu"))
    assert not model.training


def test_weights_for_wrong_variant_are_rejected(tmp_path) -> None:
    path = tmp_path / "full_cos.pt"
    torch.save(build_model("baseline_cos").state_dict(), path)  # baseline weights, full architecture
    with pytest.raises(ModelLoadError):
        load_weights("full_cos", path, torch.device("cpu"))


def test_unknown_variant_is_rejected() -> None:
    with pytest.raises(ModelLoadError):
        build_model("does_not_exist")


def test_v3_forward_shape_and_round_trip(tmp_path) -> None:
    model = build_model("v3").eval()
    with torch.no_grad():
        out = model(torch.rand(1, 1, 256, 256))
    assert tuple(out.shape) == (1, 4, 256, 256)
    path = tmp_path / "v3.pt"
    torch.save(model.state_dict(), path)
    assert not load_weights("v3", path, torch.device("cpu")).training


def test_fau_resnet34_forward_shape_and_round_trip(tmp_path) -> None:
    model = build_model("fau_resnet34").eval()
    with torch.no_grad():
        out = model(torch.rand(1, 1, 256, 256))
    assert tuple(out.shape) == (1, 4, 256, 256)
    path = tmp_path / "fau_resnet34.pt"
    torch.save(model.state_dict(), path)
    assert not load_weights("fau_resnet34", path, torch.device("cpu")).training
