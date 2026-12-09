"""QuickGELU everywhere for OpenAI CLIP (docs/additional_experiments_plan.md,
I1-I3): models are built with QuickGELU, the vision backend refuses a
zero-shot model that is not QuickGELU, and full fine-tuning starts from
zeroshot.pt instead of a freshly built model."""

import inspect
from argparse import Namespace

import pytest
import torch
from open_clip.transformer import QuickGELU

from src.backends import vision_backend
from src.check_checkpoints import gelu_types, require_quick_gelu


def _model(act):
    return torch.nn.Sequential(torch.nn.Linear(2, 2), act(), torch.nn.Linear(2, 2), act())


# --- I1: ImageEncoder asks open_clip for QuickGELU ---------------------------


@pytest.mark.parametrize("model,expected", [("ViT-B-16", True), ("ViT-B-16__pretrained__laion2b_s34b_b88k", False)])
def test_image_encoder_forces_quick_gelu_for_openai_weights(monkeypatch, model, expected):
    from src import modeling

    calls = []

    def fake_create(name, **kwargs):
        calls.append((name, kwargs))
        return Namespace(), None, None

    monkeypatch.setattr(modeling.open_clip, "create_model_and_transforms", fake_create)
    modeling.ImageEncoder(Namespace(model=model, openclip_cachedir=None, cache_dir=None), keep_lang=True)

    assert calls[0][1]["force_quick_gelu"] is expected


# --- I3: the check --------------------------------------------------------------


def test_gelu_types_names_the_activations():
    assert gelu_types(_model(QuickGELU)) == {"QuickGELU"}
    assert gelu_types(_model(torch.nn.GELU)) == {"GELU"}


@pytest.mark.parametrize("act", [torch.nn.GELU, torch.nn.ReLU])
def test_require_quick_gelu_refuses_other_activations(tmp_path, act):
    path = tmp_path / "zeroshot.pt"
    torch.save(_model(act), path)
    with pytest.raises(RuntimeError, match="not QuickGELU"):
        require_quick_gelu(path)


def test_require_quick_gelu_accepts_quick_gelu(tmp_path):
    path = tmp_path / "zeroshot.pt"
    torch.save(_model(QuickGELU), path)
    require_quick_gelu(path)


# --- I2 and I3 in the vision backend -----------------------------------------


@pytest.mark.quick_gelu_check
def test_ensure_zeroshot_checkpoint_builds_once_and_checks(tmp_path, monkeypatch):
    path = tmp_path / "zeroshot.pt"
    built = []

    class FakeEncoder:
        def __init__(self, args, keep_lang=False):
            built.append(keep_lang)

        def save(self, filename):
            torch.save(_model(QuickGELU), filename)

    monkeypatch.setattr(vision_backend, "get_zeroshot_checkpoint", lambda model: str(path))
    monkeypatch.setattr(vision_backend, "ImageEncoder", FakeEncoder)
    args = Namespace(model="ViT-B-16")

    assert vision_backend._ensure_zeroshot_checkpoint(args) == str(path)
    assert vision_backend._ensure_zeroshot_checkpoint(args) == str(path)
    assert built == [True]  # built and saved once, then read back


@pytest.mark.quick_gelu_check
def test_ensure_zeroshot_checkpoint_refuses_a_gelu_model(tmp_path, monkeypatch):
    path = tmp_path / "zeroshot.pt"
    torch.save(_model(torch.nn.GELU), path)
    monkeypatch.setattr(vision_backend, "get_zeroshot_checkpoint", lambda model: str(path))

    with pytest.raises(RuntimeError, match="not QuickGELU"):
        vision_backend._ensure_zeroshot_checkpoint(Namespace(model="ViT-B-16"))


def test_full_fine_tuning_starts_from_zeroshot_pt():
    """The first full split used to be built afresh (ImageEncoder(args)), so
    training and merging could run on different architectures."""
    source = inspect.getsource(vision_backend._run_sequential_finetuning)

    assert "_ensure_zeroshot_checkpoint(args)" in source
    assert "ImageEncoder(args, keep_lang=True)" not in source
