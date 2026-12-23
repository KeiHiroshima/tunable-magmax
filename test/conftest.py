import os

# Keep HF downloads (models + datasets) inside the repo's own gitignored
# `datasets/` dir instead of the shared `~/.cache/huggingface`, matching the
# vision pipeline's MAGMAX_DATA_DIR convention.
os.environ.setdefault(
    "HF_HOME", os.path.join(os.path.dirname(__file__), "..", "datasets", "hf_cache")
)


import pytest


@pytest.fixture(autouse=True)
def _skip_quick_gelu_check(request, monkeypatch):
    """The vision backend checks that the zero-shot model on disk is QuickGELU
    (src/check_checkpoints.py::require_quick_gelu) before it trains or merges.
    Tests drive that backend with stand-in models and stubbed paths, so the
    check is switched off there; test/test_quick_gelu.py tests it directly.
    Mark a test with `quick_gelu_check` to keep the real check."""
    if request.node.get_closest_marker("quick_gelu_check"):
        return
    import src.backends.vision_backend as vision_backend

    monkeypatch.setattr(vision_backend, "require_quick_gelu", lambda path: None)


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "quick_gelu_check: keep the vision backend's QuickGELU check"
    )
