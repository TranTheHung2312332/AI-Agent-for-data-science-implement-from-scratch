import pytest
from pydantic import ValidationError

from src.config import Settings


@pytest.mark.parametrize(
    "url",
    [
        "ws://localhost:8888",
        "http://localhost:99999",
        "http://user:password@localhost:8888",
        "http://localhost:8888/jupyter?token=abc",
        "https://localhost:8888/#fragment",
    ],
)
def test_rejects_invalid_jupyter_url(url):
    with pytest.raises(ValidationError, match="Jupyter URL"):
        Settings(_env_file=None, DSA_JUPYTER_URL=url)


def test_loads_prefixed_settings_without_exposing_token(monkeypatch, tmp_path):
    monkeypatch.setenv("DSA_JUPYTER_URL", "https://localhost:8888/jupyter/")
    monkeypatch.setenv("JUPYTER_URL", "http://127.0.0.1:8888")
    monkeypatch.setenv("DSA_JUPYTER_TOKEN", "example-private-token")
    monkeypatch.setenv("DSA_WORKSPACE_ROOT", str(tmp_path / "workspace"))

    settings = Settings(_env_file=None)

    assert settings.jupyter_url == "https://localhost:8888/jupyter/"
    assert settings.workspace_root == tmp_path / "workspace"
    assert settings.jupyter_token is not None
    assert settings.jupyter_token.get_secret_value() == "example-private-token"
    assert "example-private-token" not in repr(settings)


@pytest.mark.parametrize(
    "values",
    [
        {"DSA_JUPYTER_TOKEN": "  "},
        {"http_timeout_seconds": float("inf")},
        {"execution_timeout_seconds": 10, "max_execution_timeout_seconds": 5},
        {"max_output_bytes": 1},
        {"max_output_bytes": 10, "max_ws_message_bytes": 5},
    ],
)
def test_rejects_invalid_token_or_limits(values):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **values)
