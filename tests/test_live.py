"""Run the plugin inside Hermes against the live Silk Compute API.

Set SILK_API_KEY and run this file with Hermes's Python environment:

    SILK_API_KEY=sk-... /path/to/hermes-agent/.venv/bin/python -m pytest tests
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

KEY = os.environ.get("SILK_API_KEY", "")
pytestmark = pytest.mark.skipif(not KEY, reason="needs SILK_API_KEY")

# Create an isolated HERMES_HOME with only this plugin before importing Hermes.
HOME = Path(tempfile.mkdtemp(prefix="hermes-silkcompute-"))
(HOME / "plugins").mkdir()
(HOME / "plugins" / "silkcompute").symlink_to(Path(__file__).resolve().parents[1])
os.environ["HERMES_HOME"] = str(HOME)


@pytest.fixture(scope="module")
def profile():
    from providers import get_provider_profile

    return get_provider_profile("silkcompute")


@pytest.fixture(scope="module")
def models(profile):
    return profile.fetch_models(api_key=KEY)


def test_picker_lists_uncensored_models_first(profile, models):
    assert models, "no models listed"
    uncensored = [model for model in models if model.endswith("-uncensored")]
    assert uncensored and models[: len(uncensored)] == uncensored
    for model in models:
        assert profile.get_model_context_length(model) > 0, model
        assert profile.model_capabilities[model]["supports_tools"], model


def test_chat_gets_reply(models):
    hermes = Path(sys.executable).with_name("hermes")
    result = subprocess.run(
        [str(hermes), "-z", "Reply with the single word OK.", "--provider", "silkcompute", "-m", models[0]],
        env={**os.environ, "HERMES_HOME": str(HOME)},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip(), result.stderr


def test_usage_shows_credit(profile):
    snapshot = profile.fetch_account_usage(api_key=KEY)
    assert snapshot.details[0].startswith("Credit: $") or snapshot.details[0].startswith("Credit: -$")
