"""Register Silk Compute as a Hermes Agent model provider.

This plugin registers ``silkcompute``, with the aliases ``silk`` and
``silk-compute``, against Silk Compute's Chat Completions API. It loads
the model list, context windows, image support, and reasoning levels from
the API with the user's key, so new models appear without a plugin update.
Running ``/usage`` shows the account's credit balance.
"""

from __future__ import annotations

import contextvars
import json
import logging
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

logger = logging.getLogger(__name__)

VERSION = "0.1.0"
BASE_URL = "https://api.silkcompute.com/v1"
KEY_ENV = "SILK_API_KEY"
BASE_URL_ENV = "SILK_BASE_URL"
USER_AGENT = f"hermes-silkcompute/{VERSION}"
# Keep returning the cached model list while a fresh one loads in the background.
REFRESH_AFTER = 3600.0
# Wait at least this many seconds before retrying a failed background refresh.
RETRY_AFTER = 60.0


@dataclass(frozen=True)
class Model:
    id: str
    context: int | None
    # None when /v1/models omits reasoning levels, or an empty tuple when the model has none.
    efforts: tuple[str, ...] | None
    # None when /codex/models omits image support.
    images: bool | None


@dataclass(frozen=True)
class ModelList:
    models: dict[str, Model]
    # Models shown in the picker, with uncensored models first and standard models after.
    listed: tuple[str, ...]
    loaded: float


_lock = threading.Lock()
# Cached model lists keyed by API root URL.
_model_lists: dict[str, ModelList] = {}
_attempts: dict[str, float] = {}
_loading: set[str] = set()
# Store the profile's model_capabilities entries and replace them on every refresh.
_capabilities: dict[str, dict[str, Any]] = {}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Block HTTP redirects so requests never send the API key to another host."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


_opener = urllib.request.build_opener(_NoRedirect)


def _secret(name: str) -> str:
    from agent.secret_scope import get_secret

    try:
        return str(get_secret(name) or "").strip()
    except Exception:
        # Return an empty string when no Hermes agent secret scope is active.
        return ""


def _root(base_url: str | None) -> str:
    """Return the API base URL without a trailing ``/v1`` segment."""
    base = (base_url or _secret(BASE_URL_ENV) or BASE_URL).strip().rstrip("/")
    return base[: -len("/v1")] if base.endswith("/v1") else base


def _get(url: str, key: str, timeout: float) -> Any:
    request = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {key}", "Accept": "application/json", "User-Agent": USER_AGENT},
    )
    with _opener.open(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _positive(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def parse_models(listed: Any, codex: Any) -> ModelList | None:
    """Build a model list from ``GET /v1/models`` and optional ``GET /codex/models`` data."""
    entries = listed.get("data") if isinstance(listed, dict) else None
    if not isinstance(entries, list):
        return None
    codex_entries = codex.get("models") if isinstance(codex, dict) else None
    details = {
        entry.get("slug"): entry
        for entry in (codex_entries if isinstance(codex_entries, list) else [])
        if isinstance(entry, dict)
    }
    models: dict[str, Model] = {}
    uncensored: list[str] = []
    standard: list[str] = []
    for entry in entries:
        model_id = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        model_id = model_id.strip()
        detail = details.get(model_id)
        efforts = entry.get("reasoning_efforts")
        modalities = detail.get("input_modalities") if detail else None
        models[model_id] = Model(
            id=model_id,
            context=_positive(entry.get("context_length")),
            efforts=tuple(str(level) for level in efforts) if isinstance(efforts, list) else None,
            images=("image" in modalities) if isinstance(modalities, list) else None,
        )
        # Skip hidden models and the cyber model in the picker.
        if (detail and detail.get("visibility") == "hide") or model_id.endswith("-cyber"):
            continue
        (uncensored if model_id.endswith("-uncensored") else standard).append(model_id)
    if not models:
        return None
    return ModelList(models=models, listed=tuple(uncensored + standard), loaded=time.monotonic())


def _capabilities_of(model: Model) -> dict[str, Any]:
    capabilities: dict[str, Any] = {"supports_tools": True}
    if model.images is not None:
        capabilities["supports_vision"] = model.images
    if model.efforts is not None:
        capabilities["supports_reasoning"] = bool(model.efforts)
    if model.context:
        capabilities["context_window"] = model.context
    return capabilities


def _load(base_url: str | None, key: str, timeout: float) -> ModelList | None:
    root = _root(base_url)
    try:
        listed = _get(root + "/v1/models", key, timeout)
    except Exception as error:
        logger.debug("silkcompute: model list failed: %s", error)
        return None
    try:
        codex = _get(root + "/codex/models", key, timeout)
    except Exception as error:
        # Keep using /v1/models without image support or visibility flags.
        logger.debug("silkcompute: model details failed: %s", error)
        codex = None
    model_list = parse_models(listed, codex)
    if model_list is None:
        return None
    capabilities = {model.id: _capabilities_of(model) for model in model_list.models.values()}
    with _lock:
        _model_lists[root] = model_list
        _capabilities.update(capabilities)
        for model_id in [model_id for model_id in _capabilities if model_id not in capabilities]:
            del _capabilities[model_id]
    return model_list


def _cached(base_url: str | None = None) -> ModelList | None:
    """Return the cached model list without blocking. Start a background refresh if it is missing or stale."""
    root = _root(base_url)
    with _lock:
        model_list = _model_lists.get(root)
    if model_list is None or time.monotonic() - model_list.loaded > REFRESH_AFTER:
        _load_in_background(root)
    return model_list


def _load_in_background(root: str) -> None:
    now = time.monotonic()
    with _lock:
        if root in _loading or (root in _attempts and now - _attempts[root] < RETRY_AFTER):
            return
        _attempts[root] = now
        _loading.add(root)

    def load(key: str) -> None:
        try:
            _load(root, key, 8.0)
        finally:
            with _lock:
                _loading.discard(root)

    key = _secret(KEY_ENV)
    if not key:
        with _lock:
            _loading.discard(root)
        return
    try:
        # Copy contextvars so the background thread runs in the same agent secret scope.
        thread = threading.Thread(
            target=contextvars.copy_context().run, args=(load, key), name="silkcompute-models", daemon=True
        )
        thread.start()
    except Exception as error:
        logger.debug("silkcompute: model list refresh did not start: %s", error)
        with _lock:
            _loading.discard(root)


def _cached_or_load(base_url: str | None, api_key: str | None = None) -> ModelList | None:
    """Return the cached model list, or fetch it now during startup and setup."""
    with _lock:
        loaded = _root(base_url) in _model_lists
    if loaded:
        return _cached(base_url)
    key = (api_key or _secret(KEY_ENV)).strip()
    return _load(base_url, key, 8.0) if key else None


def _model(model_id: Any, base_url: str | None = None) -> Model | None:
    model_list = _cached(base_url)
    return model_list.models.get(str(model_id or "").strip()) if model_list else None


def _setup_efforts(model_id: str) -> tuple[str, ...] | None:
    """Return the reasoning levels to offer in ``hermes model``, or an empty tuple if the model has none."""
    model_list = _cached_or_load(None)
    model = model_list.models.get(model_id) if model_list else None
    return model.efforts if model else None


def _dollars(amount: float) -> str:
    return f"-${-amount:,.2f}" if amount < 0 else f"${amount:,.2f}"


def _time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


class SilkComputeProfile(ProviderProfile):
    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0
    ) -> list[str] | None:
        key = (api_key or _secret(KEY_ENV)).strip()
        if not key:
            return None
        model_list = _load(base_url, key, timeout)
        return list(model_list.listed) or None if model_list else None

    def invalidate_catalog_cache(self) -> None:
        with _lock:
            _model_lists.clear()
            _attempts.clear()

    def live_context_length(self, model: str, *, api_key: str = "", base_url: str = "") -> int | None:
        model_list = _cached_or_load(base_url, api_key)
        found = model_list.models.get(model) if model_list else None
        return found.context if found else None

    def get_model_context_length(self, model: str) -> int | None:
        found = _model(model)
        return found.context if found else None

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, **context: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        model = _model(context.get("model"), context.get("base_url"))
        if not isinstance(reasoning_config, dict) or (model is not None and model.efforts == ()):
            # Leave reasoning_effort unset so the API applies the model's default level.
            return {}, {}
        if reasoning_config.get("enabled") is False:
            return {}, {"reasoning_effort": "none"}
        # Pass the requested level through because the API maps Hermes levels such as medium and xhigh.
        effort = str(reasoning_config.get("effort") or "").strip().lower()
        return ({}, {"reasoning_effort": effort}) if effort else ({}, {})

    def default_vision_model(self) -> str | None:
        model_list = _cached()
        if model_list is None:
            return None
        return next((model_id for model_id in model_list.listed if model_list.models[model_id].images), None)

    def fetch_account_usage(self, *, base_url: str | None = None, api_key: str | None = None) -> Any:
        from agent.account_usage import AccountUsageSnapshot

        key = (api_key or _secret(KEY_ENV)).strip()
        if not key:
            return None
        data = _get(_root(base_url) + "/v1/balance", key, 5.0)
        if not isinstance(data, dict):
            return None
        details = []
        balance = data.get("balance")
        if isinstance(balance, (int, float)):
            details.append(f"Credit: {_dollars(balance)}")
        # Show the plan as a text line because Hermes usage windows need a percentage used,
        # and /v1/balance reports only the remaining amount.
        plan = data.get("plan")
        if isinstance(plan, dict) and isinstance(plan.get("remaining"), (int, float)):
            resets = _time(plan.get("resets_at"))
            until = f", renews {resets:%Y-%m-%d %H:%M} UTC" if resets else ""
            details.append(f"Plan: {_dollars(plan['remaining'])} left{until}")
        return AccountUsageSnapshot(
            provider=self.name,
            source="silkcompute_balance",
            fetched_at=datetime.now(timezone.utc),
            title="Silk Compute account",
            details=tuple(details),
        )


register_provider(
    SilkComputeProfile(
        name="silkcompute",
        aliases=("silk", "silk-compute"),
        display_name="Silk Compute",
        description="Uncensored models from Silk Compute",
        signup_url="https://platform.silkcompute.com/api-keys",
        env_vars=(KEY_ENV, BASE_URL_ENV),
        base_url=BASE_URL,
        api_mode="chat_completions",
        auth_type="api_key",
        # Keep fallback_models empty so retired models never stay in the picker.
        fallback_models=(),
        model_capabilities=_capabilities,
        setup_reasoning_efforts=_setup_efforts,
    )
)
