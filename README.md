# Silk Compute for Hermes Agent

This plugin adds [Silk Compute](https://silkcompute.com) as a model provider in [Hermes Agent](https://github.com/NousResearch/hermes-agent). It loads the model list, context windows, image support, and reasoning levels from Silk Compute's API. New models appear in `hermes model` without a plugin update. Run `/usage` to see your credit balance.

## Install

```bash
hermes plugins install silkcompute
```

Create an API key at [platform.silkcompute.com/api-keys](https://platform.silkcompute.com/api-keys). Run `hermes model`, choose Silk Compute, and paste your key. Hermes saves it as `SILK_API_KEY` in its `.env` file.

You can also set `SILK_API_KEY` in your shell and start a chat:

```bash
export SILK_API_KEY=sk-...
hermes --provider silkcompute -m deepseek-v4.1-flash-1214-uncensored
```

Use `/model` to switch models. Use `/reasoning` to set the reasoning level to `none`, `low`, `high`, or `max`. Other Hermes levels map to the nearest supported level, so `medium` runs as `high` and `xhigh` runs as `max`. If you do not set a reasoning level, each model uses its default.

## What this plugin sends

This plugin registers a model provider. It adds no tools, hooks, commands, files, or shell commands, and it sends no telemetry.

Hermes sends your messages, images, tool definitions, and tool results to `https://api.silkcompute.com/v1`, or to the URL in `SILK_BASE_URL`, with your `SILK_API_KEY`.

The plugin uses the same key to read the model list from `GET /v1/models` and `GET /codex/models` when Hermes starts. It refreshes that list in the background at most once an hour. When you run `/usage`, the plugin reads your credit balance from `GET /v1/balance`.

## Test

`tests/test_live.py` tests the plugin inside Hermes against the live API and sends one short paid chat request:

```bash
SILK_API_KEY=sk-... /path/to/hermes-agent/.venv/bin/python -m pytest tests
```

## License

MIT
