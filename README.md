# pi-tritonai

A [pi](https://github.com/earendil-works/pi) extension that adds the **UCSD TritonAI** API (`https://tritonai-api.ucsd.edu/v1`, OpenAI compatible) as a model provider named `tritonai`.

> **Unofficial.** This project is not affiliated with or endorsed by UCSD or the TritonAI team.

## Install

```sh
pi install npm:pi-tritonai
```

## Set up your key

Create a TritonAI API key and export it before starting pi:

```sh
export TRITONAI_API_KEY=...
```

Then pick a model with `/model`, or from the command line:

```sh
pi --model tritonai/api-deepseek-4.1-flash
```

## Models

When pi starts, the extension reads the public model list (`GET /public/model_hub`, no key needed) and registers every model group that is self-hosted (`is_self_hosted`), has `mode: chat`, supports function calling and has a context of at least 32768 tokens. Context length, image input, reasoning support and prices come from that list. The output limit is capped at 32768 tokens. Entries with invalid data are skipped.

The public list also contains models that some keys cannot call. When `TRITONAI_API_KEY` is set, the extension asks the API which models your key can use (`GET /v1/models`) and registers only those. If that request fails, it registers every model and prints the reason.

### Thinking levels

pi offers only the levels that work on TritonAI:

| Models | Levels |
|---|---|
| `api-deepseek*` | `off`, `low`, `high`, `xhigh`, `max` |
| `*muse-glimmer*` | `low`, `medium`, `high`, `xhigh` |
| `api-glm*` | `low`, `high`, `max` |
| Aliases such as `api-heavy` and `api-default` | the efforts declared in the model list, currently `low`, `high`, `max` |
| Other reasoning models, such as `api-inkling-2-mini` | `minimal`, `low`, `medium`, `high` |
| `*-instant` | none, these models never think |

Only `api-deepseek*` can turn thinking off. The other reasoning models think on every request, including `api-heavy`, which is DeepSeek behind an alias. To run DeepSeek without thinking, use `api-deepseek-4.1-flash` with `off`.

### Custom base URL

Set `TRITONAI_BASE_URL` to override the chat API base URL, for example to route requests through a local OpenAI-compatible proxy (defaults to `https://tritonai-api.ucsd.edu/v1`; model discovery still uses the public model hub).

### Fallback

If the list cannot be fetched within 5 seconds, the extension prints the reason and falls back to a built-in list with two models: `api-deepseek-4.1-flash` and `api-glm-5.3-flash`.

Run `pi --list-models tritonai` to see what is registered.

## Costs

The costs pi shows are TritonAI's internal prices, taken from the model list (USD per million tokens). They are counted against your key's budget.

## Rate limits and budget

TritonAI applies rate limits and a spending budget to every API key. When you hit either one, requests fail until the window resets or the budget is raised. You can check your key's budget and spend at `GET https://tritonai-api.ucsd.edu/key/info` with your key as a bearer token.

## Development

Run `mise run check` for the type check and the unit tests. The tests mock the network and need no key.

## License

MIT
