# tokps

[![ci](https://github.com/AliAF18/tokps/actions/workflows/ci.yml/badge.svg)](https://github.com/AliAF18/tokps/actions/workflows/ci.yml)

**tokps is a tiny, zero-dependency throughput meter for LLMs.** It consumes a streaming response itself and tells you the two numbers that decide whether a model feels fast: how long you wait for the first token, and how many tokens per second arrive after that.

It works with:

- **Ollama**'s native API
- any **OpenAI-compatible** `/chat/completions` server (Ollama, LM Studio, llama.cpp, vLLM, OpenAI, ...)
- **Anthropic**'s Messages API

No API keys are stored. No telemetry. No dependencies outside the Python standard library.

## Why

A benchmark that reports only total request time hides the shape of the wait. A model that takes 8 seconds because it spent 3 seconds thinking before its first token feels very different from one that streams 25 tokens per second from the start. `tokps` reads the raw stream and reports both:

- **TTFT** — time from sending the request to the first text token
- **output tok/s** — tokens divided by the time spent streaming them
- **wall time** — the full request including connection setup
- **server tok/s** — Ollama's own `eval_count / eval_duration`, when available

## Install

Requires Python 3.9+.

```powershell
pipx install git+https://github.com/AliAF18/tokps.git
```

Or clone and install it with pip:

```powershell
git clone https://github.com/AliAF18/tokps.git
cd tokps
py -m pip install .
```

You can also run the file directly without installing anything:

```powershell
py tokps.py --help
```

## Quick start

### Ollama

Start Ollama, then pick a model you already have:

```powershell
tokps ollama qwen3:4b
```

Run it three times with a longer output:

```powershell
tokps ollama qwen3:4b --runs 3 --max-tokens 512
```

Use a custom host (the `OLLAMA_HOST` environment variable also works):
> Ollama loads a model on the first request. A cold start can make TTFT look much
> larger than the steady-state number; run once to warm the model, then benchmark.


```powershell
tokps ollama qwen3:4b --host http://192.168.1.20:11434
```

### OpenAI-compatible servers

The `--base-url` is the root that already contains the API version, exactly like the OpenAI SDK. A server at `http://localhost:1234` serving `/v1` is:

```powershell
tokps openai qwen3:4b --base-url http://localhost:1234/v1
```

Ollama's OpenAI-compatible endpoint:

```powershell
tokps openai qwen3:4b --base-url http://localhost:11434/v1
```

Hosted OpenAI-compatible APIs:

```powershell
$env:OPENAI_API_KEY = "sk-..."
tokps openai gpt-4o-mini --base-url https://api.openai.com/v1
```

If a server rejects the `stream_options.include_usage` extension, `tokps` retries once without it and labels the token count as `estimated`.

### Anthropic

```powershell
$env:ANTHROPIC_API_KEY = "..."
tokps anthropic claude-sonnet-5-5 --runs 3 --max-tokens 300
```

## Sample output

```text
tokps | ollama | qwen3:4b
--------------------------------------------------------------
prompt tokens        24
output tokens        256 (exact)
time to first token  182 ms
generation           8.94 s
throughput           28.6 tok/s
server throughput    29.1 tok/s (ollama eval)
wall time            9.27 s
```

With `--runs 3` you also get a per-run table and summary statistics:

```text
run  tokens  source     ttft    tok/s     wall  srv tok/s
  1     256  exact     182ms    28.6    9.27s       29.1
  2     256  exact     179ms    28.9    9.20s       29.4
  3     255  exact     186ms    28.4    9.31s       28.9
--------------------------------------------------------------
throughput tok/s         mean 28.63 | median 28.60 | min 28.40 | max 28.90
time to first token ms   mean 182.33 | median 182.00 | min 179.00 | max 186.00
server tok/s             mean 29.13 | median 29.10 | min 28.90 | max 29.40
wall time s              mean 9.26 | median 9.27 | min 9.20 | max 9.31
```

Numbers in examples are illustrative; the actual values depend on your model, hardware, prompt, and server.

## JSON output

`--json` prints exactly one JSON object to stdout and nothing else, so it is safe to pipe into a file or another program. The live counter is disabled automatically.

```json
{
  "tool": "tokps",
  "version": "0.1.0",
  "provider": "ollama",
  "model": "qwen3:4b",
  "prompt": "Write a short paragraph about why the sea is salty.",
  "settings": {
    "max_tokens": 256,
    "temperature": 0.7,
    "timeout_seconds": 120.0,
    "runs": 1
  },
  "runs": [
    {
      "provider": "ollama",
      "model": "qwen3:4b",
      "ttft_ms": 182.0,
      "output_tokens": 256,
      "prompt_tokens": 24,
      "token_source": "exact",
      "generation_seconds": 8.94,
      "output_tok_s": 28.635,
      "server_tok_s": 29.1,
      "wall_seconds": 9.27
    }
  ],
  "summary": {
    "output_tok_s": {"mean": 28.64, "median": 28.64, "min": 28.64, "max": 28.64},
    "ttft_ms": {"mean": 182.0, "median": 182.0, "min": 182.0, "max": 182.0},
    "server_tok_s": {"mean": 29.1, "median": 29.1, "min": 29.1, "max": 29.1},
    "wall_seconds": {"mean": 9.27, "median": 9.27, "min": 9.27, "max": 9.27}
  }
}
```

`summary` uses mean, median, min, and max across all runs. A metric that no run could measure (for example TTFT when a provider returned no text) is `null`.

Add `--show-output` to include the generated text in JSON, or to print it to stderr in the human-readable report. JSON output stays clean either way.

## How the numbers are measured

| Metric | Definition |
| --- | --- |
| `ttft_ms` | Request sent → first streamed text token. Includes network and queueing, because that is what you actually feel. |
| `generation_seconds` | First text token → stream closed. |
| `output_tok_s` | Output tokens ÷ `generation_seconds`. This is the client-observed streaming rate. |
| `server_tok_s` | Ollama only: `eval_count ÷ eval_duration`. Measures pure model evaluation; it can differ from the client rate, especially on short runs, because client timing includes buffering and stream scheduling. |
| `wall_seconds` | Request sent → stream closed. Includes connection setup and the wait for the first token. |
| `token_source` | `exact` when the provider reported usage, `estimated` when tokps counted non-empty stream chunks, `none` when no output arrived. |

**Exact vs estimated tokens**

- **Ollama** reports `eval_count` and `prompt_eval_count` in its final NDJSON object.
- **Anthropic** reports `usage.input_tokens` at `message_start` and `usage.output_tokens` in `message_delta`.
- **OpenAI-compatible** servers report usage in the final SSE chunk when they support `stream_options: {"include_usage": true}`. If a server rejects that option, tokps retries without it and estimates output tokens by counting content-bearing chunks. That estimate is useful for comparisons but is not a tokenizer count.

Prompt tokens are shown as `-` when the server does not report them.

## Flags

| Flag | Applies to | Meaning |
| --- | --- | --- |
| `MODEL` | all | Model name. Ollama defaults to `qwen3:4b`. |
| `-p`, `--prompt` | all | Prompt to send. Use `-` to read it from stdin. |
| `--max-tokens N` | all | Maximum output tokens. Default: `256`. For Ollama this is `num_predict`. |
| `--temperature T` | all | Sampling temperature. Default: `0.7`. |
| `--runs N` | all | Number of runs, with summary statistics. Default: `1`. |
| `--timeout SEC` | all | Request timeout. Default: `120`. |
| `--json` | all | Emit one JSON object on stdout. |
| `--quiet` | all | Hide the live counter on stderr. |
| `--show-output` | all | Print the generated text (stderr, or inside JSON). |
| `--host URL` | ollama | Ollama host. Default: `$OLLAMA_HOST` or `http://localhost:11434`. |
| `--base-url URL` | openai, anthropic | API base URL. Defaults: `$OPENAI_BASE_URL` / `http://localhost:11434/v1`, or `$ANTHROPIC_BASE_URL` / `https://api.anthropic.com`. |
| `--api-key KEY` | openai, anthropic | Key override. Anthropic requires one. OpenAI-compatible local servers usually do not. |
| `--version` | all | Print the version. |

Environment variables: `OLLAMA_HOST`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY`.

## Development

The test suite spins up local HTTP servers that stream Ollama NDJSON, OpenAI SSE, and Anthropic SSE responses. It never calls a real model or needs an API key.

```powershell
python -m unittest discover -s tests -v
```

The GitHub Actions workflow runs the tests on Ubuntu and Windows with Python 3.9 and 3.12.

## License

MIT © 2026 AliAF
