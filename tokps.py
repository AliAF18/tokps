#!/usr/bin/env python3
"""tokps - measure how fast an LLM actually streams.

tokps talks to Ollama's native API, any OpenAI-compatible server, or the
Anthropic API, consumes the stream itself, and reports:

* time to first token (TTFT)
* output tokens per second
* prompt/output token counts
* total wall time

It uses only the Python standard library and never stores your API keys.
"""

from __future__ import annotations

import argparse
import errno
import http.client
import json
import math
import os
import shutil
import socket
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, TextIO, Tuple

__version__ = "0.1.0"

DEFAULT_PROMPT = "Write a short paragraph about why the sea is salty."
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OPENAI_BASE = "http://localhost:11434/v1"
DEFAULT_ANTHROPIC_BASE = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"


class TokpsError(Exception):
    """An error that should be shown to the user without a traceback."""


@dataclass
class Config:
    provider: str
    model: str
    prompt: str
    max_tokens: int
    temperature: float
    base_url: str
    api_key: Optional[str]
    timeout: float
    show_output: bool = False
    quiet: bool = False
    json_output: bool = False
    runs: int = 1


@dataclass
class RunResult:
    provider: str
    model: str
    ttft_ms: Optional[float]
    output_tokens: Optional[int]
    prompt_tokens: Optional[int]
    token_source: str
    generation_seconds: float
    output_tok_s: Optional[float]
    server_tok_s: Optional[float]
    wall_seconds: float
    text: str = ""

    def as_dict(self, include_text: bool) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "provider": self.provider,
            "model": self.model,
            "ttft_ms": _round_opt(self.ttft_ms, 2),
            "output_tokens": self.output_tokens,
            "prompt_tokens": self.prompt_tokens,
            "token_source": self.token_source,
            "generation_seconds": _round_opt(self.generation_seconds, 3),
            "output_tok_s": _round_opt(self.output_tok_s, 3),
            "server_tok_s": _round_opt(self.server_tok_s, 3),
            "wall_seconds": _round_opt(self.wall_seconds, 3),
        }
        if include_text:
            data["text"] = self.text
        return data


def _round_opt(value: Optional[float], digits: int) -> Optional[float]:
    return None if value is None else round(value, digits)


def _stream_is_tty(stream: TextIO) -> bool:
    try:
        return bool(stream.isatty())
    except Exception:
        return False


def _normalize_base(value: Optional[str], default: str, scheme: str) -> str:
    raw = (value or default or "").strip()
    if not raw:
        raise TokpsError("base URL is empty")
    if "://" not in raw:
        raw = scheme + "://" + raw
    return raw.rstrip("/")


def _join_url(base: str, path: str) -> str:
    return base.rstrip("/") + path


def _base_headers(accept: str) -> Dict[str, str]:
    return {
        "Content-Type": "application/json",
        "Accept": accept,
        "User-Agent": f"tokps/{__version__}",
    }


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _positive_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive number") from exc
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive number")
    return number


def _finite_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a number") from exc
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("expected a finite number")
    return number


def _request(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: float):
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    return urllib.request.urlopen(request, timeout=timeout)


def _http_error_body(exc: urllib.error.HTTPError) -> str:
    body = ""
    try:
        raw = exc.read(800)
        body = raw.decode("utf-8", "replace").strip()
    except Exception:
        pass
    finally:
        try:
            exc.close()
        except Exception:
            pass
    body = " ".join(body.split())
    if len(body) > 300:
        body = body[:297] + "..."
    return body


def _http_error(exc: urllib.error.HTTPError, provider: str) -> TokpsError:
    message = f"{provider} API returned HTTP {exc.code}"
    body = _http_error_body(exc)
    if body:
        message += f": {body}"
    return TokpsError(message)


def _url_error(url: str, exc: urllib.error.URLError) -> TokpsError:
    reason = getattr(exc, "reason", exc)
    text = str(reason)
    lowered = text.lower()
    error_number = getattr(reason, "errno", None)
    win_error = getattr(reason, "winerror", None)
    refused = (
        error_number == getattr(errno, "ECONNREFUSED", None)
        or win_error == 10061
        or "refused" in lowered
        or "10061" in text
    )
    if refused:
        return TokpsError(
            f"could not connect to {url}: connection refused. Is the server running?"
        )
    timed_out = (
        isinstance(reason, socket.timeout)
        or error_number == getattr(errno, "ETIMEDOUT", None)
        or win_error == 10060
        or "timed out" in lowered
    )
    if timed_out:
        return TokpsError(f"request to {url} timed out")
    return TokpsError(f"could not reach {url}: {text}")


def _open_checked(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout: float,
    provider: str,
):
    try:
        return _request(url, payload, headers, timeout)
    except urllib.error.HTTPError as exc:
        raise _http_error(exc, provider) from exc
    except urllib.error.URLError as exc:
        raise _url_error(url, exc) from exc
    except (TimeoutError, socket.timeout) as exc:
        raise TokpsError(f"request to {url} timed out after {timeout:g}s") from exc


def _open_openai(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout: float,
):
    """Open an OpenAI-compatible stream, retrying once without stream_options.

    Some servers reject the include_usage extension with 400/422. In that case
    the stream is re-requested without it and token counts fall back to the
    chunk estimate.
    """
    try:
        return _request(url, payload, headers, timeout)
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 422) and "stream_options" in payload:
            try:
                exc.close()
            except Exception:
                pass
            fallback = dict(payload)
            fallback.pop("stream_options", None)
            try:
                return _request(url, fallback, headers, timeout)
            except urllib.error.HTTPError as retry_exc:
                raise _http_error(retry_exc, "openai") from retry_exc
            except urllib.error.URLError as retry_exc:
                raise _url_error(url, retry_exc) from retry_exc
            except (TimeoutError, socket.timeout) as retry_exc:
                raise TokpsError(
                    f"request to {url} timed out after {timeout:g}s"
                ) from retry_exc
        raise _http_error(exc, "openai") from exc
    except urllib.error.URLError as exc:
        raise _url_error(url, exc) from exc
    except (TimeoutError, socket.timeout) as exc:
        raise TokpsError(f"request to {url} timed out after {timeout:g}s") from exc


def _iter_lines(response, provider: str):
    try:
        for line in response:
            yield line
    except (TimeoutError, socket.timeout) as exc:
        raise TokpsError(f"{provider} stream timed out") from exc
    except http.client.HTTPException as exc:
        raise TokpsError(f"{provider} stream was interrupted: {exc}") from exc
    except OSError as exc:
        raise TokpsError(f"{provider} stream failed: {exc}") from exc


def _iter_sse(response, provider: str):
    for raw_line in _iter_lines(response, provider):
        line = raw_line.decode("utf-8", "replace").rstrip("\r\n")
        if not line or line.startswith(":"):
            continue
        if line.startswith("data:"):
            data = line[5:].strip()
            if data:
                yield data


def _make_result(
    cfg: Config,
    start: float,
    end: float,
    first_token_at: Optional[float],
    parts: Sequence[str],
    output_tokens: Optional[int],
    prompt_tokens: Optional[int],
    token_source: str,
    server_tok_s: Optional[float] = None,
) -> RunResult:
    generation_seconds = 0.0
    ttft_ms: Optional[float] = None
    if first_token_at is not None:
        ttft_ms = max(0.0, (first_token_at - start) * 1000.0)
        generation_seconds = max(0.0, end - first_token_at)
    output_tok_s: Optional[float] = None
    if output_tokens and generation_seconds > 0:
        output_tok_s = output_tokens / generation_seconds
    return RunResult(
        provider=cfg.provider,
        model=cfg.model,
        ttft_ms=ttft_ms,
        output_tokens=output_tokens,
        prompt_tokens=prompt_tokens,
        token_source=token_source,
        generation_seconds=generation_seconds,
        output_tok_s=output_tok_s,
        server_tok_s=server_tok_s,
        wall_seconds=max(0.0, end - start),
        text="".join(parts),
    )


def _count_source(approx: int, exact: Optional[int]) -> Tuple[Optional[int], str]:
    if isinstance(exact, int):
        return exact, "exact"
    if approx:
        return approx, "estimated"
    return None, "none"


class LiveMeter:
    """A tiny carriage-return status meter for stderr."""

    def __init__(self, enabled: bool, prefix: str = "", stream: Optional[TextIO] = None):
        self.stream = stream if stream is not None else sys.stderr
        self.enabled = bool(enabled) and _stream_is_tty(self.stream)
        self.prefix = prefix
        self.started = time.perf_counter()
        self.first_token_at: Optional[float] = None
        self.tokens = 0
        self.last_draw = 0.0
        self.drew = False
        self.last_len = 0
        try:
            self.width = shutil.get_terminal_size((80, 24)).columns
        except Exception:
            self.width = 80

    def start(self) -> None:
        if self.enabled:
            self._draw(self.started)

    def token(self, count: int = 1, now: Optional[float] = None) -> None:
        now = time.perf_counter() if now is None else now
        self.tokens += count
        if self.first_token_at is None:
            self.first_token_at = now
        if self.enabled and now - self.last_draw >= 0.1:
            self._draw(now)

    def _draw(self, now: float) -> None:
        if not self.enabled:
            return
        if self.first_token_at is None:
            elapsed_ms = 1000.0 * max(0.0, now - self.started)
            text = f"{self.prefix}waiting for first token | {elapsed_ms:.0f} ms"
        else:
            elapsed = max(now - self.first_token_at, 1e-9)
            rate = self.tokens / elapsed
            ttft_ms = 1000.0 * (self.first_token_at - self.started)
            text = (
                f"{self.prefix}streaming | ~{self.tokens} tok | "
                f"~{rate:,.1f} tok/s | ttft {ttft_ms:.0f} ms"
            )
        text = text[: max(10, self.width - 1)]
        padding = " " * max(0, self.last_len - len(text))
        try:
            self.stream.write("\r" + text + padding)
            self.stream.flush()
            self.drew = True
            self.last_len = len(text)
        except Exception:
            self.enabled = False
        self.last_draw = now

    def close(self) -> None:
        if self.enabled and self.drew:
            try:
                self.stream.write("\r" + " " * self.last_len + "\r")
                self.stream.flush()
            except Exception:
                pass
        self.drew = False
        self.last_len = 0


def run_ollama(cfg: Config, meter: LiveMeter) -> RunResult:
    base = _normalize_base(cfg.base_url, DEFAULT_OLLAMA_HOST, "http")
    url = _join_url(base, "/api/generate")
    payload = {
        "model": cfg.model,
        "prompt": cfg.prompt,
        "stream": True,
        "options": {
            "temperature": cfg.temperature,
            "num_predict": cfg.max_tokens,
        },
    }
    headers = _base_headers("application/x-ndjson")

    start = time.perf_counter()
    response = _open_checked(url, payload, headers, cfg.timeout, "ollama")
    parts: List[str] = []
    approx = 0
    first_token_at: Optional[float] = None
    final: Optional[Dict[str, Any]] = None

    try:
        with response:
            for raw_line in _iter_lines(response, "ollama"):
                now = time.perf_counter()
                line = raw_line.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise TokpsError(
                        f"ollama returned invalid JSON: {line[:160]}"
                    ) from exc
                if not isinstance(event, dict):
                    continue
                if event.get("error"):
                    raise TokpsError(f"ollama error: {event['error']}")
                chunk = event.get("response")
                if isinstance(chunk, str) and chunk:
                    if first_token_at is None:
                        first_token_at = now
                    parts.append(chunk)
                    approx += 1
                    meter.token(now=now)
                if event.get("done"):
                    final = event
                    break
    except TokpsError:
        raise
    end = time.perf_counter()

    exact_output: Optional[int] = None
    prompt_tokens: Optional[int] = None
    server_tok_s: Optional[float] = None
    if final:
        value = final.get("eval_count")
        if isinstance(value, int):
            exact_output = value
        value = final.get("prompt_eval_count")
        if isinstance(value, int):
            prompt_tokens = value
        duration_ns = final.get("eval_duration")
        if isinstance(exact_output, int) and isinstance(duration_ns, (int, float)):
            seconds = float(duration_ns) / 1_000_000_000.0
            if seconds > 0:
                server_tok_s = exact_output / seconds

    output_tokens, token_source = _count_source(approx, exact_output)
    return _make_result(
        cfg,
        start,
        end,
        first_token_at,
        parts,
        output_tokens,
        prompt_tokens,
        token_source,
        server_tok_s,
    )


def _openai_endpoint(base: str) -> str:
    base = base.rstrip("/")
    parsed = urllib.parse.urlsplit(base)
    if not parsed.path or parsed.path == "/":
        base += "/v1"
    return base + "/chat/completions"


def run_openai(cfg: Config, meter: LiveMeter) -> RunResult:
    base = _normalize_base(cfg.base_url, DEFAULT_OPENAI_BASE, "http")
    url = _openai_endpoint(base)
    payload: Dict[str, Any] = {
        "model": cfg.model,
        "messages": [{"role": "user", "content": cfg.prompt}],
        "max_tokens": cfg.max_tokens,
        "temperature": cfg.temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = _base_headers("text/event-stream")
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    start = time.perf_counter()
    response = _open_openai(url, payload, headers, cfg.timeout)
    parts: List[str] = []
    approx = 0
    first_token_at: Optional[float] = None
    usage: Optional[Dict[str, Any]] = None

    try:
        with response:
            for data in _iter_sse(response, "openai"):
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise TokpsError(
                        f"openai API returned a non-JSON stream event: {data[:160]}"
                    ) from exc
                if not isinstance(event, dict):
                    continue
                error = event.get("error")
                if error:
                    message = error.get("message") if isinstance(error, dict) else error
                    raise TokpsError(f"openai API error: {message}")
                if isinstance(event.get("usage"), dict):
                    usage = event["usage"]
                for choice in event.get("choices") or []:
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("delta")
                    if not isinstance(delta, dict):
                        continue
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        now = time.perf_counter()
                        if first_token_at is None:
                            first_token_at = now
                        parts.append(content)
                        approx += 1
                        meter.token(now=now)
    except TokpsError:
        raise
    end = time.perf_counter()

    exact_output: Optional[int] = None
    prompt_tokens: Optional[int] = None
    if usage:
        value = usage.get("completion_tokens")
        if isinstance(value, int):
            exact_output = value
        value = usage.get("prompt_tokens")
        if isinstance(value, int):
            prompt_tokens = value

    output_tokens, token_source = _count_source(approx, exact_output)
    return _make_result(
        cfg,
        start,
        end,
        first_token_at,
        parts,
        output_tokens,
        prompt_tokens,
        token_source,
    )


def run_anthropic(cfg: Config, meter: LiveMeter) -> RunResult:
    if not cfg.api_key:
        raise TokpsError(
            "anthropic API key missing: pass --api-key or set ANTHROPIC_API_KEY"
        )
    base = _normalize_base(cfg.base_url, DEFAULT_ANTHROPIC_BASE, "https")
    url = _join_url(base, "/v1/messages")
    payload: Dict[str, Any] = {
        "model": cfg.model,
        "max_tokens": cfg.max_tokens,
        "messages": [{"role": "user", "content": cfg.prompt}],
        "temperature": cfg.temperature,
        "stream": True,
    }
    headers = _base_headers("text/event-stream")
    headers["x-api-key"] = cfg.api_key
    headers["anthropic-version"] = ANTHROPIC_VERSION

    start = time.perf_counter()
    response = _open_checked(url, payload, headers, cfg.timeout, "anthropic")
    parts: List[str] = []
    approx = 0
    first_token_at: Optional[float] = None
    prompt_tokens: Optional[int] = None
    final_output_tokens: Optional[int] = None

    try:
        with response:
            for data in _iter_sse(response, "anthropic"):
                try:
                    event = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise TokpsError(
                        f"anthropic API returned a non-JSON stream event: {data[:160]}"
                    ) from exc
                if not isinstance(event, dict):
                    continue
                event_type = event.get("type")
                if event_type == "error":
                    error = event.get("error") or {}
                    message = error.get("message") if isinstance(error, dict) else error
                    raise TokpsError(f"anthropic API error: {message}")
                if event_type == "message_start":
                    message = event.get("message") or {}
                    usage = message.get("usage") or {}
                    value = usage.get("input_tokens")
                    if isinstance(value, int):
                        prompt_tokens = value
                elif event_type == "content_block_delta":
                    delta = event.get("delta") or {}
                    if delta.get("type") == "text_delta":
                        text = delta.get("text")
                        if isinstance(text, str) and text:
                            now = time.perf_counter()
                            if first_token_at is None:
                                first_token_at = now
                            parts.append(text)
                            approx += 1
                            meter.token(now=now)
                elif event_type == "message_delta":
                    usage = event.get("usage") or {}
                    value = usage.get("output_tokens")
                    if isinstance(value, int):
                        final_output_tokens = value
                elif event_type == "message_stop":
                    break
    except TokpsError:
        raise
    end = time.perf_counter()

    output_tokens, token_source = _count_source(approx, final_output_tokens)
    return _make_result(
        cfg,
        start,
        end,
        first_token_at,
        parts,
        output_tokens,
        prompt_tokens,
        token_source,
    )


PROVIDERS = {
    "ollama": run_ollama,
    "openai": run_openai,
    "anthropic": run_anthropic,
}


def _stats(values: Sequence[Optional[float]]) -> Optional[Dict[str, float]]:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return None
    return {
        "mean": round(statistics.mean(clean), 2),
        "median": round(statistics.median(clean), 2),
        "min": round(min(clean), 2),
        "max": round(max(clean), 2),
    }


def _fmt_int(value: Optional[int]) -> str:
    return "-" if value is None else str(value)


def _fmt_ms(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.0f} ms"


def _fmt_ms_short(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.0f}ms"


def _fmt_rate(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:,.1f} tok/s"


def _fmt_rate_short(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:,.1f}"


def _fmt_stats(stats: Optional[Dict[str, float]]) -> str:
    if not stats:
        return "-"
    return (
        f"mean {stats['mean']:.2f} | median {stats['median']:.2f} | "
        f"min {stats['min']:.2f} | max {stats['max']:.2f}"
    )


def _format_single(result: RunResult) -> List[str]:
    source = f" ({result.token_source})" if result.output_tokens is not None else ""
    lines = [
        f"prompt tokens        {_fmt_int(result.prompt_tokens)}",
        f"output tokens        {_fmt_int(result.output_tokens)}{source}",
        f"time to first token  {_fmt_ms(result.ttft_ms)}",
        f"generation           {result.generation_seconds:.2f} s",
        f"throughput           {_fmt_rate(result.output_tok_s)}",
    ]
    if result.server_tok_s is not None:
        lines.append(f"server throughput    {_fmt_rate(result.server_tok_s)} (ollama eval)")
    lines.append(f"wall time            {result.wall_seconds:.2f} s")
    return lines


def _format_report(cfg: Config, results: Sequence[RunResult]) -> str:
    lines = [f"tokps | {cfg.provider} | {cfg.model}", "-" * 62]
    if len(results) == 1:
        lines.extend(_format_single(results[0]))
        return "\n".join(lines)

    show_server = any(result.server_tok_s is not None for result in results)
    header = (
        f"{'run':>3}  {'tokens':>10}  {'source':<9}  {'ttft':>7}  "
        f"{'tok/s':>7}  {'wall':>7}"
    )
    if show_server:
        header += f"  {'srv tok/s':>9}"
    lines.append(header)
    for index, result in enumerate(results, 1):
        row = (
            f"{index:>3}  {_fmt_int(result.output_tokens):>10}  "
            f"{result.token_source:<9}  {_fmt_ms_short(result.ttft_ms):>7}  "
            f"{_fmt_rate_short(result.output_tok_s):>7}  "
            f"{result.wall_seconds:>6.2f}s"
        )
        if show_server:
            row += f"  {_fmt_rate_short(result.server_tok_s):>9}"
        lines.append(row)
    lines.append("-" * 62)
    lines.append(
        f"{'throughput tok/s':<24} "
        f"{_fmt_stats(_stats([r.output_tok_s for r in results]))}"
    )
    lines.append(
        f"{'time to first token ms':<24} "
        f"{_fmt_stats(_stats([r.ttft_ms for r in results]))}"
    )
    if show_server:
        lines.append(
            f"{'server tok/s':<24} "
            f"{_fmt_stats(_stats([r.server_tok_s for r in results]))}"
        )
    lines.append(
        f"{'wall time s':<24} "
        f"{_fmt_stats(_stats([r.wall_seconds for r in results]))}"
    )
    return "\n".join(lines)


def _report_dict(cfg: Config, results: Sequence[RunResult]) -> Dict[str, Any]:
    return {
        "tool": "tokps",
        "version": __version__,
        "provider": cfg.provider,
        "model": cfg.model,
        "prompt": cfg.prompt,
        "settings": {
            "max_tokens": cfg.max_tokens,
            "temperature": cfg.temperature,
            "timeout_seconds": cfg.timeout,
            "runs": len(results),
        },
        "runs": [result.as_dict(cfg.show_output) for result in results],
        "summary": {
            "output_tok_s": _stats([r.output_tok_s for r in results]),
            "ttft_ms": _stats([r.ttft_ms for r in results]),
            "server_tok_s": _stats([r.server_tok_s for r in results]),
            "wall_seconds": _stats([r.wall_seconds for r in results]),
        },
    }


def _sanitize_terminal_text(text: str) -> str:
    """Keep unexpected model output from injecting terminal controls."""
    cleaned = []
    for char in text:
        code = ord(char)
        if char in "\n\t":
            cleaned.append(char)
        elif code < 32 or code == 127 or 0x80 <= code <= 0x9F:
            cleaned.append(" ")
        else:
            cleaned.append(char)
    return "".join(cleaned)


def _safe_print(stream: TextIO, text: str) -> None:
    try:
        stream.write(text)
        stream.flush()
    except UnicodeEncodeError:
        stream.write(text.encode("ascii", "backslashreplace").decode("ascii"))
        stream.flush()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tokps",
        description=(
            "Measure how fast an LLM streams: time to first token, output "
            "tokens/sec, and wall time."
        ),
        epilog=(
            "examples:\n"
            "  tokps ollama qwen3:4b\n"
            "  tokps ollama qwen3:4b --runs 3 --max-tokens 512\n"
            "  tokps openai qwen3:4b --base-url http://localhost:11434/v1\n"
            "  tokps anthropic claude-sonnet-5-5 --runs 3\n"
            "  tokps ollama qwen3:4b --json > bench.json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="provider", metavar="provider")
    subparsers.required = True

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "-p",
        "--prompt",
        default=DEFAULT_PROMPT,
        help="prompt to send (use '-' to read it from stdin)",
    )
    common.add_argument(
        "--max-tokens",
        type=_positive_int,
        default=256,
        metavar="N",
        help="maximum output tokens (default: 256)",
    )
    common.add_argument(
        "--temperature",
        type=_finite_float,
        default=0.7,
        metavar="T",
        help="sampling temperature (default: 0.7)",
    )
    common.add_argument(
        "--runs",
        type=_positive_int,
        default=1,
        metavar="N",
        help="number of benchmark runs (default: 1)",
    )
    common.add_argument(
        "--timeout",
        type=_positive_float,
        default=120.0,
        metavar="SEC",
        help="request timeout in seconds (default: 120)",
    )
    common.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="print one JSON object to stdout",
    )
    common.add_argument(
        "--quiet", action="store_true", help="disable the live counter on stderr"
    )
    common.add_argument(
        "--show-output",
        action="store_true",
        help="also print the generated text (to stderr, or in JSON)",
    )

    ollama = subparsers.add_parser(
        "ollama",
        parents=[common],
        help="Ollama's native API",
        description="Benchmark a model served by Ollama.",
    )
    ollama.add_argument(
        "model",
        nargs="?",
        default="qwen3:4b",
        help="model name (default: qwen3:4b)",
    )
    ollama.add_argument(
        "--host",
        default=None,
        metavar="URL",
        help=f"Ollama host (default: $OLLAMA_HOST or {DEFAULT_OLLAMA_HOST})",
    )

    openai = subparsers.add_parser(
        "openai",
        parents=[common],
        help="OpenAI-compatible chat completions",
        description=(
            "Benchmark any OpenAI-compatible /chat/completions endpoint "
            "(Ollama, LM Studio, llama.cpp, vLLM, OpenAI, ...)."
        ),
    )
    openai.add_argument("model", help="model name")
    openai.add_argument(
        "--base-url",
        default=None,
        metavar="URL",
        help=(
            "API base URL ending in /v1 (default: $OPENAI_BASE_URL or "
            f"{DEFAULT_OPENAI_BASE})"
        ),
    )
    openai.add_argument(
        "--api-key",
        default=None,
        help="API key (default: $OPENAI_API_KEY; optional for local servers)",
    )

    anthropic = subparsers.add_parser(
        "anthropic",
        parents=[common],
        help="Anthropic Messages API",
        description="Benchmark the Anthropic Messages API.",
    )
    anthropic.add_argument("model", help="model name, e.g. claude-sonnet-5-5")
    anthropic.add_argument(
        "--base-url",
        default=None,
        metavar="URL",
        help=(
            "API base URL (default: $ANTHROPIC_BASE_URL or "
            f"{DEFAULT_ANTHROPIC_BASE})"
        ),
    )
    anthropic.add_argument(
        "--api-key",
        default=None,
        help="API key (default: $ANTHROPIC_API_KEY)",
    )

    return parser


def _config_from_args(args: argparse.Namespace) -> Config:
    provider = args.provider
    model = (getattr(args, "model", "") or "").strip()
    if not model:
        raise TokpsError("a model name is required")

    prompt = args.prompt
    if prompt == "-":
        prompt = sys.stdin.read()
    prompt = prompt.strip()
    if not prompt:
        raise TokpsError("prompt is empty")

    api_key = getattr(args, "api_key", None)
    if provider == "ollama":
        base_url = _normalize_base(
            args.host or os.environ.get("OLLAMA_HOST"),
            DEFAULT_OLLAMA_HOST,
            "http",
        )
    elif provider == "openai":
        base_url = _normalize_base(
            args.base_url or os.environ.get("OPENAI_BASE_URL"),
            DEFAULT_OPENAI_BASE,
            "http",
        )
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
    else:
        base_url = _normalize_base(
            args.base_url or os.environ.get("ANTHROPIC_BASE_URL"),
            DEFAULT_ANTHROPIC_BASE,
            "https",
        )
        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise TokpsError(
                "anthropic API key missing: pass --api-key or set ANTHROPIC_API_KEY"
            )

    return Config(
        provider=provider,
        model=model,
        prompt=prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        base_url=base_url,
        api_key=api_key,
        timeout=args.timeout,
        show_output=args.show_output,
        quiet=args.quiet,
        json_output=args.json_output,
        runs=args.runs,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = _config_from_args(args)
        results: List[RunResult] = []
        for index in range(cfg.runs):
            prefix = f"run {index + 1}/{cfg.runs} | " if cfg.runs > 1 else ""
            meter = LiveMeter(
                enabled=not cfg.quiet and not cfg.json_output,
                prefix=prefix,
            )
            try:
                meter.start()
                result = PROVIDERS[cfg.provider](cfg, meter)
            finally:
                meter.close()
            results.append(result)
            if cfg.show_output and not cfg.json_output:
                text = _sanitize_terminal_text(result.text.rstrip())
                if text:
                    _safe_print(sys.stderr, text + "\n\n")

        if cfg.json_output:
            _safe_print(sys.stdout, json.dumps(_report_dict(cfg, results), indent=2) + "\n")
        else:
            _safe_print(sys.stdout, _format_report(cfg, results) + "\n")
        return 0
    except TokpsError as exc:
        message = _sanitize_terminal_text(str(exc))
        _safe_print(sys.stderr, f"tokps: error: {message}\n")
        return 1
    except KeyboardInterrupt:
        _safe_print(sys.stderr, "\ntokps: interrupted\n")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
