from __future__ import annotations

import contextlib
import errno
import io
import json
import pathlib
import sys
import threading
import time
import unittest
import unittest.mock
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tokps
from tokps import (
    Config,
    LiveMeter,
    TokpsError,
    main,
    run_anthropic,
    run_ollama,
    run_openai,
)


def _start_stream(handler: BaseHTTPRequestHandler, content_type: str) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.close_connection = True


def _send_ndjson(handler: BaseHTTPRequestHandler, items: List[Dict[str, Any]]) -> None:
    _start_stream(handler, "application/x-ndjson")
    for item in items:
        handler.wfile.write((json.dumps(item) + "\n").encode("utf-8"))
        handler.wfile.flush()
        time.sleep(0.02)


def _send_sse(handler: BaseHTTPRequestHandler, events: List[str]) -> None:
    _start_stream(handler, "text/event-stream; charset=utf-8")
    for event in events:
        handler.wfile.write(event.encode("utf-8"))
        handler.wfile.flush()
        time.sleep(0.02)


def _send_json(handler: BaseHTTPRequestHandler, status: int, body: Any) -> None:
    data = json.dumps(body).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(data)))
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.close_connection = True
    handler.wfile.write(data)
    handler.wfile.flush()


def scenario_ollama(handler: BaseHTTPRequestHandler, payload: Dict[str, Any]) -> None:
    _send_ndjson(
        handler,
        [
            {"model": "test-model", "response": "The ", "done": False},
            {"model": "test-model", "response": "sea ", "done": False},
            {"model": "test-model", "response": "is salty.", "done": False},
            {
                "model": "test-model",
                "response": "",
                "done": True,
                "eval_count": 5,
                "eval_duration": 2_000_000_000,
                "prompt_eval_count": 4,
                "prompt_eval_duration": 1_000_000_000,
            },
        ],
    )


def _openai_events(with_usage: bool) -> List[str]:
    events = []
    for text in ("Hello", " world"):
        chunk = {"choices": [{"index": 0, "delta": {"content": text}}]}
        events.append("data: " + json.dumps(chunk) + "\n\n")
    if with_usage:
        usage_chunk = {
            "choices": [],
            "usage": {
                "prompt_tokens": 9,
                "completion_tokens": 2,
                "total_tokens": 11,
            },
        }
        events.append("data: " + json.dumps(usage_chunk) + "\n\n")
    events.append("data: [DONE]\n\n")
    return events


def scenario_openai(handler: BaseHTTPRequestHandler, payload: Dict[str, Any]) -> None:
    _send_sse(handler, _openai_events(with_usage=True))


def scenario_openai_fallback(handler: BaseHTTPRequestHandler, payload: Dict[str, Any]) -> None:
    if payload.get("stream_options"):
        _send_json(
            handler,
            400,
            {"error": {"message": "unknown parameter: stream_options"}},
        )
        return
    _send_sse(handler, _openai_events(with_usage=False))


def scenario_anthropic(handler: BaseHTTPRequestHandler, payload: Dict[str, Any]) -> None:
    start = {
        "type": "message_start",
        "message": {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "test-model",
            "content": [],
            "usage": {"input_tokens": 6, "output_tokens": 1},
        },
    }
    events = [
        "event: message_start\ndata: " + json.dumps(start) + "\n\n",
        "event: content_block_delta\ndata: "
        + json.dumps(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "Hi"},
            }
        )
        + "\n\n",
        "event: content_block_delta\ndata: "
        + json.dumps(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": " there"},
            }
        )
        + "\n\n",
        "event: message_delta\ndata: "
        + json.dumps(
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 3},
            }
        )
        + "\n\n",
        "event: message_stop\ndata: " + json.dumps({"type": "message_stop"}) + "\n\n",
    ]
    _send_sse(handler, events)


def scenario_error(handler: BaseHTTPRequestHandler, payload: Dict[str, Any]) -> None:
    _send_json(handler, 500, {"error": "boom"})


class MockServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, scenario: Callable[[BaseHTTPRequestHandler, Dict[str, Any]], None]):
        super().__init__(("127.0.0.1", 0), MockHandler)
        self.scenario = scenario
        self.requests: List[Dict[str, Any]] = []

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


class MockHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            payload = {}
        self.server.requests.append(
            {
                "path": self.path,
                "payload": payload,
                "headers": {k.lower(): v for k, v in dict(self.headers).items()},
            }
        )
        try:
            self.server.scenario(self, payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format: str, *args: Any) -> None:
        pass


class ServerTestCase(unittest.TestCase):
    def start_server(self, scenario) -> MockServer:
        server = MockServer(scenario)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        return server


def make_config(provider: str, base_url: str, **overrides: Any) -> Config:
    options: Dict[str, Any] = {
        "provider": provider,
        "model": "test-model",
        "prompt": "Say something short.",
        "max_tokens": 16,
        "temperature": 0.0,
        "base_url": base_url,
        "api_key": "test-key" if provider == "anthropic" else None,
        "timeout": 5.0,
    }
    options.update(overrides)
    return Config(**options)


def quiet_meter() -> LiveMeter:
    return LiveMeter(False)


class OllamaTests(ServerTestCase):
    def test_exact_usage_and_server_throughput(self) -> None:
        server = self.start_server(scenario_ollama)
        result = run_ollama(make_config("ollama", server.url), quiet_meter())

        self.assertEqual(result.text, "The sea is salty.")
        self.assertEqual(result.output_tokens, 5)
        self.assertEqual(result.prompt_tokens, 4)
        self.assertEqual(result.token_source, "exact")
        self.assertAlmostEqual(result.server_tok_s or 0, 2.5)
        self.assertIsNotNone(result.ttft_ms)
        self.assertGreater(result.ttft_ms or 0, 0)
        self.assertGreater(result.output_tok_s or 0, 0)
        self.assertEqual(server.requests[0]["path"], "/api/generate")
        payload = server.requests[0]["payload"]
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["options"]["num_predict"], 16)


class OpenAITests(ServerTestCase):
    def test_exact_usage(self) -> None:
        server = self.start_server(scenario_openai)
        result = run_openai(
            make_config("openai", server.url + "/v1"), quiet_meter()
        )

        self.assertEqual(result.text, "Hello world")
        self.assertEqual(result.output_tokens, 2)
        self.assertEqual(result.prompt_tokens, 9)
        self.assertEqual(result.token_source, "exact")
        self.assertGreater(result.output_tok_s or 0, 0)
        self.assertEqual(server.requests[0]["path"], "/v1/chat/completions")
        payload = server.requests[0]["payload"]
        self.assertEqual(payload["stream_options"], {"include_usage": True})

    def test_retries_without_stream_options_and_estimates(self) -> None:
        server = self.start_server(scenario_openai_fallback)
        result = run_openai(
            make_config("openai", server.url + "/v1"), quiet_meter()
        )

        self.assertEqual(len(server.requests), 2)
        self.assertNotIn("stream_options", server.requests[1]["payload"])
        self.assertEqual(result.text, "Hello world")
        self.assertEqual(result.output_tokens, 2)
        self.assertEqual(result.token_source, "estimated")
        self.assertIsNone(result.prompt_tokens)


class AnthropicTests(ServerTestCase):
    def test_exact_usage(self) -> None:
        server = self.start_server(scenario_anthropic)
        result = run_anthropic(make_config("anthropic", server.url), quiet_meter())

        self.assertEqual(result.text, "Hi there")
        self.assertEqual(result.output_tokens, 3)
        self.assertEqual(result.prompt_tokens, 6)
        self.assertEqual(result.token_source, "exact")
        request = server.requests[0]
        self.assertEqual(request["path"], "/v1/messages")
        self.assertEqual(request["headers"].get("x-api-key"), "test-key")
        self.assertEqual(request["headers"].get("anthropic-version"), "2023-06-01")
        self.assertGreater(result.ttft_ms or 0, 0)


class ErrorTests(ServerTestCase):
    def test_http_error_is_readable(self) -> None:
        server = self.start_server(scenario_error)
        with self.assertRaises(TokpsError) as caught:
            run_ollama(make_config("ollama", server.url), quiet_meter())
        message = str(caught.exception)
        self.assertIn("HTTP 500", message)
        self.assertIn("boom", message)

    def test_anthropic_requires_api_key(self) -> None:
        cfg = make_config("anthropic", "http://127.0.0.1:1")
        cfg.api_key = None
        with self.assertRaises(TokpsError) as caught:
            run_anthropic(cfg, quiet_meter())
        self.assertIn("API key missing", str(caught.exception))


class CliTests(ServerTestCase):
    def test_json_output_is_clean_and_parseable(self) -> None:
        server = self.start_server(scenario_ollama)
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(
                [
                    "ollama",
                    "test-model",
                    "--host",
                    server.url,
                    "--prompt",
                    "Say something short.",
                    "--max-tokens",
                    "16",
                    "--json",
                ]
            )

        self.assertEqual(code, 0)
        self.assertEqual(stderr.getvalue(), "")
        data = json.loads(stdout.getvalue())
        self.assertEqual(data["tool"], "tokps")
        self.assertEqual(data["provider"], "ollama")
        self.assertEqual(data["model"], "test-model")
        self.assertEqual(len(data["runs"]), 1)
        run = data["runs"][0]
        self.assertEqual(run["output_tokens"], 5)
        self.assertEqual(run["token_source"], "exact")
        self.assertIn("output_tok_s", data["summary"])
        self.assertIn("ttft_ms", data["summary"])

    def test_multiple_runs_summary(self) -> None:
        server = self.start_server(scenario_ollama)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
            code = main(
                [
                    "ollama",
                    "test-model",
                    "--host",
                    server.url,
                    "--prompt",
                    "Say something short.",
                    "--runs",
                    "2",
                    "--json",
                ]
            )

        self.assertEqual(code, 0)
        data = json.loads(stdout.getvalue())
        self.assertEqual(len(data["runs"]), 2)
        self.assertEqual(len(server.requests), 2)
        summary = data["summary"]["output_tok_s"]
        self.assertLessEqual(summary["min"], summary["median"])
        self.assertLessEqual(summary["median"], summary["max"])

    def test_human_report_contains_metrics(self) -> None:
        server = self.start_server(scenario_ollama)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
            code = main(
                [
                    "ollama",
                    "test-model",
                    "--host",
                    server.url,
                    "--prompt",
                    "Say something short.",
                ]
            )

        self.assertEqual(code, 0)
        text = stdout.getvalue()
        self.assertIn("tokps | ollama | test-model", text)
        self.assertIn("output tokens        5 (exact)", text)
        self.assertIn("server throughput", text)
        self.assertIn("tok/s", text)


class HelperTests(unittest.TestCase):
    def test_sanitizes_terminal_control_sequences(self) -> None:
        cleaned = tokps._sanitize_terminal_text(
            "hello\x1b[31m red\r\nbye\t!"
        )
        self.assertNotIn("\x1b", cleaned)
        self.assertNotIn("\r", cleaned)
        self.assertIn("hello", cleaned)
        self.assertIn("\n", cleaned)
        self.assertIn("\t", cleaned)

    def test_url_error_detects_localized_windows_refusal(self) -> None:
        refused = urllib.error.URLError(
            ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")
        )
        message = str(tokps._url_error("http://example.test", refused)).lower()
        self.assertIn("connection refused", message)

        class LocalizedRefusal(Exception):
            errno = None
            winerror = 10061

        localized = urllib.error.URLError(
            LocalizedRefusal("Die Verbindung wurde abgelehnt")
        )
        message = str(tokps._url_error("http://example.test", localized)).lower()
        self.assertIn("connection refused", message)

    def test_stats(self) -> None:
        stats = tokps._stats([1.0, None, 3.0])
        self.assertEqual(
            stats, {"mean": 2.0, "median": 2.0, "min": 1.0, "max": 3.0}
        )
        self.assertIsNone(tokps._stats([None]))

    def test_openai_endpoint_adds_v1_only_when_needed(self) -> None:
        self.assertEqual(
            tokps._openai_endpoint("http://localhost:1234"),
            "http://localhost:1234/v1/chat/completions",
        )
        self.assertEqual(
            tokps._openai_endpoint("http://localhost:1234/v1"),
            "http://localhost:1234/v1/chat/completions",
        )
        self.assertEqual(
            tokps._openai_endpoint("http://localhost:1234/api/v1/"),
            "http://localhost:1234/api/v1/chat/completions",
        )

    def test_missing_anthropic_key_returns_clean_error(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        env = {"ANTHROPIC_API_KEY": ""}
        with unittest.mock.patch.dict("os.environ", env):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main(["anthropic", "claude-test", "--prompt", "hi"])
        self.assertEqual(code, 1)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("API key missing", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
