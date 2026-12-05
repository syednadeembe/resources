#!/usr/bin/env python3
"""Web UI backend that sends simulated CPU/memory inputs to the model API."""

from __future__ import annotations

import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8080"))
MODEL_URL = os.environ.get("MODEL_URL", "http://model:8000").rstrip("/")
PAGE_FILE = Path(__file__).with_name("index.html")


class LoadGeneratorHandler(BaseHTTPRequestHandler):
    def log_message(self, format_string: str, *args: object) -> None:
        print(f"{self.address_string()} - {format_string % args}", flush=True)

    def send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            try:
                body = PAGE_FILE.read_bytes()
            except OSError as error:
                self.send_json(500, {"error": f"Could not read UI page: {error}"})
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/health":
            self.send_json(200, {"status": "ok", "service": "load-generator"})
            return

        self.send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/api/predict":
            self.send_json(404, {"error": "not found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0 or content_length > 4_096:
                raise ValueError("request body must be between 1 and 4096 bytes")

            payload = json.loads(self.rfile.read(content_length))
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")

            cpu = payload.get("cpu")
            memory = payload.get("memory")
            source = payload.get("source", "manual")
            if isinstance(cpu, bool) or isinstance(memory, bool):
                raise ValueError("cpu and memory must be numeric values")
            cpu = float(cpu)
            memory = float(memory)
            if not math.isfinite(cpu) or not math.isfinite(memory):
                raise ValueError("cpu and memory must be finite numbers")
            if not 0.0 <= cpu <= 1.0 or not 0.0 <= memory <= 1.0:
                raise ValueError("cpu and memory must be between 0.0 and 1.0")
            if not isinstance(source, str) or len(source) > 40:
                raise ValueError("source must be a short text label")
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self.send_json(400, {"error": str(error)})
            return

        # This is the visible evidence of the exact input the model receives.
        print(f"INPUT source={source} cpu={cpu:.2f} memory={memory:.2f}", flush=True)

        model_request = Request(
            f"{MODEL_URL}/predict",
            data=json.dumps({"cpu": cpu, "memory": memory}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(model_request, timeout=3) as response:
                model_result = json.loads(response.read())
            result = {
                "available": True,
                "cpu": cpu,
                "memory": memory,
                "prediction": model_result.get("prediction", "No prediction returned"),
                "score": model_result.get("score"),
                "reason": model_result.get("reason", ""),
            }
            print(f"MODEL prediction={result['prediction']} score={result['score']}", flush=True)
            self.send_json(200, result)
        except HTTPError as error:
            try:
                model_result = json.loads(error.read())
            except (json.JSONDecodeError, UnicodeDecodeError):
                model_result = {}

            if error.code == 503:
                self.send_json(
                    200,
                    {
                        "available": False,
                        "cpu": cpu,
                        "memory": memory,
                        "message": model_result.get(
                            "message", "System doesn’t know what to do."
                        ),
                    },
                )
                return

            self.send_json(
                200,
                {
                    "available": False,
                    "cpu": cpu,
                    "memory": memory,
                    "message": "System doesn’t know what to do.",
                    "detail": f"Model API returned HTTP {error.code}.",
                },
            )
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
            print(f"MODEL unavailable: {error}", flush=True)
            self.send_json(
                200,
                {
                    "available": False,
                    "cpu": cpu,
                    "memory": memory,
                    "message": "System doesn’t know what to do.",
                    "detail": "The Model container could not be reached.",
                },
            )


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), LoadGeneratorHandler)
    print(f"Load Generator listening on {HOST}:{PORT}; model_url={MODEL_URL}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
