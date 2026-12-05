#!/usr/bin/env python3
"""Small HTTP prediction API for the trained CPU/memory perceptron."""

from __future__ import annotations

import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


MODEL_FILE = Path(os.environ.get("MODEL_FILE", Path(__file__).with_name("model_weights.json")))
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))


def load_model(path: Path) -> dict[str, Any] | None:
    """Load weights created by train.py; return None if no trained model exists."""
    try:
        model = json.loads(path.read_text(encoding="utf-8"))
        if len(model.get("weights", [])) != 2 or not isinstance(model.get("bias"), (int, float)):
            raise ValueError("model file must contain two weights and a bias")
        return model
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"Model unavailable: could not load {path}: {error}", flush=True)
        return None


class ModelHandler(BaseHTTPRequestHandler):
    model: dict[str, Any] | None = None

    def log_message(self, format_string: str, *args: object) -> None:
        # Keep request logs concise and visible through `docker logs` / kubectl logs.
        print(f"{self.address_string()} - {format_string % args}", flush=True)

    def send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/health":
            self.send_json(404, {"error": "not found"})
            return

        available = self.model is not None
        self.send_json(
            200 if available else 503,
            {"status": "ok" if available else "unavailable", "model_loaded": available},
        )

    def do_POST(self) -> None:
        if self.path != "/predict":
            self.send_json(404, {"error": "not found"})
            return

        if self.model is None:
            self.send_json(
                503,
                {"available": False, "message": "System doesn’t know what to do."},
            )
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0 or content_length > 4_096:
                raise ValueError("request body must be between 1 and 4096 bytes")

            request = json.loads(self.rfile.read(content_length))
            if not isinstance(request, dict):
                raise ValueError("JSON body must be an object")

            cpu = request.get("cpu")
            memory = request.get("memory")
            if isinstance(cpu, bool) or isinstance(memory, bool):
                raise ValueError("cpu and memory must be numeric values")
            cpu = float(cpu)
            memory = float(memory)
            if not math.isfinite(cpu) or not math.isfinite(memory):
                raise ValueError("cpu and memory must be finite numbers")
            if not 0.0 <= cpu <= 1.0 or not 0.0 <= memory <= 1.0:
                raise ValueError("cpu and memory must be between 0.0 and 1.0")
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self.send_json(400, {"error": str(error)})
            return

        weights = self.model["weights"]
        bias = self.model["bias"]
        score = cpu * weights[0] + memory * weights[1] + bias
        class_id = 1 if score >= self.model.get("threshold", 0.0) else 0
        label = self.model.get("labels", {}).get(str(class_id), str(class_id))

        self.send_json(
            200,
            {
                "available": True,
                "cpu": cpu,
                "memory": memory,
                "score": round(score, 6),
                "prediction": label,
                "reason": (
                    f"The score {score:.4f} met or exceeded the threshold."
                    if class_id == 1
                    else f"The score {score:.4f} was below the threshold."
                ),
            },
        )


def main() -> None:
    ModelHandler.model = load_model(MODEL_FILE)
    server = ThreadingHTTPServer((HOST, PORT), ModelHandler)
    print(f"Model API listening on {HOST}:{PORT}; model_loaded={ModelHandler.model is not None}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
