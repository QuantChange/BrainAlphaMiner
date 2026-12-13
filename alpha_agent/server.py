from __future__ import annotations

import json
import os
import time
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from alpha_agent.brain.dashboard import build_brain_dashboard
from alpha_agent.brain.store import REGISTRY_PATH, load_registry
from alpha_agent.cli import _build_dashboard
from alpha_agent.config import PATHS
from alpha_agent.scheduler import MODES, MiningScheduler


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        server_address,
        handler_class,
        scheduler: MiningScheduler,
        dashboard_path: Path,
        brain_dashboard_path: Path | None = None,
    ):
        super().__init__(server_address, handler_class)
        self.scheduler = scheduler
        self.dashboard_path = dashboard_path
        self.brain_dashboard_path = brain_dashboard_path


class DashboardHandler(BaseHTTPRequestHandler):
    server: DashboardServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003 - stdlib signature
        return

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_dashboard(self, path: Path) -> None:
        if not path.exists():
            self._send_json(
                {"error": "dashboard.html not found", "expected": str(path)},
                status=HTTPStatus.NOT_FOUND,
            )
            return
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        if length > 1_000_000:
            raise ValueError("request body too large")
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object")
        return payload

    def do_GET(self) -> None:  # noqa: N802 - stdlib signature
        if self.path in {"/", "/dashboard.html", "/index.html"}:
            brain = self.server.brain_dashboard_path
            self._send_dashboard(brain if brain and brain.exists() else self.server.dashboard_path)
            return
        if self.path in {"/brain", "/brain.html"}:
            self._send_dashboard(self.server.brain_dashboard_path or self.server.dashboard_path)
            return
        if self.path in {"/legacy", "/legacy.html"}:
            self._send_dashboard(self.server.dashboard_path)
            return
        if self.path == "/api/status":
            self._send_json(self.server.scheduler.status())
            return
        if self.path == "/api/brain/summary":
            registry = load_registry(REGISTRY_PATH)
            alphas = registry.get("alphas", [])
            self._send_json(
                {
                    "ok": True,
                    "generated_at": registry.get("generated_at"),
                    "account": registry.get("account"),
                    "count": len(alphas),
                    "effective": sum(1 for alpha in alphas if alpha.get("effective")),
                    "active": sum(1 for alpha in alphas if alpha.get("status") == "ACTIVE"),
                    "with_pnl": sum(1 for alpha in alphas if alpha.get("pnl_path")),
                }
            )
            return
        if self.path == "/api/health":
            self._send_json({"ok": True, "time": datetime.now().isoformat(timespec="seconds")})
            return
        self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802 - stdlib signature
        try:
            payload = self._read_json()
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        try:
            if self.path == "/api/scheduler/start":
                mode = str(payload.get("mode", "continuous"))
                if mode not in MODES:
                    raise ValueError(f"mode must be one of {sorted(MODES)}")
                quota = int(payload.get("quota", 0) or 0)
                if quota < 0 or quota > 50:
                    raise ValueError("quota must be between 0 and 50")
                self._send_json(self.server.scheduler.start(mode, quota=quota))
                return
            if self.path == "/api/scheduler/stop":
                self._send_json(self.server.scheduler.stop())
                return
            if self.path == "/api/run-once":
                self._send_json(self.server.scheduler.run_once())
                return
            if self.path == "/api/rebuild-dashboard":
                output = _build_dashboard(SimpleNamespace())
                self._send_json({"ok": True, "dashboard": str(output or self.server.dashboard_path)})
                return
            if self.path == "/api/brain/rebuild":
                output = build_brain_dashboard()
                self._send_json({"ok": True, "dashboard": str(output)})
                return
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        except Exception as exc:  # noqa: BLE001 - report server-side failures as JSON
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)


def serve(
    host: str = "127.0.0.1",
    port: int = 8765,
    dashboard_path: Path | None = None,
    brain_dashboard_path: Path | None = None,
    scheduler: MiningScheduler | None = None,
    resume: bool = False,
) -> None:
    dashboard = Path(dashboard_path) if dashboard_path else PATHS.artifacts / "dashboard.html"
    brain_dashboard = (
        Path(brain_dashboard_path) if brain_dashboard_path else PATHS.artifacts / "brain" / "dashboard.html"
    )
    scheduler = scheduler or MiningScheduler(resume=resume)
    if resume:
        state = scheduler.status()
        if state.get("mode") in MODES:
            scheduler.start(str(state["mode"]), quota=int(state.get("quota", 0) or 0))
    if host not in {"127.0.0.1", "localhost", "::1"}:
        print("WARNING: dashboard control API has no authentication; bind to localhost unless you trust the network.")
    if not os.getenv("DEEPSEEK_API_KEY"):
        print("WARNING: DEEPSEEK_API_KEY is not set; scheduler cycles will fail until it is configured.")
    server = DashboardServer(
        (host, port),
        DashboardHandler,
        scheduler=scheduler,
        dashboard_path=dashboard,
        brain_dashboard_path=brain_dashboard,
    )
    print(f"BRAIN dashboard: http://{host}:{port}/brain")
    print(f"Legacy dashboard: http://{host}:{port}/legacy")
    print(f"Control API: http://{host}:{port}/api/status")
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        scheduler.stop()
        server.server_close()
        time.sleep(0.2)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Serve the alpha research dashboard and mining control API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--dashboard", default=None)
    parser.add_argument("--brain-dashboard", default=None)
    parser.add_argument("--resume", action="store_true", help="Resume the last running scheduler mode from state.json.")
    args = parser.parse_args()
    serve(
        host=args.host,
        port=args.port,
        dashboard_path=Path(args.dashboard) if args.dashboard else None,
        brain_dashboard_path=Path(args.brain_dashboard) if args.brain_dashboard else None,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
