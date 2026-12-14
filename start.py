"""Start the local API and dashboard together. Stop both with Ctrl+C."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"
API = f"http://{HOST}:8000"
DASHBOARD = f"http://{HOST}:8501"


def check_port(port):
    with socket.socket() as sock:
        if os.name != "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((HOST, port))
        except OSError as exc:
            raise RuntimeError(
                f"Port {port} is busy. Stop any older Favorita server with Ctrl+C and retry."
            ) from exc


def wait_ready(process, url, name):
    local = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"{name} exited. Check the error above and run python -m pip install -r requirements.txt."
            )
        try:
            with local.open(url, timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.25)
    raise RuntimeError(f"{name} did not become ready in 60 seconds. Check the terminal output.")


def main():
    check_port(8000)
    check_port(8501)
    env = os.environ.copy()
    results = Path(env.get("RETAIL_RESULTS", ROOT / "results")).resolve()
    if not all((results / name).is_file() for name in ("retail.db", "lightgbm.txt", "run.json")):
        raise RuntimeError(
            "Use the new results folder. If RETAIL_RESULTS points to an earlier version, unset it."
        )
    env["RETAIL_RESULTS"] = str(results)
    for key in ("NO_PROXY", "no_proxy"):
        env[key] = ",".join(filter(None, [env.get(key), "localhost", HOST]))
    services = []
    try:
        print("Starting the Favorita API...", flush=True)
        api = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "api:app", "--host", HOST, "--port", "8000"],
            cwd=ROOT,
            env=env,
        )
        services.append(api)
        wait_ready(api, API + "/catalog", "API")
        env["RETAIL_API"] = API
        env.pop("OPENAI_API_KEY", None)
        ui = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "dashboard.py",
                "--server.address",
                HOST,
                "--server.port",
                "8501",
                "--browser.serverAddress",
                HOST,
                "--browser.gatherUsageStats",
                "false",
            ],
            cwd=ROOT,
            env=env,
        )
        services.append(ui)
        wait_ready(ui, DASHBOARD + "/_stcore/health", "Dashboard")
        print(
            f"Open {DASHBOARD} and select Agent planner. Press Ctrl+C here to stop both services.",
            flush=True,
        )
        while all(p.poll() is None for p in services):
            time.sleep(0.5)
        if any(p.returncode for p in services):
            raise RuntimeError("A service exited unexpectedly. See the terminal output above.")
    finally:
        for proc in reversed(services):
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Favorita stopped.")
    except RuntimeError as error:
        sys.exit(str(error))
