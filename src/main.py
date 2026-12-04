import os

import httpx
from websockets.exceptions import WebSocketException

from src.execution.jupyter import execute_code


DEFAULT_JUPYTER_URL = "http://127.0.0.1:8888"


def _local_token(server_url: str) -> str | None:
    local_urls = {DEFAULT_JUPYTER_URL, "http://localhost:8888"}
    if server_url.rstrip("/") not in local_urls:
        return None

    from jupyter_server.serverapp import list_running_servers

    for server in list_running_servers():
        if server.get("url", "").rstrip("/") in local_urls and server.get("token"):
            return server["token"]
    return None


def main() -> None:
    server_url = os.getenv("JUPYTER_URL", DEFAULT_JUPYTER_URL)
    token = os.getenv("JUPYTER_TOKEN")
    headers = {"Authorization": f"token {token}"} if token else {}

    with httpx.Client(base_url=server_url, headers=headers, timeout=15) as client:
        status = client.get("api/status")
        if status.status_code in (401, 403) and not token:
            token = _local_token(server_url)
            if token:
                client.headers["Authorization"] = f"token {token}"
                status = client.get("api/status")
        status.raise_for_status()
        print("[INFO] Jupyter Server connected")

        response = client.post("api/kernels", json={"name": "python3"})
        kernel_id = response.raise_for_status().json()["id"]
        kernel_path = f"api/kernels/{kernel_id}"

        try:
            print("[INFO] Python kernel created")
            code = "print(1 + 1)"
            print(f"[INFO] Executing: {code}")
            stdout = execute_code(client, kernel_path, code)
            print(f"[OUTPUT] {stdout}", end="" if stdout.endswith("\n") else "\n")
            print("[INFO] Execution completed")
        finally:
            client.delete(kernel_path).raise_for_status()
            print("[INFO] Kernel shutdown")


if __name__ == "__main__":
    try:
        main()
    except (httpx.HTTPError, httpx.InvalidURL, WebSocketException, OSError, RuntimeError) as error:
        raise SystemExit(f"[ERROR] {error}") from None
