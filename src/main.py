import os

import httpx
from websockets.exceptions import WebSocketException

from src.execution.jupyter import execute_code


def main() -> None:
    server_url = os.getenv("JUPYTER_URL", "http://127.0.0.1:8888")
    token = os.getenv("JUPYTER_TOKEN")
    headers = {"Authorization": f"token {token}"} if token else {}

    with httpx.Client(base_url=server_url, headers=headers, timeout=15) as client:
        client.get("api/status").raise_for_status()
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
