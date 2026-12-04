import json
from datetime import datetime, timezone
from time import monotonic
from uuid import uuid4

import httpx
from websockets.sync.client import connect


def execute_code(client: httpx.Client, kernel_path: str, code: str) -> str:
    session_id = uuid4().hex
    message_id = uuid4().hex
    channels = client.build_request(
        "GET", f"{kernel_path}/channels", params={"session_id": session_id}
    )
    scheme = "wss" if channels.url.scheme == "https" else "ws"
    websocket_url = str(channels.url.copy_with(scheme=scheme))
    token_header = channels.headers.get("Authorization")
    headers = {"Authorization": token_header} if token_header else {}

    request = {
        "header": {
            "msg_id": message_id,
            "session": session_id,
            "username": "cli",
            "date": datetime.now(timezone.utc).isoformat(),
            "msg_type": "execute_request",
            "version": "5.3",
        },
        "parent_header": {},
        "metadata": {},
        "content": {
            "code": code,
            "silent": False,
            "store_history": False,
            "user_expressions": {},
            "allow_stdin": False,
            "stop_on_error": True,
        },
        "channel": "shell",
    }

    stdout: list[str] = []
    replied = False
    idle = False
    with connect(websocket_url, additional_headers=headers) as socket:
        socket.send(json.dumps(request))
        deadline = monotonic() + 30
        while not (replied and idle):
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out waiting for the Python kernel")
            message = json.loads(socket.recv(timeout=remaining))
            if message["parent_header"].get("msg_id") != message_id:
                continue

            message_type = message["header"]["msg_type"]
            content = message["content"]
            if message_type == "stream" and content["name"] == "stdout":
                stdout.append(content["text"])
            elif message_type == "execute_reply":
                status = content["status"]
                if status == "error":
                    raise RuntimeError(f"{content['ename']}: {content['evalue']}")
                if status != "ok":
                    raise RuntimeError(f"Kernel execution ended with status {status}")
                replied = True
            elif message_type == "status" and content["execution_state"] == "idle":
                idle = True

    return "".join(stdout)
