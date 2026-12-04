import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence
from uuid import uuid4

from pydantic import SecretStr, ValidationError

from src.config import DEFAULT_JUPYTER_URL, Settings, load_settings
from src.execution.jupyter import JupyterClient, JupyterError
from src.execution.kernel import KernelExecutor
from src.schemas.execution import ExecutionStatus, StreamOutput


logger = logging.getLogger(__name__)


def _local_token(server_url: str) -> SecretStr | None:
    local_urls = {DEFAULT_JUPYTER_URL, "http://localhost:8888"}
    if server_url.rstrip("/") not in local_urls:
        return None

    from jupyter_server.serverapp import list_running_servers

    for server in list_running_servers():
        if server.get("url", "").rstrip("/") in local_urls and server.get("token"):
            return SecretStr(server["token"])
    return None


async def _smoke(settings: Settings, token: SecretStr) -> None:
    async with JupyterClient(
        base_url=settings.jupyter_url,
        token=token,
        http_timeout=settings.http_timeout_seconds,
        max_ws_message_bytes=settings.max_ws_message_bytes,
    ) as client:
        await client.health_check()
        logger.info("Jupyter Server connected")

        executor = KernelExecutor(
            client,
            ready_timeout=settings.kernel_ready_timeout_seconds,
            interrupt_grace=settings.interrupt_grace_seconds,
            max_output_bytes=settings.max_output_bytes,
        )
        kernel_id = (await client.start_kernel(settings.kernel_name))["id"]
        try:
            code = "print(1 + 1)"
            execution_id = uuid4()
            logger.info("Python kernel created", extra={"kernel_id": kernel_id})
            logger.info("Executing: %s", code, extra={"execution_id": str(execution_id)})
            result = await executor.execute(
                kernel_id=kernel_id,
                kernel_generation=1,
                execution_id=execution_id,
                code=code,
                timeout_seconds=settings.execution_timeout_seconds,
            )
            if result.status != ExecutionStatus.SUCCESS:
                code = result.error.code if result.error else result.status.value
                raise RuntimeError(f"Kernel smoke failed ({code})")
            output = "".join(
                item.text
                for item in result.outputs
                if isinstance(item, StreamOutput) and item.name == "stdout"
            )
            if output != "2\n":
                raise RuntimeError("Kernel smoke returned unexpected stdout")
            print("[OUTPUT] 2", flush=True)
            logger.info(
                "Execution completed",
                extra={
                    "execution_id": str(execution_id),
                    "request_msg_id": result.request_msg_id,
                    "status": result.status.value,
                    "duration_ms": result.duration_ms,
                },
            )
        finally:
            await client.shutdown_kernel(kernel_id)
            logger.info("Kernel shutdown", extra={"kernel_id": kernel_id})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Jupyter kernel smoke test")
    parser.add_argument("command", nargs="?", choices=("smoke",))
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
        logging.basicConfig(level=settings.log_level, format="[%(levelname)s] %(message)s")
        logging.getLogger("httpx").setLevel(logging.WARNING)
        token = settings.jupyter_token
        if token is None and args.command is None:
            token = _local_token(settings.jupyter_url)
        if token is None:
            raise RuntimeError("Set DSA_JUPYTER_TOKEN to the token from the running Jupyter Server")
        asyncio.run(_smoke(settings, token))
    except ValidationError as error:
        for item in error.errors(include_input=False, include_context=False, include_url=False):
            field = ".".join(str(part) for part in item["loc"]) or "configuration"
            print(f"[ERROR] {field}: {item['msg']}", file=sys.stderr)
        return 1
    except (JupyterError, OSError, RuntimeError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
