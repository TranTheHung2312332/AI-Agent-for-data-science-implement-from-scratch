
import asyncio
import importlib
import inspect
import pickle
import sys

from contextlib import redirect_stdout


async def execute(module_name, function_name, arguments):
    module = importlib.import_module(module_name)
    execution = getattr(module, function_name)

    output = execution(**arguments)

    if inspect.isawaitable(output):
        output = await output

    return output


if __name__ == "__main__":
    stdout = sys.stdout.buffer

    with redirect_stdout(sys.stderr):
        try:
            payload = pickle.loads(sys.stdin.buffer.read())
            output = asyncio.run(execute(*payload))

            response = pickle.dumps(("success", output))

        except TimeoutError as e:
            response = pickle.dumps(("timeout", str(e)))

        except Exception as e:
            response = pickle.dumps((
                "error",
                str(e) or type(e).__name__,
            ))

    stdout.write(response)
    stdout.flush()
