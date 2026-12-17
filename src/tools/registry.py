from src.schemas.tools import ToolDefinition

import warnings

import inspect

# Config tool list to register
from src.tools.test_tool import read_file_tool, search_tool

_CANDIDATES = [read_file_tool, search_tool]



class ToolRegistry:
    def __init__(self):
        self.tools = {}
        self._register()

    def _register(self):
        for candidate in _CANDIDATES:
            if not candidate['definition'] or not candidate['execution'] or not isinstance(candidate['definition'], ToolDefinition):
                continue

            definition = candidate['definition']
            execution = candidate['execution']
            signature = inspect.signature(execution)

            # Validate whether name has registered
            if definition.name in self.tools:
                duplicated = self.tools.get(definition.name)["execution"]
                raise ValueError(
                    f"Cannot register two tools with the same name {definition.name}"
                    f"{execution.__qualname__}{signature}    and    {duplicated.__qualname__}{inspect.signature(duplicated)}"
                )

            # Validate execution function name
            if definition.name != execution.__name__:
                warnings.warn(
                    f"Tool registration name mismatch: "
                    f"declared tool name '{definition.name}' differs from "
                    f"execution function name '{execution.__name__}'. "
                    f"The tool will still be registered under the declared name "
                    f"'{definition.name}'.",
                    category=UserWarning,
                    stacklevel=2
                )

            # Validate parameter names
            declared_params = set(definition.parameters.get('properties', {}))
            execution_params = set(signature.parameters)

            if declared_params != execution_params:
                raise ValueError(
                    f"Tool registration parameter mismatch "
                    f"for tool '{definition.name}'. "
                    f"Execution function: '{execution.__qualname__}{signature}'. "
                    f"Declared parameters: {sorted(declared_params)}. "
                    f"Execution parameters: {sorted(execution_params)}. "
                    f"Missing in execution: {sorted(declared_params - execution_params)}. "
                    f"Unexpected in execution: {sorted(execution_params - declared_params)}."
                )

            # Validate parameter kinds
            for name, param in signature.parameters.items():
                if param.kind != inspect.Parameter.KEYWORD_ONLY:
                    raise TypeError(
                        f"Unsupported parameter kind for tool "
                        f"'{definition.name}'. "
                        f"Parameter '{name}' has kind '{param.kind.name}'. "
                        f"Tool execution parameters must be keyword-only."
                    )

            # Validate required parameters
            declared_required = set(definition.parameters.get('required', []))

            execution_required = {
                name
                for name, param in signature.parameters.items()
                if param.default is inspect.Parameter.empty
            }

            if declared_required != execution_required:
                raise ValueError(
                    f"Tool registration required parameter mismatch "
                    f"for tool '{definition.name}'. "
                    f"Execution function: '{execution.__qualname__}{signature}'. "
                    f"Declared required parameters: {sorted(declared_required)}. "
                    f"Execution required parameters: {sorted(execution_required)}. "
                    f"Required only in definition: {sorted(declared_required - execution_required)}. "
                    f"Required only in execution: {sorted(execution_required - declared_required)}."
                )

            self.tools[definition.name] = candidate


    def list_tools(self):
        return [tool['definition'] for tool in self.tools.values()]