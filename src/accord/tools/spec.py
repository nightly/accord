"""Canonical tool descriptions and trusted resource metadata."""

from __future__ import annotations

import math
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence, Sized
from copy import deepcopy
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import TypeAlias, cast

JSONScalar: TypeAlias = bool | int | float | str | None
JSONValue: TypeAlias = JSONScalar | list["JSONValue"] | dict[str, "JSONValue"]
JSONSchema: TypeAlias = Mapping[str, JSONValue]
ToolExecutor: TypeAlias = Callable[
    [Mapping[str, JSONValue]],
    JSONValue | Awaitable[JSONValue],
]
ResourceResolver: TypeAlias = Callable[[Mapping[str, JSONValue]], "ResourceAccess"]


class ToolEffect(str, Enum):
    """Externally relevant effect class for a tool."""

    PURE = "pure"
    READ = "read"
    WRITE = "write"
    READ_WRITE = "read_write"


@dataclass(frozen=True, slots=True)
class ResourceAccess:
    """Resources read and written by one concrete, validated call."""

    reads: frozenset[str] = frozenset()
    writes: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if any(not isinstance(name, str) or not name for name in self.reads | self.writes):
            raise ValueError("resource names must be non-empty strings")

    @classmethod
    def create(
        cls,
        *,
        reads: Sequence[str] = (),
        writes: Sequence[str] = (),
    ) -> ResourceAccess:
        return cls(frozenset(reads), frozenset(writes))


def no_resource_access(_: Mapping[str, JSONValue]) -> ResourceAccess:
    return ResourceAccess()


class ToolValidationError(ValueError):
    """Raised when a call does not satisfy a tool's input schema."""


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Backend-neutral tool definition used throughout ACCORD."""

    name: str
    description: str
    input_schema: JSONSchema
    effect: ToolEffect
    execute: ToolExecutor = field(repr=False, compare=False)
    output_schema: JSONSchema | None = None
    resolve: ResourceResolver = field(
        default=no_resource_access,
        repr=False,
        compare=False,
    )
    sensitive_fields: frozenset[str] = frozenset()
    metadata: Mapping[str, JSONValue] = field(default_factory=dict, compare=False)
    # The strings a string parameter takes (an operation's transition table), kept out of the schema so prompts are
    # unchanged. A JSON number sent for that parameter is written in the value-equal one (`number_as_text`).
    value_forms: Mapping[str, tuple[str, ...]] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if not self.name or not re.fullmatch(r"[A-Za-z0-9_.-]+", self.name):
            raise ValueError("tool name must contain only letters, digits, '.', '_', or '-'")
        if not self.description:
            raise ValueError("tool description must be non-empty")
        if not callable(self.execute):
            raise TypeError("tool execute implementation must be callable")
        if not callable(self.resolve):
            raise TypeError("tool resource resolver must be callable")

        input_schema = _copy_schema(self.input_schema, "input_schema")
        output_schema = (
            _copy_schema(self.output_schema, "output_schema")
            if self.output_schema is not None
            else None
        )
        metadata = deepcopy(dict(self.metadata))
        _ensure_json_value(metadata, "metadata")
        sensitive = frozenset(self.sensitive_fields)
        if any(not isinstance(field_name, str) or not field_name for field_name in sensitive):
            raise ValueError("sensitive field names must be non-empty strings")

        object.__setattr__(self, "effect", ToolEffect(self.effect))
        # Keep these as ordinary dictionaries so the public values remain
        # directly JSON serializable. The frozen dataclass provides shallow
        # immutability; registry schemas are always returned as deep copies.
        object.__setattr__(self, "input_schema", input_schema)
        object.__setattr__(self, "output_schema", output_schema)
        object.__setattr__(self, "metadata", metadata)
        object.__setattr__(self, "sensitive_fields", sensitive)
        forms = {key: tuple(values) for key, values in self.value_forms.items()}
        if any(not isinstance(value, str) for values in forms.values() for value in values):
            raise ValueError("value forms must be strings")
        object.__setattr__(self, "value_forms", forms)

    def validate_input(self, arguments: Mapping[str, JSONValue]) -> dict[str, JSONValue]:
        if not isinstance(arguments, Mapping):
            raise ToolValidationError("tool arguments must be a JSON object")
        normalized = deepcopy(dict(arguments))
        _ensure_json_value(normalized, "arguments", ToolValidationError)
        _numbers_as_text(normalized, self.input_schema, self.value_forms)
        validate_json_schema(normalized, self.input_schema)
        return normalized

    def validate_output(self, output: JSONValue) -> JSONValue:
        normalized = deepcopy(output)
        _ensure_json_value(normalized, "tool output", ToolValidationError)
        if self.output_schema is not None:
            validate_json_schema(normalized, self.output_schema)
        return normalized

    def resolve_resources(self, arguments: Mapping[str, JSONValue]) -> ResourceAccess:
        access = self.resolve(arguments)
        if not isinstance(access, ResourceAccess):
            raise TypeError("tool resource resolver must return ResourceAccess")
        if self.effect is ToolEffect.PURE and (access.reads or access.writes):
            raise ValueError("pure tools cannot resolve resource access")
        if self.effect is ToolEffect.READ and access.writes:
            raise ValueError("read tools cannot resolve writes")
        if self.effect is ToolEffect.WRITE and access.reads:
            raise ValueError("write tools cannot resolve reads")
        return access


def number_as_text(value: float, forms: Sequence[str] = ()) -> str:
    """A JSON number as the text a string parameter expects."""
    number = Decimal(str(value))
    matches = [form for form in forms if _same_number(number, form)]
    if len(matches) == 1:
        return matches[0]
    return str(int(number)) if number == number.to_integral_value() else format(number, "f")


def _same_number(number: Decimal, text: str) -> bool:
    try:
        return number == Decimal(text)
    except InvalidOperation:
        return False


def _numbers_as_text(
    arguments: dict[str, JSONValue], schema: JSONSchema, forms: Mapping[str, tuple[str, ...]]
) -> None:
    """Write each JSON number sent for a plainly string-typed parameter as text."""
    properties = schema.get("properties")
    if not isinstance(properties, Mapping):
        return
    for key, value in arguments.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        child = properties.get(key)
        if isinstance(child, Mapping) and child.get("type") == "string":
            arguments[key] = number_as_text(value, forms.get(key, ()))


def validate_json_schema(value: JSONValue, schema: JSONSchema, path: str = "$") -> None:
    """Validate the practical JSON Schema subset used by tool providers.

    Supported assertions cover object/array/string/number types, required and
    additional properties, enums, constants, bounds, and all/any/one-of/not.
    Annotation-only and unknown keywords are ignored as JSON Schema permits.
    """

    if not isinstance(schema, Mapping):
        raise TypeError("JSON schema must be an object")

    if "allOf" in schema:
        for child in _schema_sequence(schema["allOf"], "allOf"):
            validate_json_schema(value, child, path)
    if "anyOf" in schema:
        children = _schema_sequence(schema["anyOf"], "anyOf")
        if not any(_matches(value, child, path) for child in children):
            raise ToolValidationError(f"{path} does not match any allowed schema")
    if "oneOf" in schema:
        children = _schema_sequence(schema["oneOf"], "oneOf")
        if sum(_matches(value, child, path) for child in children) != 1:
            raise ToolValidationError(f"{path} must match exactly one allowed schema")
    if "not" in schema:
        child = _schema_mapping(schema["not"], "not")
        if _matches(value, child, path):
            raise ToolValidationError(f"{path} matches a forbidden schema")

    expected_type = schema.get("type")
    if expected_type is not None and not _matches_type(value, expected_type):
        raise ToolValidationError(f"{path} must be of type {_type_label(expected_type)}")

    if "enum" in schema:
        allowed = schema["enum"]
        if not isinstance(allowed, list):
            raise TypeError("schema enum must be an array")
        if value not in allowed:
            raise ToolValidationError(f"{path} must be one of {allowed!r}")
    if "const" in schema and value != schema["const"]:
        raise ToolValidationError(f"{path} must equal {schema['const']!r}")

    if isinstance(value, dict):
        _validate_object(value, schema, path)
    elif isinstance(value, list):
        _validate_array(value, schema, path)
    elif isinstance(value, str):
        _validate_string(value, schema, path)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        _validate_number(value, schema, path)


def materialize_array_item_schemas(schema: JSONSchema) -> dict[str, JSONValue]:
    """Make implicit unrestricted array items explicit for LLM templates.

    JSON Schema treats a missing ``items`` keyword as unrestricted. Some chat
    templates access ``schema['items']`` through Jinja, where a missing key can
    fall back to the mapping's ``items`` method. Materializing the equivalent
    empty schema avoids that collision without changing validation semantics.
    """

    normalized = _copy_schema(schema, "JSON schema")
    _materialize_array_items(normalized)
    return normalized


def _validate_object(value: dict[str, JSONValue], schema: JSONSchema, path: str) -> None:
    required = schema.get("required", [])
    if not isinstance(required, list) or any(not isinstance(item, str) for item in required):
        raise TypeError("schema required must be an array of strings")
    required_names = cast(list[str], required)
    missing = [name for name in required_names if name not in value]
    if missing:
        raise ToolValidationError(f"{path} is missing required field(s): {', '.join(missing)}")

    properties_raw = schema.get("properties", {})
    if not isinstance(properties_raw, Mapping):
        raise TypeError("schema properties must be an object")
    properties = dict(properties_raw)
    for name, item in value.items():
        if name in properties:
            validate_json_schema(item, _schema_mapping(properties[name], name), f"{path}.{name}")
            continue
        additional = schema.get("additionalProperties", True)
        if additional is False:
            raise ToolValidationError(f"{path} contains unexpected field {name!r}")
        if isinstance(additional, Mapping):
            validate_json_schema(item, additional, f"{path}.{name}")

    _check_length(value, schema, path, "Properties")


def _validate_array(value: list[JSONValue], schema: JSONSchema, path: str) -> None:
    prefix = (
        _schema_sequence(schema["prefixItems"], "prefixItems") if "prefixItems" in schema else ()
    )
    for index, child in enumerate(prefix):
        if index >= len(value):
            break
        validate_json_schema(value[index], child, f"{path}[{index}]")

    items = schema.get("items")
    if isinstance(items, Mapping):
        for index, item in enumerate(value[len(prefix) :], start=len(prefix)):
            validate_json_schema(item, items, f"{path}[{index}]")
    elif items is not None and not isinstance(items, bool):
        raise TypeError("schema items must be an object or boolean")
    elif items is False and len(value) > len(prefix):
        raise ToolValidationError(f"{path} cannot contain items after its fixed prefix")
    if schema.get("uniqueItems") is True:
        for index, item in enumerate(value):
            if item in value[:index]:
                raise ToolValidationError(f"{path} must contain unique items")
    _check_length(value, schema, path, "Items")


def _validate_string(value: str, schema: JSONSchema, path: str) -> None:
    _check_length(value, schema, path, "Length")
    pattern = schema.get("pattern")
    if pattern is not None:
        if not isinstance(pattern, str):
            raise TypeError("schema pattern must be a string")
        if re.search(pattern, value) is None:
            raise ToolValidationError(f"{path} does not match required pattern")


def _validate_number(value: float, schema: JSONSchema, path: str) -> None:
    comparisons = (
        ("minimum", lambda actual, bound: actual >= bound),
        ("maximum", lambda actual, bound: actual <= bound),
        ("exclusiveMinimum", lambda actual, bound: actual > bound),
        ("exclusiveMaximum", lambda actual, bound: actual < bound),
    )
    for keyword, compare in comparisons:
        if keyword not in schema:
            continue
        bound = schema[keyword]
        if not isinstance(bound, (int, float)) or isinstance(bound, bool):
            raise TypeError(f"schema {keyword} must be numeric")
        if not compare(value, bound):
            raise ToolValidationError(f"{path} violates {keyword}={bound}")


def _check_length(value: Sized, schema: JSONSchema, path: str, suffix: str) -> None:
    size = len(value)
    minimum = schema.get(f"min{suffix}")
    maximum = schema.get(f"max{suffix}")
    if minimum is not None and (not isinstance(minimum, int) or isinstance(minimum, bool)):
        raise TypeError(f"schema min{suffix} must be an integer")
    if maximum is not None and (not isinstance(maximum, int) or isinstance(maximum, bool)):
        raise TypeError(f"schema max{suffix} must be an integer")
    if minimum is not None and size < minimum:
        raise ToolValidationError(f"{path} must contain at least {minimum} item(s)")
    if maximum is not None and size > maximum:
        raise ToolValidationError(f"{path} must contain at most {maximum} item(s)")


def _matches(value: JSONValue, schema: JSONSchema, path: str) -> bool:
    try:
        validate_json_schema(value, schema, path)
    except ToolValidationError:
        return False
    return True


def _matches_type(value: JSONValue, expected: JSONValue) -> bool:
    names = expected if isinstance(expected, list) else [expected]
    if any(not isinstance(name, str) for name in names):
        raise TypeError("schema type must be a string or array of strings")
    type_names = cast(list[str], names)
    return any(
        {
            "null": value is None,
            "boolean": isinstance(value, bool),
            "integer": isinstance(value, int) and not isinstance(value, bool),
            "number": isinstance(value, (int, float)) and not isinstance(value, bool),
            "string": isinstance(value, str),
            "array": isinstance(value, list),
            "object": isinstance(value, dict),
        }.get(name, False)
        for name in type_names
    )


def _type_label(expected: JSONValue) -> str:
    return ", ".join(cast(list[str], expected)) if isinstance(expected, list) else str(expected)


def _schema_mapping(value: object, keyword: str) -> JSONSchema:
    if not isinstance(value, Mapping):
        raise TypeError(f"schema {keyword} must be an object")
    return cast(JSONSchema, value)


def _schema_sequence(value: object, keyword: str) -> list[JSONSchema]:
    if not isinstance(value, list):
        raise TypeError(f"schema {keyword} must be an array")
    return [_schema_mapping(item, keyword) for item in value]


def _copy_schema(schema: JSONSchema | None, label: str) -> dict[str, JSONValue]:
    if not isinstance(schema, Mapping):
        raise TypeError(f"{label} must be a JSON object")
    copied = deepcopy(dict(schema))
    _ensure_json_value(copied, label)
    return copied


def _materialize_array_items(value: JSONValue) -> None:
    if isinstance(value, list):
        for item in value:
            _materialize_array_items(item)
        return
    if not isinstance(value, dict):
        return
    declared = value.get("type")
    if (
        declared == "array" or isinstance(declared, list) and "array" in declared
    ) and "items" not in value:
        value["items"] = {}
    for item in value.values():
        _materialize_array_items(item)


def _ensure_json_value(
    value: object,
    path: str,
    error_type: type[Exception] = TypeError,
) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise error_type(f"{path} must not contain non-finite numbers")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _ensure_json_value(item, f"{path}[{index}]", error_type)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise error_type(f"{path} object keys must be strings")
            _ensure_json_value(item, f"{path}.{key}", error_type)
        return
    raise error_type(f"{path} contains non-JSON value {type(value).__name__}")
