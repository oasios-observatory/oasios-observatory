#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# oasios/common/schema.py

"""Schema loading, introspection and validation for OASIOS."""

import copy
import json
import math
import threading

from pathlib import Path
from typing import Any

from jsonschema import (
    Draft7Validator,
    FormatChecker,
    SchemaError,
)

from oasios.config import settings


class SchemaConfigurationError(RuntimeError):
    """Raised when the configured JSON schema is invalid."""


class SchemaManager:
    """Thread-safe JSON Schema manager."""

    _schema: dict[str, Any] | None = None
    _schema_path: str | None = None

    _lock = threading.RLock()

    # ========================================================
    # CACHE MANAGEMENT
    # ========================================================

    @classmethod
    def invalidate(cls) -> None:
        """Invalidate the cached schema."""

        with cls._lock:
            cls._schema = None
            cls._schema_path = None

    # ========================================================
    # SCHEMA LOADING
    # ========================================================

    @classmethod
    def load(
        cls,
        force_reload: bool = False,
    ) -> dict[str, Any]:
        """Load, validate and cache the configured schema."""

        path = Path(settings.schema_path).resolve()
        path_key = str(path)

        with cls._lock:

            if (
                not force_reload
                and cls._schema is not None
                and cls._schema_path == path_key
            ):
                return copy.deepcopy(cls._schema)

            try:

                with path.open(
                    "r",
                    encoding="utf-8",
                ) as file:
                    schema = json.load(file)

            except (OSError, json.JSONDecodeError) as exc:

                raise SchemaConfigurationError(
                    f"Unable to load schema at {path}: {exc}"
                ) from exc

            if not isinstance(schema, dict):
                raise SchemaConfigurationError(
                    "The root JSON Schema must be an object."
                )

            try:

                Draft7Validator.check_schema(schema)

            except SchemaError as exc:

                raise SchemaConfigurationError(
                    f"Invalid JSON Schema: {exc.message}"
                ) from exc

            cls._schema = copy.deepcopy(schema)
            cls._schema_path = path_key

            return copy.deepcopy(schema)

    # ========================================================
    # REFERENCE RESOLUTION
    # ========================================================

    @classmethod
    def _resolve_reference(
        cls,
        definition: dict[str, Any],
        root: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Resolve chained local JSON Schema references.

        External references are intentionally unsupported.
        """

        if not isinstance(definition, dict):
            raise SchemaConfigurationError(
                "Schema definition must be an object."
            )

        current = definition
        visited = set()

        while "$ref" in current:

            reference = current["$ref"]

            if not isinstance(reference, str):
                raise SchemaConfigurationError(
                    "Schema reference must be a string."
                )

            if not reference.startswith("#/"):
                raise SchemaConfigurationError(
                    "External schema references are unsupported: "
                    f"{reference}"
                )

            if reference in visited:
                raise SchemaConfigurationError(
                    f"Circular schema reference: {reference}"
                )

            visited.add(reference)

            target: Any = root

            for part in reference[2:].split("/"):

                part = (
                    part
                    .replace("~1", "/")
                    .replace("~0", "~")
                )

                if (
                    not isinstance(target, dict)
                    or part not in target
                ):
                    raise SchemaConfigurationError(
                        f"Unable to resolve schema reference: "
                        f"{reference}"
                    )

                target = target[part]

            if not isinstance(target, dict):
                raise SchemaConfigurationError(
                    f"Invalid schema reference: {reference}"
                )

            current = target

        return current

    # ========================================================
    # PROPERTY INTROSPECTION
    # ========================================================

    @classmethod
    def get_property_schema(
        cls,
        path: str,
    ) -> dict[str, Any]:
        """Retrieve a nested property definition."""

        if (
            not isinstance(path, str)
            or not path.strip()
        ):
            raise ValueError(
                "Schema property path is required."
            )

        root = cls.load()

        current = root

        for part in path.split("."):

            current = cls._resolve_reference(
                current,
                root,
            )

            properties = current.get(
                "properties",
                {},
            )

            if not isinstance(properties, dict):
                raise SchemaConfigurationError(
                    f"Invalid properties definition: {path}"
                )

            if part not in properties:
                raise KeyError(
                    f"Schema property not found: {path}"
                )

            current = properties[part]

            if not isinstance(current, dict):
                raise SchemaConfigurationError(
                    f"Invalid schema definition: {path}"
                )

        return copy.deepcopy(
            cls._resolve_reference(
                current,
                root,
            )
        )

    @classmethod
    def get_enum(
        cls,
        path: str,
    ) -> list[Any] | None:
        """Return permitted categorical values."""

        definition = cls.get_property_schema(path)

        values = definition.get("enum")

        if values is None:
            return None

        if not isinstance(values, list):
            raise SchemaConfigurationError(
                f"Invalid enum definition for {path}."
            )

        return copy.deepcopy(values)

    @classmethod
    def get_numeric_bounds(
        cls,
        path: str,
    ) -> tuple[float, float]:
        """Return numerical minimum and maximum."""

        definition = cls.get_property_schema(path)

        if definition.get("type") not in (
            "number",
            "integer",
        ):
            raise TypeError(
                f"{path} is not a numeric schema property."
            )

        minimum = definition.get("minimum")
        maximum = definition.get("maximum")

        if (
            isinstance(minimum, bool)
            or isinstance(maximum, bool)
            or not isinstance(minimum, (int, float))
            or not isinstance(maximum, (int, float))
        ):
            raise SchemaConfigurationError(
                f"Numeric property {path} requires "
                "valid minimum and maximum constraints."
            )

        if (
            not math.isfinite(minimum)
            or not math.isfinite(maximum)
            or minimum > maximum
        ):
            raise SchemaConfigurationError(
                f"Invalid numeric bounds for {path}."
            )

        return float(minimum), float(maximum)

    @classmethod
    def get_required_properties(
        cls,
        path: str = "",
    ) -> list[str]:
        """Return required properties of an object."""

        definition = (
            cls.get_property_schema(path)
            if path
            else cls.load()
        )

        definition = cls._resolve_reference(
            definition,
            cls.load(),
        )

        required = definition.get(
            "required",
            [],
        )

        if not isinstance(required, list):
            raise SchemaConfigurationError(
                "Schema required property definition "
                "must be a list."
            )

        if any(
            not isinstance(item, str)
            for item in required
        ):
            raise SchemaConfigurationError(
                "Required property names must be strings."
            )

        return list(required)

    # ========================================================
    # PROPERTY PATH VALIDATION
    # ========================================================

    @classmethod
    def validate_property_paths(
        cls,
        paths: dict[str, str],
    ) -> None:
        """Verify that configured parameter paths exist."""

        if not isinstance(paths, dict):
            raise TypeError(
                "Property paths must be a dictionary."
            )

        errors = []

        for parameter, schema_path in paths.items():

            try:

                cls.get_property_schema(schema_path)

            except (
                KeyError,
                ValueError,
                SchemaConfigurationError,
            ) as exc:

                errors.append(
                    f"{parameter}: {schema_path} ({exc})"
                )

        if errors:
            raise SchemaConfigurationError(
                "Invalid parameter-to-schema mappings:\n"
                + "\n".join(errors)
            )

    # ========================================================
    # VALUE VALIDATION
    # ========================================================

    @classmethod
    def validate_property_value(
        cls,
        path: str,
        value: Any,
    ) -> tuple[bool, list[str]]:
        """
        Validate one value against its property definition.

        Alias maintained for convenience.
        """

        return cls.validate_parameter_value(
            path,
            value,
        )

    @classmethod
    def validate_parameter_value(
        cls,
        path: str,
        value: Any,
    ) -> tuple[bool, list[str]]:
        """Validate one value against its schema definition."""

        definition = cls.get_property_schema(path)

        validator = Draft7Validator(
            definition,
            format_checker=FormatChecker(),
        )

        errors = sorted(
            validator.iter_errors(value),
            key=lambda error: (
                tuple(
                    str(part)
                    for part in error.absolute_path
                ),
                error.message,
            ),
        )

        return (
            not errors,
            [
                error.message
                for error in errors
            ],
        )

    # ========================================================
    # COMPLETE INSTANCE VALIDATION
    # ========================================================

    @classmethod
    def validate(
        cls,
        instance: dict[str, Any],
    ) -> tuple[bool, list[str] | None]:
        """Validate a complete scenario."""

        if not isinstance(instance, dict):
            return False, [
                "Scenario must be a dictionary."
            ]

        schema = cls.load()

        validator = Draft7Validator(
            schema,
            format_checker=FormatChecker(),
        )

        errors = sorted(
            validator.iter_errors(instance),
            key=lambda error: (
                tuple(
                    str(part)
                    for part in error.absolute_path
                ),
                error.message,
            ),
        )

        if not errors:
            return True, None

        messages = []

        for error in errors:

            path = ".".join(
                str(part)
                for part in error.absolute_path
            ) or "<root>"

            messages.append(
                f"{path}: {error.message}"
            )

        return False, messages
