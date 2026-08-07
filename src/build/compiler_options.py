from __future__ import annotations

from collections.abc import Mapping


def enabled_option(options: Mapping[str, str], name: str) -> bool:
    return options.get(name, "False").lower() == "true"


def native_option_slug(options: Mapping[str, str]) -> str:
    parts = [
        options.get("optimization", "O3").lower(),
        options.get("cpu_target", "portable").lower(),
    ]
    if enabled_option(options, "fast_math"):
        parts.append("fastmath")
    if enabled_option(options, "loop_unroll"):
        parts.append("unroll")
    if enabled_option(options, "debug"):
        parts.append("debug")
    return "-".join(parts)

