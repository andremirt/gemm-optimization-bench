from __future__ import annotations

import re
import shutil
import subprocess


def discover_available_compilers(compilers: tuple[str, ...]) -> dict[str, bool]:
    return {compiler: shutil.which(compiler) is not None for compiler in compilers}


def detect_compiler_version(command: str) -> str:
    if shutil.which(command) is None:
        return ""
    try:
        result = subprocess.run(
            [command, "--version"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    first_line = result.stdout.splitlines()[0] if result.stdout else ""
    version_match = re.search(r"\b(\d+(?:\.\d+)+)\b", first_line)
    return version_match.group(1) if version_match else ""
