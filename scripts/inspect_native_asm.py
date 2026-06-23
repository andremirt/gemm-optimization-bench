from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LANGUAGE_CONFIG = {
    "fortran": {
        "display_name": "Fortran",
        "summary_path": REPO_ROOT
        / ".build"
        / "fortran"
        / "vector_reports"
        / "summary.json",
        "module_name": "src.build.fortran",
        "inspect_function": "inspect_fortran_assembly_records",
        "write_function": "write_fortran_assembly_summary",
    },
    "cpp": {
        "display_name": "C++",
        "summary_path": REPO_ROOT
        / ".build"
        / "cpp"
        / "vector_reports"
        / "summary.json",
        "module_name": "src.build.cpp",
        "inspect_function": "inspect_cpp_assembly_records",
        "write_function": "write_cpp_assembly_summary",
    },
}


def _load_build_module(config: dict[str, object]):
    return importlib.import_module(str(config["module_name"]))


def _load_vector_summary(path: Path, display_name: str) -> list[dict[str, object]]:
    if not path.exists():
        raise RuntimeError(f"{display_name} vector summary not found: `{path}`.")
    return json.loads(path.read_text())


def main(default_language: str | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--language",
        choices=tuple(LANGUAGE_CONFIG),
        default=default_language,
        required=default_language is None,
    )
    parser.add_argument("--summary")
    parser.add_argument("--build-name")
    parser.add_argument("--library-path")
    parser.add_argument("--latest", action="store_true")
    args = parser.parse_args()

    config = LANGUAGE_CONFIG[args.language]
    summary_path = Path(args.summary) if args.summary else Path(config["summary_path"])
    build_module = _load_build_module(config)
    asm_records = getattr(build_module, str(config["inspect_function"]))(
        _load_vector_summary(summary_path, str(config["display_name"])),
        build_name=args.build_name,
        library_path=args.library_path,
        latest=args.latest,
    )
    replace_libraries = {
        str(record.get("library_path", ""))
        for record in asm_records
        if record.get("library_path")
    }
    summary_output_path = getattr(build_module, str(config["write_function"]))(
        asm_records,
        replace_libraries=replace_libraries,
    )
    print(
        f"Wrote {len(asm_records)} {config['display_name']} assembly rows to "
        f"{summary_output_path.relative_to(REPO_ROOT)}"
    )


if __name__ == "__main__":
    main()
