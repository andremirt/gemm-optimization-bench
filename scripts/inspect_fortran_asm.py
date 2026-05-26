from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VECTOR_SUMMARY_PATH = REPO_ROOT / ".build" / "fortran" / "vector_reports" / "summary.json"
BUILD_HELPER_PATH = REPO_ROOT / "src" / "methods" / "fortran" / "build.py"

build_spec = importlib.util.spec_from_file_location(
    "optimization_bench_fortran_build",
    BUILD_HELPER_PATH,
)
build_module = importlib.util.module_from_spec(build_spec)
build_spec.loader.exec_module(build_module)


def _load_vector_summary(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        raise RuntimeError(f"Fortran vector summary not found: `{path}`.")
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default=str(VECTOR_SUMMARY_PATH))
    parser.add_argument("--build-name")
    parser.add_argument("--library-path")
    parser.add_argument("--latest", action="store_true")
    args = parser.parse_args()

    asm_records = build_module.inspect_fortran_assembly_records(
        _load_vector_summary(Path(args.summary)),
        build_name=args.build_name,
        library_path=args.library_path,
        latest=args.latest,
    )
    replace_libraries = {
        str(record.get("library_path", ""))
        for record in asm_records
        if record.get("library_path")
    }
    summary_output_path = build_module.write_fortran_assembly_summary(
        asm_records,
        replace_libraries=replace_libraries,
    )
    print(
        f"Wrote {len(asm_records)} Fortran assembly rows to "
        f"{summary_output_path.relative_to(REPO_ROOT)}"
    )


if __name__ == "__main__":
    main()
