from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.methods.python.numba_asm import inspect_numba_assembly  # noqa: E402


def main() -> None:
    reports, written_paths = inspect_numba_assembly()
    print("\n\n".join(reports))
    print("\n[assembly files]")
    for output_path in written_paths:
        print(f"  {output_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
