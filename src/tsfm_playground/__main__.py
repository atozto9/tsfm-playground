"""``python -m tsfm_playground`` entry point.

Mirrors the ``tsfm-playground`` console script (``[project.scripts]``) but does NOT depend on that
script being on PATH -- so it works in any environment where the package is importable, including a
fresh host where ``pip install -e .`` put the console script in a bin dir that is not on PATH.
"""
from tsfm_playground.app import main

if __name__ == "__main__":
    main()
