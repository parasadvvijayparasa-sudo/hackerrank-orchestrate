"""Thin launcher so `python code/main.py` runs the modular `src.main` CLI."""

from src.main import main

if __name__ == "__main__":
    raise SystemExit(main())
