"""Start the solver and open it in the browser:   solver/.venv/bin/python solver/start.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == '__main__':
    from gr.server import main
    main(browser='--no-browser' not in sys.argv)
