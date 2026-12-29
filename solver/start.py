"""Start the solver and open it in the browser:   solver/.venv/bin/python solver/start.py

--no-browser      do not open the browser
--host ADDRESS    listen on this address instead of 127.0.0.1; 0.0.0.0 only inside a container (see the Dockerfile)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == '__main__':
    from gr.server import main
    a = sys.argv[1:]
    host = a[a.index('--host') + 1] if '--host' in a and a.index('--host') + 1 < len(a) else '127.0.0.1'
    main(browser='--no-browser' not in a, host=host)
