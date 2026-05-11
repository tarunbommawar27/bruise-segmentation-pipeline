#!/usr/bin/env python3
from pathlib import Path
import runpy


# This function opens the main status script using a repo-relative path.
def main():
    status_script = Path(__file__).resolve().parent / '10_status.py'
    runpy.run_path(str(status_script), run_name='__main__')


if __name__ == '__main__':
    main()
