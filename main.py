#!/usr/bin/env python3
"""Entrypoint: delegate to solver.py (A* + additive disjoint PDB)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from solver import main

if __name__ == "__main__":
    main()
