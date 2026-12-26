#!/usr/bin/env python3
"""Entrypoint for the sliding 15-puzzle solver; logic lives in solver.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from solver import entrypoint

if __name__ == "__main__":
    entrypoint()
