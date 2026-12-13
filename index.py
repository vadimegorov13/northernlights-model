"""Entrypoint for Vercel: the Flask app in src/app.py (see README, "Hosting")."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
os.environ.setdefault('WARM_UP', '0')  # a function starts on demand; the first request fetches NOAA itself

from app import app  # noqa: E402,F401
