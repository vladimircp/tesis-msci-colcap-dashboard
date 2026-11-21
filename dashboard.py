"""Punto de entrada en Streamlit Cloud: ejecuta el nuevo dashboard (webapp/app.py)."""
import runpy
import sys
from pathlib import Path

WEBAPP = Path(__file__).resolve().parent / "webapp"
sys.path.insert(0, str(WEBAPP))
runpy.run_path(str(WEBAPP / "app.py"), run_name="__main__")
