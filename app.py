"""Start the GUI from the project folder:

    streamlit run app.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)                     # every path in the project is relative to this folder
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gui.app import main  # noqa: E402

main()
