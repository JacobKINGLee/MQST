"""Local imports only. Import numerical libraries before torch on Windows."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for path in (ROOT / '.local_deps', ROOT / 'vendor/Time-Series-Library', ROOT / 'core'):
    sys.path.insert(0, str(path))
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import pywt
import torch
