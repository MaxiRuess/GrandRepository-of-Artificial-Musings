"""Tiny helper for authoring notebooks as Python lists of cells."""
import os
from pathlib import Path

import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

REPO = Path(__file__).resolve().parents[2]
FOLDER = "notebooks/02_Architectures/Attention_Variants"


class Notebook:
    def __init__(self, filename):
        self.filename = filename
        self.cells = []
        self.md(f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
                f"(https://colab.research.google.com/github/MaxiRuess/DeepLearning_101/blob/main/{FOLDER}/{filename})")

    def md(self, text):
        self.cells.append(new_markdown_cell(text.strip("\n")))

    def code(self, text):
        self.cells.append(new_code_cell(text.strip("\n")))

    def setup(self, extra_imports=""):
        self.code(f'''
import sys, os

# In Colab, clone the repo so local imports (src/) work
if "google.colab" in str(get_ipython()):
    if not os.path.exists("/content/DeepLearning_101"):
        !git clone --depth 1 https://github.com/MaxiRuess/DeepLearning_101.git /content/DeepLearning_101
    os.chdir("/content/DeepLearning_101/{FOLDER}")
    sys.path.insert(0, "/content/DeepLearning_101")
else:
    sys.path.insert(0, os.path.abspath('../../..'))

import inspect
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from src.utils.device import set_seed
{extra_imports.strip()}

set_seed(42)
print(f"PyTorch version: {{torch.__version__}}")
''')

    def save(self):
        nb = new_notebook(cells=self.cells)
        nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
        nb.metadata["language_info"] = {"name": "python"}
        # NB_OUT redirects the output, e.g. to compare against the notebooks in the repo
        path = Path(os.environ.get("NB_OUT", REPO / FOLDER)) / self.filename
        nbformat.write(nb, path)
        print("wrote", path)
