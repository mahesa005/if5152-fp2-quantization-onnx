"""Build notebooks/fp2_quantization.ipynb from notebooks/fp2_quantization.py.

Cells are separated by lines starting with "# %%". "# %% [markdown]" cells hold markdown
written as "# " comments. Usage: python tools/py_to_ipynb.py
"""
from pathlib import Path

import nbformat

import sys

root = Path(__file__).resolve().parent.parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "notebooks" / "fp2_quantization.py"
dst = src.with_suffix(".ipynb")

cells, kind, lines = [], None, []


def flush():
    text = "\n".join(lines).strip("\n")
    if kind == "markdown":
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
        cells.append(nbformat.v4.new_markdown_cell(text))
    elif kind == "code" and text:
        cells.append(nbformat.v4.new_code_cell(text))


for line in src.read_text(encoding="utf-8").splitlines():
    if line.startswith("# %%"):
        flush()
        kind, lines = ("markdown" if "[markdown]" in line else "code"), []
    else:
        lines.append(line)
flush()

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbformat.write(nb, dst)
print(f"wrote {dst} ({len(cells)} cells)")
