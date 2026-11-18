# Attention Variants notebook generators

The six notebooks in `notebooks/02_Architectures/Attention_Variants/` were written as Python
scripts, one per notebook, and can be regenerated from them.

- `nbbuild.py`: small helper (Colab badge, setup cell, save)
- `build_01.py` ... `build_06.py`: one script per notebook
- `nb06_*.md`: the prose sections of notebook 06, which quote numbers from `results/`

Regenerate and execute one notebook, from this folder:

```bash
python build_05.py
jupyter nbconvert --to notebook --execute --inplace ../../notebooks/02_Architectures/Attention_Variants/05_Hybrid_Linear_Attention.ipynb
```

A build **overwrites** the notebook and drops its outputs, so it has to be executed afterwards.
If a notebook is edited by hand, make the same change in its script, otherwise the next build
undoes it. To check for drift without touching the repo, set `NB_OUT=/some/tmp/dir` and compare.
