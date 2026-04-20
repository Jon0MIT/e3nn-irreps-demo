# e3nn irreps demo notebook

This project creates an interactive Jupyter notebook that visualizes how `l=0,1,2` irreps for a single atom can be viewed as spherical fields and how those blocks transform under rotation.

## What is inside

- `irreps_demo.ipynb` — interactive notebook with `ipywidgets`
- `demo_utils.py` — helper functions used by the notebook
- `pyproject.toml` — managed by `uv`

## Environment

This project uses `uv`.

Global PyTorch check before install:
- checked `python3`, `python3.11`, and `python3.13`
- no global `torch` or `e3nn` install was present
- so a project-local environment was created with `uv`

## Run

```bash
cd /home/pn/e3nn_irreps_demo
uv sync
uv run jupyter lab
```

Then open `irreps_demo.ipynb`.

## Notes

- The notebook is CPU-friendly and does not assume CUDA.
- It demonstrates blockwise rotation behavior for `1x0e + 1x1o + 1x2e`.
- The final section builds those features from a toy neighbor geometry and checks equivariance numerically.

