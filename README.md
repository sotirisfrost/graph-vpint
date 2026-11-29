# Graph VPint

### Urban Computing 2026-2027, Group 4: Sotiris Gypsiotis, Sude Şahin.
--------------------------------------------------

Extending VPint ([Arp et al., 2022](https://link.springer.com/article/10.1007/s10618-022-00843-2)) from grids to graphs, so it can interpolate missing values at irregular point locations directly instead of gridding the data first.

## Data

We use the UK Department for Transport road traffic counts for the London region. See [`data/README.md`](data/README.md) for what to download and where to put it, and [`notebooks/01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb) for why we chose London.

## Setup

Python 3.11 (the original VPint code needs `numpy` 1.26, which does not support Python 3.13+).

```bash
python -m venv .venv
source .venv/bin/activate # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` installs the original [VPint code](https://github.com/ADA-research/VPint) as a dependency, pinned to the paper version.

## Layout

| Folder | Contents |
|---|---|
| `data/` | Downloaded CSVs (not committed) and a README on where to get them |
| `notebooks/` | Data exploration |
| `graph_vpint/` | Our method: graph construction, propagation (SD-MRP, WP-MRP, WP-additive, road-aware), tuning, convergence check (spectral radius), masks, paired tests |
| `baselines/` | Feature alone, IDW, kriging, same-road mean |
| `experiments/prepare/` | Loading the London points, the shared test and tuning masks, the pilot split for the grid comparison |
| `experiments/evaluate/` | Tuning the settings, the main run on the test masks, the walk-length check, the neighbour correlation, the error diagnosis, the convergence check, the graph sensitivity (RQ3) |
| `experiments/` | `plot_shared_masks.py`: figures, `export_tables.py`: tables for the report |
| `masks/` | Shared test masks, tuning masks and the pilot split |
| `results/results_637/` | Main results on the 637 count points measured on their own link (tuning, figures) |
| `results/results_709/` | Sensitivity run on all 709 counted points |
| `tests/` | Unit tests |

## Running

Run everything from the repository root, as modules:

```bash
python -m experiments.prepare.make_masks # shared test masks (seeds 0-9)
python -m experiments.evaluate.tune_settings sd_road # one family of settings on the tuning masks (wp_road, ra_road, sd_knn, idw, kriging)
python -m experiments.evaluate.tune_settings # tuning summary
python -m experiments.evaluate.run_shared_masks # main run on test masks with tuned settings
python -m experiments.evaluate.run_shared_masks 709 # same run on all 709 counted points (sensitivity, results_709)
python -m experiments.prepare.make_pilot # pilot split and our predictions on it (grid comparison)
python -m experiments.evaluate.neighbour_correlation # how similar neighbours are (straight line vs same road)
python -m experiments.evaluate.diagnose_errors # where the errors come from (named roads vs "U"/"C" labels) on tuning masks
python -m experiments.evaluate.convergence_check # spectral radius vs actual convergence (30 x 30 grid and 60 test masks)
python -m experiments.evaluate.graph_sensitivity # SD and road-aware on symmetric/mutual k = 4, 8, 16 vs the road graph, plus unreachable points per graph (RQ3)
python -m experiments.evaluate.walk_length_check 5 # clustered masks with 5-step walks (also 10 and 25; no number = summary; add 709 at the end for all counted points)
python -m experiments.plot_shared_masks # make figures (add 709 for the figures of all counted points)
python -m experiments.export_tables # every results table as CSV and LaTeX (results_*/tables), with MAE in vehicles per day next to log MAE
python -m pytest tests # unit tests (the comparisons with the original VPint need the pinned VPint package)
```

## Licence

GPL-3.0, because we build on the GPL-3.0 VPint code. The DfT data is under the Open Government Licence v3.0.
