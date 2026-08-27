# Target 4 RV phase-folded plot

This repository contains the code, input data, posterior samples, and rendered
figure for the target 4 radial-velocity phase-folded plot:

`target4_phase_folded_planet_quadratic.pdf`

## Reproduce the figure

Requires Python 3.10+ and the packages listed in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python plot_target4_phase_folded.py
```

The script reads the two RV tables and the posterior chain from `data/`, then
writes both the PDF and PNG outputs in the repository root.

## Included data

- `data/target4_MIKE.dat` and `data/target4_PFS.dat`: RV measurements and
  reported uncertainties.
- `data/result_target4_companion1.csv`: posterior samples used for the plotted
  Keplerian orbit.

The data are included to make this specific figure reproducible. Check the
upstream data source and its terms before reusing the measurements elsewhere.
