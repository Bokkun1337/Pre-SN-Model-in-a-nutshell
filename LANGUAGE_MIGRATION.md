# Language Migration Notes

## What Was Ported

`presn_three_zone_extended.py` now has a standalone C++ counterpart:

- [presn_three_zone_extended.cpp](/Users/kubo/Documents/Codex/2026-04-22-google-colab-python-pre-sn-si/presn_three_zone_extended.cpp)

This version:

- keeps the same toy-model equations and initial conditions
- removes Python, NumPy, SciPy, and Matplotlib dependencies
- integrates the 8-variable system with fixed-step RK4
- writes a trajectory CSV for later plotting

Build and run:

```bash
make presn_three_zone_extended_cpp
./presn_three_zone_extended_cpp
```

Optional arguments:

```bash
./presn_three_zone_extended_cpp <dt_internal_sec> <output_points> <csv_path>
```

Example:

```bash
./presn_three_zone_extended_cpp 10 1800 presn_cpp.csv
```

## Why C++ First

In this workspace, `clang++` is available, but `julia` is not currently installed. That makes C++ the practical path for a verified migration right now.

## Status Of `three_zone_presn_neutrino_v5.py`

`three_zone_presn_neutrino_v5.py` already has a C++ counterpart:

- [three_zone_presn_neutrino_v5.cpp](/Users/kubo/Documents/Codex/2026-04-22-google-colab-python-pre-sn-si/three_zone_presn_neutrino_v5.cpp)

That runner now uses the repo-local table assets together with the same fixed-step `RK4` branch integrator that is implemented in C++, so it no longer needs `sundials` or `MPI` just to build and run.

What still remains compared with the Python side is not the solver backend itself, but feature parity around newer experimental branches and follow-up model revisions.

## Historical Porting Notes

Early in the migration, `three_zone_presn_neutrino_v5.py` was harder to port directly because it depended on:

- `scipy.integrate.solve_ivp`
- `scipy.interpolate.RegularGridInterpolator`
- `npz` assets for EOS, weak rates, and ReacLib-derived tables

For that file, the clean migration order was:

1. Freeze table assets into C++-friendly text or binary tables.
2. Port the lookup/interpolation layer.
3. Port the quasi-static branch.
4. Port the dynamic branch and event logic.

If you want a fuller scientific-language migration beyond the current C++ `v5` runner, Julia is still a reasonable target for later EOS-heavy variants, because ODE solving and multidimensional interpolation map naturally from the SciPy-style structure.
