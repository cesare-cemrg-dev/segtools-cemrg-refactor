# Provenance and build

## Where this copy comes from

- Copied from another machine (by Cesare Corrado). No record of the original
  repository, author or licence: possibly Jose Alonso Solis Lemus's refactor
  of an older segtools, but this is not confirmed. Do not publish or share
  outside the lab until the origin and licence are known.
- The `.gitignore` (which ignores `CLAUDE.md` and `.claude/`) shows it was in a
  git repository before. `CLAUDE.md` is kept here on purpose: it is the only
  record of the refactor goals (Python 3.10+, VTK 9).
- First commit here: 2026-12-07, the files as they were on disk. Last source
  file change on disk: 2026-07-17 (`segtools/` subfolders touched 2025-11-25
  by the build).

## Environment it runs in (bioeng506-pc, 2026-12-07)

Python 3.10.21, vtk 9.7.2, numpy 2.2.6, scipy 1.15.3, pynrrd 1.1.4,
SimpleITK 2.5.8. Installed editable in `.venv` (not in git).

## Build (reconstructed from setup.py / CLAUDE.md, not yet re-tested)

    python3.10 -m venv .venv
    source .venv/bin/activate
    pip install numpy scipy vtk pynrrd SimpleITK
    pip install -e .          # compiles the C extensions (needs gcc, zlib, OpenMP)

cemrg-bivbuilder uses it through `segtools_dir: <this folder>` in config.yaml
(it sources `.venv/bin/activate` and runs `bin/segsmooth`).
