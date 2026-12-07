# segtools

Tools for processing image segmentations for cardiac modelling (CARP/Tarantula
workflows): image type conversion, segmentation smoothing/upsampling, valve
plane generation at label interfaces, and apical-basal axis estimation via PCA.

## Session Context

Active goal: refactor this library to run on current Python (3.10+) and VTK
(9.x). The codebase was last touched in 2022 and targets Python 2/3 and VTK
5/6. Key migration hotspots are catalogued under "Refactor targets" below.

## Build, install, run

The package mixes pure-Python modules with C extensions (some using OpenMP).

- Build C extensions in place: `python3 setup.py build`
- Dev install (Python edits live, extensions need rebuild): `pip install -e .`
- Extensions are built into `segtools.exten` (`voxio`, `remap`, `valves`,
  `dilate`, `clip`, `cushion`). `voxio` links `-lz`; the OpenMP ones use
  `-std=c99 -fopenmp -lgomp`.
- CLI tools live in `bin/` (installed via `scripts=glob('bin/*')`). Add `bin/`
  to `$PATH` to use them. Each is a thin argparse wrapper over `segtools`.
- Optional runtime dep: SimpleITK (used for some IO paths).

Clean stale builds before reinstalling: `rm -r build segtools.egg-info`.

## Architecture

- `segtools/` — library logic (stateless transforms over numpy/vtk data).
  - `image/` — image IO, slicing, contouring, comparison, numpy bridging.
  - `polydata/` — surface mesh processing: smoothing, slicing, rendering,
    segmentation-to-surface, file IO.
  - `vtkcompat.py` / `vtknumpy.py` — VTK version shims and numpy<->vtk bridge.
  - `carp.py`, `pca.py`, `clipselect.py`, `mesh3d.py`, `convert.py`,
    `operators.py`, `cmdline.py` — domain logic and shared argparse groups.
- `src/` — C extension sources (`voxio.c` handles the Tarantula `.vox` format).
- `bin/` — user-facing executables; orchestration only, delegate to `segtools`.
- `doc/` — Sphinx docs (bundled bootstrap theme).

## Refactor targets (Python/VTK modernisation)

- **vtkcompat.py** is the crux of the VTK migration. It monkey-patches every
  vtk class to remap VTK6 `SetInputData`/`AddInputData`/`SetSourceData` back to
  VTK5 `SetInput`/`AddInput` *only when `VTK_MAJOR_VERSION < 6`*. On VTK 9 the
  patch is a no-op and current call sites already use the VTK6+ API, so verify
  before deleting — but the class-rewriting loop is fragile and a candidate for
  removal once a minimum VTK 9 is fixed.
- **Mixed shebangs**: `bin/` has 17 `python3`, 7 `python2`, 1 bare `python`.
  All must become `python3` and the Python 2 idioms in their logic fixed.
- **Python 2 idioms** to purge: `xrange`, `iteritems`/`itervalues`/`has_key`,
  and `print` statements. Confirmed in `segtools/pca.py`,
  `segtools/polydata/process_files.py`, `segtools/polydata/smooth.py`, and
  several `bin/` scripts. Grep the whole tree before declaring done.
- **setup.py** uses `numpy.get_include()` at import time; building against
  modern numpy may require fixing C-extension deprecated array API usage in
  `src/*.c`. `setup.py develop` is referenced in the README — prefer
  `pip install -e .`.

## Gotchas

- `vtkImageDataMod.StoreReference` (vtknumpy.py) deliberately holds a Python
  reference to keep numpy-backed VTK arrays from being garbage collected. Do
  not "clean up" these references — dropping them causes use-after-free crashes.
- `vtkimage_to_numpy` assumes single-array grayscale images and reorders axes
  (reshape reversed dims then `.T`) so voxel (0,0,0) sits at the origin in a
  right-handed frame. Preserve this convention when touching IO.
- README install instructions are outdated (reference `vtk6`, `python-vtk6`,
  Python 2.7 build paths); do not treat them as current.
