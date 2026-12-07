# segtools

This project contains a number of tools for the processing of image
segmentations and related tasks. These tasks include but are not limited to:

* Image type conversion (including to vox format for use in Tarantula)
* Segmentation smoothing and upsampling
* Valve plane generation at segmentation label interfaces
* Apical-basal direction estimation using principal component analysis of the
  LV cavity

Many more intensive parts of these tasks are implemented as Python C
extensions, at times including parallel processing using OpenMP. The package
must therefore be built (compiled) as part of installation, as described below.

> Requires **Python ≥ 3.10** and **VTK ≥ 9**. The reference environment is the
> repository `Dockerfile` (Ubuntu 22.04); the steps below mirror it exactly.

## 1. System dependencies

Building the six C extensions needs a C compiler, the Python headers, zlib, and
OpenMP (bundled with gcc). On Debian/Ubuntu:

```sh
sudo apt-get update
sudo apt-get install -y build-essential python3-dev python3-venv \
                        zlib1g-dev pkg-config libcairo-dev
```

`libcairo-dev` is only needed for the optional **cairo** rendering backend (the
`[rendering]` extra below). Without it the package still builds and runs — the
rendering tools fall back to a VTK-only path (`--render-method vtk`).

## 2. Create a virtual environment

Install into an isolated virtualenv rather than the system Python:

```sh
python3 -m venv .venv
source .venv/bin/activate          # run this in every new shell
python --version                   # must be >= 3.10
pip install --upgrade pip setuptools wheel
```

## 3. Install segtools (editable)

From the repository root:

```sh
pip install -e '.[rendering]'      # with the cairo rendering backend
# or, without cairo:
pip install -e .
```

This compiles the six C extensions in place and pulls in the runtime
dependencies (`numpy`, `vtk>=9`, `scipy`, `simpleitk`, `pynrrd`; the
`[rendering]` extra adds `pycairo`).

The install is *editable*: changes to the Python sources take effect
immediately. After editing any C source under `src/`, re-run
`pip install -e .` to rebuild the extensions.

### Cleaning stale builds

If a previous build misbehaves, remove the artefacts and reinstall:

```sh
rm -rf build segtools.egg-info segtools/exten/*.so
pip install -e '.[rendering]'
```

## Alternative: Docker

The repository ships a `Dockerfile` that captures the full system + Python
environment. It creates and activates the virtualenv for you; you run the
editable install once inside the container:

```sh
docker build -t segtools-dev .
docker run -ti --rm --volume=/path/to/data:/data segtools-dev
# inside the container (the venv is already active on PATH):
pip install -e '.[rendering]'
```

## Usage

Once installed (with the virtualenv active), the tools in `bin/` are on your
`PATH` and can be called directly, e.g.:

```sh
segsmooth input_seg.nrrd output_seg.nrrd -l 1 -r 1 1 1
```

Run any tool with `--help` for its options. If cairo is not installed, add
`--render-method vtk` to the rendering tools (e.g. `segsmooth`) to use the
cairo-free backend.
