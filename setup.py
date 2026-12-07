from setuptools import setup, find_packages, Extension
from glob import glob
import os
import numpy

# Install only real files from bin/ as scripts; glob() also matches stray
# directories like bin/__pycache__, which build_scripts cannot copy.
scripts = [f for f in glob('bin/*') if os.path.isfile(f)]

setup(name='segtools',
      version='0.1.0',
      description='Collection of tools for manipulating segmentations',
      packages=find_packages(),
      scripts=scripts,
      python_requires='>=3.10',
      install_requires=[
          'numpy',
          'vtk>=9',
          'simpleitk',
          'scipy',
          'pynrrd',
      ],
      # pycairo needs system libcairo2-dev (sudo apt-get install libcairo2-dev)
      # and is only used by the polydata rendering tools; keep it optional so
      # the core package installs without that system dependency.
      extras_require={
          'rendering': ['pycairo'],
      },
      ext_package='segtools.exten',
      ext_modules=[Extension('voxio',
                             ['src/voxio.c'],
                             include_dirs=[numpy.get_include()],
                             extra_link_args=['-lz']),
                   Extension('remap',
                             ['src/remap.c'],
                             include_dirs=[numpy.get_include()]),
                   Extension('valves',
                             ['src/valves.c'],
                             include_dirs=[numpy.get_include()],
                             extra_compile_args=['-std=c99', '-fopenmp'],
                             extra_link_args=['-lgomp']),
                   Extension('dilate',
                             ['src/dilate.c'],
                             include_dirs=[numpy.get_include()],
                             extra_compile_args=['-std=c99', '-fopenmp'],
                             extra_link_args=['-lgomp']),
                   Extension('clip',
                             ['src/clip.c'],
                             include_dirs=[numpy.get_include()],
                             extra_compile_args=['-std=c99', '-fopenmp'],
                             extra_link_args=['-lgomp']),
                   Extension('cushion',
                             ['src/cushion.c'],
                             include_dirs=[numpy.get_include()],
                             extra_compile_args=['-std=c99', '-fopenmp'],
                             extra_link_args=['-lgomp'])])
