"""
vtkcompat

Historically this module remapped VTK6 method names back to VTK5 for old VTK
builds. The project now requires vtk>=9, so the shim is gone and this module
simply re-exports vtk as the project's single import point.
"""

import vtk  # noqa: F401  (re-exported)
