
import numpy as np
from segtools.vtkcompat import vtk
from vtk.util import numpy_support as vtknp

def show(polydata):
    """
    Display a vtkPolyData in a vtk window.
    """

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(polydata)

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)

    renderer = vtk.vtkRenderer()
    renderWindow = vtk.vtkRenderWindow()
    renderWindow.AddRenderer(renderer)
    renderWindowInteractor = vtk.vtkRenderWindowInteractor()
    renderWindowInteractor.SetRenderWindow(renderWindow)
    renderer.AddActor(actor)
    renderer.SetBackground(0.5, 0.5, 0.5)
    renderWindow.Render()
    renderWindowInteractor.Start()
    
    renderWindowInteractor.GetRenderWindow().Finalize()
    renderWindowInteractor.TerminateApp()

    del renderWindow, renderWindowInteractor

def combine(polydata_list):
    """
    Combine a set of polydata objects.
    """

    append = vtk.vtkAppendPolyData()

    for polydata in polydata_list:
        append.AddInputData(polydata)

    append.Update()

    return append.GetOutput()

def extract_edges(polydata):
    """
    Extract all edges from a vtkPolydata.

    This function assumes all polygons in the polydata are triangles, and also
    includes any lines (useful when smoothing a 1D contour)
    """

    # Get data as numpy arrays 
    points = vtknp.vtk_to_numpy(polydata.GetPoints().GetData())
    tris = vtknp.vtk_to_numpy(polydata.GetPolys().GetData())
    edges = vtknp.vtk_to_numpy(polydata.GetLines().GetData())

    # Reshape, assuming all polygons are triangles
    tris  = tris.reshape(len(tris)//4, 4)
    edges = edges.reshape(len(edges)//3, 3)
    
    # Create list of all edges
    edges = np.concatenate((tris[:,1:3], tris[:,2:4],
                            tris[:,[3,1]], edges[:,1:]))
    edges.sort(axis=1) # Smaller index comes first
   
    # Get unique edges on triangles
    # Generate view on edges regarding each row as single item
    view = np.ascontiguousarray(edges) \
               .view(np.dtype((np.void,
                               edges.dtype.itemsize * edges.shape[1])))
    _, unique_indices = np.unique(view, return_index=True)
    unique_indices.sort()
    edges = edges[unique_indices, :]

    return points, edges, tris[:,1:]
