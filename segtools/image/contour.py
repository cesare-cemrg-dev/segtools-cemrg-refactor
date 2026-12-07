from segtools.vtkcompat import vtk

def marching_cubes(vtkimg, thres=0.5):
    mc = vtk.vtkMarchingCubes()
    mc.SetInputData(vtkimg)
    mc.SetValue(0,thres)
    mc.SetComputeNormals(1)
    mc.SetComputeScalars(0)
    mc.Update()
    cpd = vtk.vtkCleanPolyData()
    cpd.SetInputConnection(mc.GetOutputPort())
    cpd.Update()
    polydata = cpd.GetOutput()
    return polydata
    
def discrete_marching_cubes(vtkimg, label=1):
    mc = vtk.vtkDiscreteMarchingCubes()
    mc.SetInputData(vtkimg)
    mc.SetValue(0,label)
    mc.SetComputeNormals(1)
    mc.SetComputeScalars(0)
    mc.Update()
    cpd = vtk.vtkCleanPolyData()
    cpd.SetInputConnection(mc.GetOutputPort())
    cpd.Update()
    polydata = cpd.GetOutput()
    return polydata

def marching_squares(vtkimg, thres=0.5):
    ms = vtk.vtkMarchingSquares()
    ms.SetInputData(vtkimg)
    ms.SetValue(0, thres)
    ms.Update()
    cpd = vtk.vtkCleanPolyData()
    cpd.SetInputConnection(ms.GetOutputPort())
    cpd.Update()
    polydata = cpd.GetOutput()
    return polydata
