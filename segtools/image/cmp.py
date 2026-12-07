
from segtools.vtkcompat import vtk

def eq(vtkimg, value, true=1, false=0):
    thres = vtk.vtkImageThreshold()
    thres.SetInputData(vtkimg)
    thres.SetInValue(true)
    thres.SetOutValue(false)
    thres.ThresholdBetween(value, value)
    thres.Update()
    return thres.GetOutput()

def neq(vtkimg, value, true=1, false=0):
    return eq(vtkimg, value, false, true)
    
def and_(vtkimg1, vtkimg2):
    logic = vtk.vtkImageLogic()
    logic.SetInput1Data(vtkimg1)
    logic.SetInput2Data(vtkimg2)
    logic.SetOperationToAnd()
    logic.SetOutputTrueValue(1)
    logic.Update()
    return logic.GetOutput()    

def or_(vtkimg1, vtkimg2):
    logic = vtk.vtkImageLogic()
    logic.SetInput1Data(vtkimg1)
    logic.SetInput2Data(vtkimg2)
    logic.SetOperationToOr()
    logic.SetOutputTrueValue(1)
    logic.Update()
    return logic.GetOutput()

def in_(vtkimg, labels):
    # First label
    out = eq(vtkimg, labels[0])
    # Combine remaining
    for l in labels[1:]:
        in_label = eq(vtkimg, l)
        out = or_(out, in_label)
    return out
