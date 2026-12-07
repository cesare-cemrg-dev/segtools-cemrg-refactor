"""
Select a clipping plane in an image segmentation.
"""

import numpy as np

from segtools.vtkcompat import vtk
from segtools import vtknumpy
from segtools import image
from segtools.polydata import tools as pdtools

def clipselect(vtkimage, clip_labels=[]):

    # Get unique image labels
    labels = np.unique(vtknumpy.vtkimage_to_numpy(vtkimage))
    
    clip_polydata  = []
    other_polydata = []

    # Build polydata for each label
    for l in labels:

        if l == 0:
            # Skip zero label
            continue

        # Get binary of this label
        binary = image.eq(vtkimage, l)
        # Make a polydata
        pdata = image.discrete_marching_cubes(binary)
        
        # Sort by in-clip or not
        if l in clip_labels:
            clip_polydata.append(pdata)
        else:
            other_polydata.append(pdata)

    # If no clip labels were given, make all clip labels
    if len(clip_labels) == 0:
        clip_polydata  = other_polydata
        other_polydata = []
    
    # Merge clip data
    if len(clip_polydata) == 0:
        raise Exception('no polydata loaded')
    else:
        clip_polydata = pdtools.combine(clip_polydata)
    
    # Merge other data
    if len(other_polydata) == 0:
        other_polydata = None
    else:
        other_polydata = pdtools.combine(other_polydata)

    # Create clipping plane
    clipping_plane = vtk.vtkPlane()
    
    # Clip forward
    forward_clipper = vtk.vtkClipPolyData()
    forward_clipper.SetInputData(clip_polydata)
    forward_clipper.SetClipFunction(clipping_plane)
    
    forward_mapper = vtk.vtkPolyDataMapper()
    forward_mapper.SetInputConnection(forward_clipper.GetOutputPort())
    
    forward_actor = vtk.vtkLODActor()
    forward_actor.SetMapper(forward_mapper)
    forward_actor.VisibilityOn()
    forward_actor.GetProperty().SetColor(0, 1, 0) # Green
    
    # Clip backward
    backward_clipper = vtk.vtkClipPolyData()
    backward_clipper.SetInputData(clip_polydata)
    backward_clipper.SetClipFunction(clipping_plane)
    backward_clipper.InsideOutOn()
    
    backward_mapper = vtk.vtkPolyDataMapper()
    backward_mapper.SetInputConnection(backward_clipper.GetOutputPort())
    
    backward_actor = vtk.vtkLODActor()
    backward_actor.SetMapper(backward_mapper)
    backward_actor.VisibilityOn()
    
    actors = [forward_actor, backward_actor]
    
    # Non-clipped data
    if other_polydata is not None:
    
        other_mapper = vtk.vtkPolyDataMapper()
        other_mapper.SetInputData(other_polydata)
    
        other_actor = vtk.vtkLODActor()
        other_actor.SetMapper(other_mapper)
        other_actor.VisibilityOn()
        other_actor.GetProperty().SetColor(1.0, 83./255, 86./255) # Red
        other_actor.GetProperty().SetOpacity(0.3)
    
        actors.append(other_actor)
    
    # Create the RenderWindow, Renderer and both Actors
    ren = vtk.vtkRenderer()
    renWin = vtk.vtkRenderWindow()
    renWin.AddRenderer(ren)
    iren = vtk.vtkRenderWindowInteractor()
    iren.SetRenderWindow(renWin)

    # Add text
    title = vtk.vtkCornerAnnotation()
    title.SetText(2, "\n   Select clipping plane:")
    title.SetLinearFontScaleFactor(7)
    #title.GetTextProperty().BoldOn()
    ren.AddViewProp(title)

    status = vtk.vtkCornerAnnotation()
    ren.AddViewProp(status)
    
    # The callback function
    def callback(obj, event=None):
        
        # Update the clipping plane
        obj.GetPlane(clipping_plane)
        
        # Get the origin and normal
        origin = clipping_plane.GetOrigin()
        normal = clipping_plane.GetNormal()

        # Update the caption
        tpl = ("Origin: [{0[0]:.3f}, {0[1]:.3f}, {0[2]:.3f}]\n"
               "Normal: [{1[0]:.3f}, {1[1]:.3f}, {1[2]:.3f}]")
        status.SetText(1, tpl.format(origin, normal))
    
    # Associate the line widget with the interactor
    planeWidget = vtk.vtkImplicitPlaneWidget()
    planeWidget.SetInteractor(iren)
    
    planeWidget.SetInputData(clip_polydata)
    planeWidget.SetPlaceFactor(1.25)
    planeWidget.PlaceWidget()
    
    bounds = clip_polydata.GetBounds()
    clip_centre = (np.array(bounds[::2]) + np.array(bounds[1::2]))/2
    planeWidget.SetOrigin(*clip_centre)
    planeWidget.SetNormal(0, 0, 1)
    
    planeWidget.OutlineTranslationOff()
    planeWidget.AddObserver("InteractionEvent", callback)
    
    # Initialise
    planeWidget.On()
    callback(planeWidget)
    
    # Add actors
    for act in actors:
        ren.AddActor(act)
    
    # Add the actors to the renderer, set the background and size
    renWin.SetSize(800, 600)
    ren.SetBackground(81./255, 87./255, 110./255) # Paraview navy
    
    # Change to trackball style of interaction
    iren.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
    
    # Start interaction.
    iren.Initialize()
    renWin.Render()
    iren.Start()

    # Get selected plane
    origin = np.array(clipping_plane.GetOrigin())
    normal = np.array(clipping_plane.GetNormal())

    return origin, normal
