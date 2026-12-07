
import numpy as np
from vtk.util import numpy_support as vtknp
from segtools.polydata.render import extract_contours_line_walk
from segtools.vtkcompat import vtk

def _polygon_from_indices(*indices):
    poly = vtk.vtkPolygon()
    poly.GetPointIds().SetNumberOfIds(len(indices))
    for i, idx in enumerate(indices):
        poly.GetPointIds().SetId(i, idx)
    return poly

def slice(polydata, origin=(0.,0.,0.), normal=(0.,0.,1.)):
    """
    Slice a 2D vtkPolydata with a plane to get a contour.
    """

    plane = vtk.vtkPlane()
    plane.SetOrigin(*origin)
    plane.SetNormal(*normal)

    cutter = vtk.vtkCutter()
    cutter.SetInputData(polydata)
    cutter.SetCutFunction(plane)
    cutter.GenerateValues(1, 0., 0.)

    cln = vtk.vtkCleanPolyData()
    cln.SetInputConnection(cutter.GetOutputPort())
    cln.Update()

    return cln.GetOutput()

def slice_shapely_polygons(slice_polydata):

    vtkpts = slice_polydata.GetPoints()
    assert vtkpts is not None, 'plane probably did not intersect surface'

    points = vtknp.vtk_to_numpy(vtkpts.GetData())
    edges  = vtknp.vtk_to_numpy(slice_polydata.GetLines().GetData())

    # Reshape edges for convenience
    edges.shape = (len(edges)//3, 3)
    # Drop first column
    edges = edges[:,1:]

    dz = max(points[:,2].max() - points[:,2].min(), 1)
    zmid = (points[:,2].min() + points[:,2].max())/2

    paths = extract_contours_line_walk(points, edges, zmid, dz*100, 1)[0]

    path0 = points[paths[0], :-1]
    path1 = points[paths[1], :-1]
    
    if path0[:,0].max() > path1[:,0].max():
        outer, inner = path0, path1
    else:
        outer, inner = path1, path0

    from shapely.geometry import Polygon
    from shapely.geometry.polygon import orient
    
    poly = Polygon(outer, [inner])
    
    return orient(poly)

def extrude(polydata, zlower, zupper):
    """
    Form a surface mesh from the extrusion of 2 1D contours.
    """

    # Get points and lines from vtk object
    points = vtknp.vtk_to_numpy(polydata.GetPoints().GetData())
    edges  = vtknp.vtk_to_numpy(polydata.GetLines().GetData())
    npoints = points.shape[0]

    # Reshape edges for convenience
    edges.shape = (len(edges)//3, 3)
    # Drop first column
    edges = edges[:,1:]

    # Generate new points
    newpts = vtk.vtkPoints()
    newpts.SetNumberOfPoints(npoints * 2)
    npnewpts = vtknp.vtk_to_numpy(newpts.GetData())

    # Copy in offset points
    npnewpts[:npoints,:] = points
    npnewpts[:npoints,2] = zlower
    npnewpts[npoints:,:] = points
    npnewpts[npoints:,2] = zupper
    newpts.Modified()

    # Extract contours   
    contours = extract_contours_line_walk(points, edges, 0, 1, 1)

    # Should be one z coordinate
    assert len(contours) == 1
    contours = contours[0]

    # Should be two contours
    assert len(contours) == 2, 'wrong num contours - maybe wrong tissue tags?'

    # Make numpy arrays
    contour1 = np.array(contours[0])
    contour2 = np.array(contours[1])

    polys = vtk.vtkCellArray()

    # Mesh the sides
    for i1, i2 in zip(contour1[:-1], contour1[1:]):
        idx = [i1, i2, i2+npoints, i1+npoints]
        polys.InsertNextCell(_polygon_from_indices(*idx))

    for i1, i2 in zip(contour2[:-1], contour2[1:]):
        idx = [i1, i2, i2+npoints, i1+npoints]
        polys.InsertNextCell(_polygon_from_indices(*idx))

    # Mesh the top and bottom

    # Get the centroid
    centre = points.sum(axis=0) / points.shape[0]
    # Get positions relative to centre
    diff = points - centre
    # Get angle of points
    angle = np.arctan2(diff[:,1], diff[:,0])
    
    # Ensure that angle is generally increasing
    c1_angle_diff = angle[contour1[1:]] - angle[contour1[:-1]]
    if (c1_angle_diff > 0).sum() < len(contour1) // 2:
        contour1 = contour1[::-1]

    c2_angle_diff = angle[contour2[1:]] - angle[contour2[:-1]]
    if (c2_angle_diff > 0).sum() < len(contour2) // 2:
        contour2 = contour2[::-1]

    # Rearrange so that first is closest to angle zero

    # Check assumption
    assert contour1[0] == contour1[-1]
    assert contour2[0] == contour2[-1]

    # Drop last (repeated) point
    contour1 = contour1[:-1]
    contour2 = contour2[:-1]

    # Work out starting point
    c1_start = np.abs(angle[contour1]).argmin()
    c2_start = np.abs(angle[contour2]).argmin()

    # Roll array to desired starting point
    contour1 = np.roll(contour1, -c1_start)
    contour2 = np.roll(contour2, -c2_start)

    # Reintroduce repeated index, plus one more for simpler algorithm below
    contour1 = np.concatenate((contour1, contour1[:2]))
    contour2 = np.concatenate((contour2, contour2[:2]))


    c1_iter = iter(contour1[::1])
    c2_iter = iter(contour2[::1])

    ic1 = next(c1_iter)
    ic2 = next(c2_iter)

    nextc1 = next(c1_iter)
    nextc2 = next(c2_iter)

    takec1 = lambda c1,c2: np.cross(diff[c1], diff[c2])[2] > 0

    while True:
        try:
            if takec1(nextc1, nextc2):
                tri = np.array([ic1, ic2, nextc1])
                ic1 = nextc1
                nextc1 = next(c1_iter)
            else:
                tri = np.array([ic1, ic2, nextc2])
                ic2 = nextc2
                nextc2 = next(c2_iter)
        except StopIteration:
            break
        
        # Add bottom triangle
        polys.InsertNextCell(_polygon_from_indices(*tri))

        # Add top triangle
        polys.InsertNextCell(_polygon_from_indices(*(tri + npoints)))
    
    # Create new polydata
    newpolydat = vtk.vtkPolyData()
    newpolydat.SetPoints(newpts)
    newpolydat.SetPolys(polys)

    return newpolydat
