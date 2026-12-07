
import os
import numpy as np
from vtk.util import numpy_support as vtknp
from segtools.vtkcompat import vtk
from segtools import vtknumpy
from segtools import carp

def read(filename):

    carppts  = None
    carpsurf = None

    for part in filename.split('|'):
        if part.endswith('.vtk'):
            return read_vtk(filename)
        elif part.endswith('.stl'):
            return read_stl(filename)
        elif part.endswith('.off'):
            return read_off(filename)
        elif part.endswith('.pts'):
            carppts = part
        elif part.endswith('.surf'):
            carpsurf = part

    if carppts is not None and carpsurf is not None:
        return read_carp(carppts, carpsurf)

    raise Exception('Unsupported file type "{}"'.format(filename))

def read_vtk(filename):

    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(filename)

    if not reader.IsFilePolyData():
        raise Exception('{} is not a vtkPolyData file'.format(filename))

    reader.Update()
    return reader.GetOutput()

def read_stl(filename):
    reader = vtk.vtkSTLReader()
    reader.SetFileName(filename)
    reader.Update()
    return reader.GetOutput()

def read_carp(pts_filename, surf_filename):
    """
    Read a CARP .pts and .surf as a polydata.
    """

    # Load the points
    pts = carp.read_carppts_numpy(pts_filename)

    # Load the surface
    surf = carp.read_carpsurf_numpy(surf_filename)

    # Assemble polydata
    polydat = vtk.vtkPolyData()
    polydat.SetPoints(vtknumpy.numpy_to_vtkpoints(pts))
    polydat.SetPolys(vtknumpy.numpy_to_vtkcellarray(surf))

    return polydat

def read_off(filename):

    with open(filename) as fp:

        # Read header
        line = ' '
        while len(line) > 0:
            line = fp.readline()
            if line.strip().upper() == 'OFF':
                continue
            elif len(line.strip()) > 0:
                npts, nelem, nedge = [int(v) for v in line.split()]
                break

        # Read points
        pdat = np.array([[float(v) for v in fp.readline().split()]
                         for i in range(npts)])
        pts = vtknumpy.numpy_to_vtkpoints(pdat)

        # Read elements
        polys = vtk.vtkCellArray()

        line = fp.readline()

        while len(line) > 0:

            data = [int(v) for v in line.split()]
            assert data[0] == (len(data) - 1)

            poly = vtk.vtkPolygon()
            pids = poly.GetPointIds()

            pids.SetNumberOfIds(data[0])
            for i, idx in enumerate(data[1:]):
                pids.SetId(i, idx)

            polys.InsertNextCell(poly)

            line = fp.readline()

    # Assemble polydata
    polydat = vtk.vtkPolyData()
    polydat.SetPoints(pts)
    polydat.SetPolys(polys)

    return polydat

def write(polydata, filename, binary=True):

    written = False

    for part in filename.split('|'):
        if filename.endswith('.vtk'):
            write_vtk(polydata, part, binary=binary)
            written = True
        elif part.endswith('.stl'):
            write_stl(filename)
            written = True
        elif filename.endswith('.off'):
            write_off(polydata, part)
            written = True
        elif part.endswith('.pts'):
            write_carppts(polydata, part)
            written = True
        elif part.endswith('.surf'):
            write_carpsurf(polydata, part)
            written = True
        elif part.endswith('.elem'):
            write_carpsurfmesh(polydata, part)
            written = True

    if not written:
        raise Exception('Unsupported file type "{}"'.format(filename))

def write_vtk(polydata, filename, binary=True):
    writer = vtk.vtkPolyDataWriter()
    writer.SetInputData(polydata)
    if binary:
        writer.SetFileTypeToBinary()
    else:
        writer.SetFileTypeToASCII()
    writer.SetFileName(filename)
    writer.Write()

def write_stl(polydata, filename, binary=True):
    writer = vtk.vtkSTLWriter()
    writer.SetInputData(polydata)
    if binary:
        writer.SetFileTypeToBinary()
    else:
        writer.SetFileTypeToASCII()
    writer.SetFileName(filename)
    writer.Write()

def write_carppts(polydata, filename):
    """
    Write points from polydata as CARP pts file.
    """

    points = vtknp.vtk_to_numpy(polydata.GetPoints().GetData())
    carp.write_carppts_numpy(points, filename)

def write_carpsurf(polydata, filename):
    """
    Write polydata connectivity as CARP surf file.

    WARNING: Assumes polydata is triangles.
    """

    tris = vtknp.vtk_to_numpy(polydata.GetPolys().GetData())
    tris = tris.reshape(int(len(tris)/4), 4)[:,1:]

    carp.write_carpsurf_numpy(tris, filename)

def write_carpsurfmesh(polydata, filename):
    """
    Write polydata connectivity as CARP surf file.

    WARNING: Assumes polydata is triangles.
    """

    tris = vtknp.vtk_to_numpy(polydata.GetPolys().GetData())
    tris = tris.reshape(int(len(tris)/4), 4)[:,1:]

    points = vtknp.vtk_to_numpy(polydata.GetPoints().GetData())

    carp.write_carpsurf_numpy(tris, filename)
    pts_file = os.path.splitext(filename)[0] + ".pts"
    carp.write_carppts_numpy(points, pts_file)


def write_off(polydata, filename):

    # Determine information for header
    npts = polydata.GetNumberOfPoints()
    nfce = polydata.GetNumberOfCells()

    exedge = vtk.vtkExtractEdges()
    exedge.SetInputData(polydata)
    exedge.Update()
    nedg = exedge.GetOutput().GetLines().GetNumberOfCells()

    with open(filename, 'w') as fp:

        # Header
        fp.write('OFF\n')
        fp.write('{} {} {}\n'.format(npts, nfce, nedg))

        # Points
        for i in range(npts):
            fp.write('{0[0]} {0[1]} {0[2]}\n'.format(polydata.GetPoint(i)))

        # Polygons
        for i in range(nfce):
            cell = polydata.GetCell(i)
            fp.write('{}'.format(cell.GetNumberOfPoints()))
            for j in range(cell.GetNumberOfPoints()):
                fp.write(' {}'.format(cell.GetPointId(j)))
            fp.write('\n')
