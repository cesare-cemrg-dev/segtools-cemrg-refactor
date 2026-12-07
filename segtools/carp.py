"""
Some utilities for dealing directly with CARP data (outside of VTK).
"""
import numpy as np

def read_carppts_numpy(filename):

    with open(filename) as fp:

        # Read header
        npts = int(fp.readline().strip())
        
        pts = np.loadtxt(fp)
    
    assert pts.shape[0] == npts
    assert pts.shape[1] == 3

    return pts

def read_carpsurf_numpy(filename):

    with open(filename) as fp:

        # Read header
        nsurf = int(fp.readline().strip())
        
        faces = []
        line = fp.readline()

        while len(line) > 0:

            parts = line.split()
            assert parts[0] == 'Tr'

            faces.append([int(v) for v in parts[1:]])

            line = fp.readline()

    # Read values
    faces = np.array(faces)
    
    # Make sure header matches
    assert faces.shape[0] == nsurf
    assert faces.shape[1] == 3

    return faces

def read_carpelem_numpy(filename):

    with open(filename) as fp:

        # Read header
        nelem = int(fp.readline().strip())
        
        elems = []
        line = fp.readline()

        while len(line) > 0:

            parts = line.split()
            assert parts[0] == 'Tt'

            elems.append([int(v) for v in parts[1:5]])

            line = fp.readline()

    # Read values
    elems = np.array(elems)
    
    # Make sure header matches
    assert elems.shape[0] == nelem
    assert elems.shape[1] == 4

    return elems

def write_carppts_numpy(points, filename):

    with open(filename, 'w') as fp:
        
        # Print header
        fp.write('{}\n'.format(points.shape[0]))

        # Print data
        tpl = '{0[0]} {0[1]} {0[2]}\n'
        for coord in points:
            fp.write(tpl.format(coord))

def write_carpsurf_numpy(tris, filename):

    assert tris.shape[1] == 3, 'implementation only works with triangles'

    with open(filename, 'w') as fp:

        # Print header
        fp.write('{}\n'.format(tris.shape[0]))

        # Print data
        tpl = 'Tr {0[0]} {0[1]} {0[2]}\n'
        for tri in tris:
            fp.write(tpl.format(tri))
