#!/usr/bin/env python3
"""
The :mod:`segtools.polydata.render` module implements functionality to render a
3D image volume from a bounding vtkPolydata surface mesh.
"""

import sys

import numpy as np
from vtk.util import numpy_support as vtknp

from segtools.vtkcompat import vtk
from segtools import image

def vtk_generate_contours(polydata, nslices, spacing, start=0.0):
    """Generate line contours by slicing polydata.

    This function uses the vtkCutter and subsequently the vtkCleanPolydata to
    generate slices along the z direction of a 3D surface mesh in vtkPolydata
    form.

    Parameters
    ----------
    polydata : vtkPolydata
        3D surface mesh to be sliced
    nslices : int
        Number of slices to generate
    spacing : float
        z spacing of slices
    start : float, optional
        z coordinate of first slice (default = 0)

    Returns
    -------
    vtkPolydata
        Generated contours
    """

    plane = vtk.vtkPlane()
    plane.SetOrigin(0,0,0)
    plane.SetNormal(0,0,1)

    cutter = vtk.vtkCutter()
    cutter.SetInputData(polydata)
    cutter.GenerateValues(nslices, start, start+(nslices-1)*spacing)
    cutter.SetCutFunction(plane)

    cln = vtk.vtkCleanPolyData()
    cln.SetInputConnection(cutter.GetOutputPort())
    cln.Update()

    return cln.GetOutput()

def clamp_loose_ends(points, lines, clamp_distance, bbox=None):
    """Clamp end nodes of non-closed contours to bbox edge.

    This function finds any points withing clamp_distance of the edge of the
    bounding box of the object, and optionally also to a specified bounding
    box, for example the image volume.

    Parameters
    ----------
    points : array of float
        Nx3 array of point coordinates
    lines : array of int
        Nx2 array of line definitions (pairs of point indices)
    clamp_distance : float
        Range withing which to apply clamping
    bbox : 6-tuple of float, optional
        bbox definition (x0, x1, y0, y1, z0, z1) to using in clamping. If not
        specified clamping will be done to the implicit bbox from the limits of
        the point coordinates.

    Returns
    -------
    points : array of float
        Modified points array
    """

    # Build neighbour list
    # -1 for 'empty' entries since 0 is a valid index
    neighbours = -np.ones((points.shape[0], 2), dtype=int)
    # Fill such that indexing the array by row gives two neighbour indices,
    # or possibly -1 if there is no neighbour
    neighbours[lines[:,0],0] = lines[:,1]
    neighbours[lines[:,1],1] = lines[:,0]

    # Get list of nodes with only one neighbour
    num_neighbours = (neighbours != -1).sum(axis=1)
    starters = (num_neighbours == 1).nonzero()[0]

    # Get end points
    startpts = points[starters]

    # Get bounds
    lower = points.min(axis=0)
    upper = points.max(axis=0)

    # Work out which to clamp
    # Clamp end points up to one voxel of data limits
    outside_lower = startpts < (lower + clamp_edge_range)
    outside_upper = startpts > (upper - clamp_edge_range)

    # If limits are within the clamp range of specified bbox, then modify
    # clamping value to edge
    bbox_lower = np.array(bbox[::2])
    bbox_upper = np.array(bbox[1::2])

    bbox_lower_clamp = bbox_lower + clamp_edge_range
    bbox_upper_clamp = bbox_upper - clamp_edge_range

    lower = (lower <= bbox_lower_clamp) * bbox_lower \
          + (lower >  bbox_lower_clamp) * lower
    upper = (upper >= bbox_upper_clamp) * bbox_upper \
          + (upper <  bbox_upper_clamp) * upper

    # Use the above to mask arrays and apply clamp
    startpts = outside_lower * lower \
             + np.logical_not(outside_lower) * startpts
    startpts = outside_upper * upper \
             + np.logical_not(outside_upper) * startpts

    # Put processed points back in main array
    points[starters] = startpts

    return points

def extract_contours_neighbour_walk(points, lines, z0, zd, nz):
    """Extract contours from lineset by walking paths using neighbour list.

    .. warning:: This method currently has some errors with more complex
                 geometries.
                 :func:`segtools.polydata.render.extract_contours_line_walk`
                 is recommended instead.

    Parameters
    ----------
    points : array of float
        Nx3 array of point coordinates
    lines : array of int
        Nx2 array of line definitions (pairs of point indices)
    z0 : float
        z coordinate of first slice
    zd : float
        z spacing between slices
    nz : int
        Number of slices in z direction

    Returns
    -------
    contours : list
        List of list of paths. First index is z slice number, within that are
        an arbitrary number of lists containing ordered points on a path.
    """

    # Build neighbour list
    # -1 for 'empty' entries since 0 is a valid index
    neighbours = -np.ones((points.shape[0], 2), dtype=int)
    # Fill such that indexing the array by row gives two neighbour indices,
    # or possibly -1 if there is no neighbour
    neighbours[lines[:,0],0] = lines[:,1]
    neighbours[lines[:,1],1] = lines[:,0]

    # Get list of nodes with only one neighbour
    num_neighbours = (neighbours != -1).sum(axis=1)
    starters = (num_neighbours == 1).nonzero()[0]

    # Get slice index from z
    slc = lambda z: int(np.round((z - z0) / zd))

    # Traverse possible paths
    contours = [[] for iz in range(nz)]

    # Starters first
    for i in starters:
        new_contour = path_from_index(neighbours, i)
        if len(new_contour) > 0:
            z = points[new_contour[0], 2]
            contours[slc(z)].append(new_contour)

    # Remainder
    for i, row in enumerate(neighbours):
        if any(row != -1):
            new_contour = path_from_index(neighbours, i)
            if len(new_contour) > 0:
                z = points[new_contour[0], 2]
                contours[slc(z)].append(new_contour)

    return contours

def extract_contours_line_walk(points, lines, z0, zd, nz):
    """Extract contours from lineset by searching line list for next point.

    Parameters
    ----------
    points : array of float
        Nx3 array of point coordinates
    lines : array of int
        Nx2 array of line definitions (pairs of point indices)
    z0 : float
        z coordinate of first slice
    zd : float
        z spacing between slices
    nz : int
        Number of slices in z direction

    Returns
    -------
    contours : list
        List of list of paths. First index is z slice number, within that are
        an arbitrary number of lists containing ordered points on a path.


    .. note:: This method is slower than
              :func:`segtools.polydata.render.extract_contours_neighbour_walk`
              but is more robust for more complicated geometries.
    """

    # Get the z coordinate of all lines from first point
    line_z = points[lines[:,0],2]
    # Get the slice index of all lines from z coordinate
    line_slice = np.round((line_z - z0) / zd).astype(int)

    contours = []

    for iz in range(nz):
        lines_in_slice = (line_slice == iz).nonzero()[0]

        edges = lines[lines_in_slice,:]
        edge_remaining = np.ones(len(lines_in_slice), dtype=bool)

        slice_paths = []

        while any(edge_remaining):

            first_edge = edge_remaining.nonzero()[0][0]
            path = [edges[first_edge,0]]

            while True:
                current_point = path[-1]

                # Find next edge
                eg, pt = (edges == current_point).nonzero()

                # None found
                if len(eg) == 0:
                    break

                # Is found
                next_point = edges[eg[0], 1-pt[0]]
                path.append(next_point)

                # Mark traversed
                edge_remaining[eg[0]] = False
                edges[eg[0],:] = -1

            if len(path) < 2:
                raise Exception('Path length < 2!')

            slice_paths.append(path)

        contours.append(merge_contours(slice_paths))

    return contours

def cairo_render_slice(points, contours, shape, resolution):
    """Render single image slice with cairo library.

    Parameters
    ----------
    points : array of float
        Nx3 array of point coordinates, adjusted so that (0,0) is image
        corner
    contours : list
        list of lists of point indices describing contour paths
    shape : 2-tuple of int
        Dimensions of image
    resolution : 2-tuple of float
        Output image resolution

    Returns
    -------
    array
        Numpy array with generated image
    """

    # Imported lazily so that this module (and the segmentation import chain)
    # loads on machines without cairo; only the cairo render path needs it.
    import cairo

    # Create surface
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32,
                                 shape[0], shape[1])

    # Set up context
    context = cairo.Context(surface)
    context.scale(1.0/resolution[0], 1.0/resolution[1])
    context.set_line_width(1)
    context.set_source_rgb(1,1,1)
    context.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
    context.set_antialias(cairo.ANTIALIAS_NONE)

    # Add paths to context
    for ctr in contours:
        context.move_to(points[ctr[0],0],
                        points[ctr[0],1])
        for ip in ctr:
            context.line_to(points[ip,0],
                            points[ip,1])
        context.close_path()

    # Draw slice
    context.fill()

    # Get image slice as numpy array
    imslice = np.frombuffer(surface.get_data(), np.uint8)
    height = surface.get_height()
    width = surface.get_width()
    imslice.shape = (height, width, 4)

    return imslice[:,:,0]

def cairo_method_numpy(polydata, imshape, resolution, origin=(0.,0.,0.),
                       clamp_edge_range=0.0, verbose=False):
    """Render image stack from vtkPolydata surface mesh.

    Generate image stack by slicing vtkPolyData and rendering the slices with
    the cairo library.

    Parameters
    ----------
    polydata : vtkPolyData
        Surface mesh bounding object to be rendered
    imshape : 3-tuple of int
        The dimension, in voxels, of the generated image volume
    resolution : 3-tuple of float
        The size of the voxels of the generated image volume
    origin : 3-tuple of float, optional
        The origin of the generated image volume
    clamp_edge_range : float, optional
        Range from edge of image volume within which to clamp contour ends to
        edge (default - no clamping)
    verbose : bool, optional
        Print extra information about image generation

    Returns
    -------
    array
        3D binary image volume
    """

    # Ensure some things are numpy arrays
    imshape    = np.array(imshape)
    resolution = np.array(resolution)
    origin     = np.array(origin)
    normal = [0,0,1]

    if verbose: print('Generating contours...')
    pd = vtk_generate_contours(polydata, imshape[2], resolution[2], origin[2])
    if verbose: print('    Done.')

    # Get points and lines from vtk object
    vtkpts = pd.GetPoints()
    assert vtkpts is not None, 'planes probably did not intersect surface'
    points = vtknp.vtk_to_numpy(vtkpts.GetData())
    lines = vtknp.vtk_to_numpy(pd.GetLines().GetData())

    # Reshape lines for convenience
    lines.shape = len(lines)//3, 3
    lines = lines[:,1:]

    if verbose: print('Extracting contours...')
    contours = extract_contours_line_walk(points, lines, origin[2],
                                          resolution[2], imshape[2])
    if verbose: print('    Done.')

    if verbose: print('Rendering images...')
    # Offset points to put corner of generated image in right place
    pts_offset = points[:,:2] - origin[:2]

    # Prepare numpy array for image volume
    # For some reason the data ordering between numpy, vtk and cairo
    # requires a reordering of the image dimensions, as done here
    volume = np.zeros(imshape[::-1], dtype=np.uint8)

    for iz in range(imshape[2]):
        # Generate slice and assign to volume
        volume[iz,:,:] = cairo_render_slice(pts_offset, contours[iz],
                                            imshape[:2], resolution[:2])
    if verbose: print('    Done.')

    return volume

def cairo_method(polydata, imshape, resolution, origin, *args, **kwargs):

    volume = cairo_method_numpy(polydata, imshape, resolution, origin,
                                verbose=True,
                                *args, **kwargs)
    return image.numpy_to_vtkimage(volume, imshape, resolution, origin)


def cairo_method_multilabel(polydata_dict, sorted_labels, imshape, resolution,
                            origin, *args, **kwargs):
    """
    Generate image stack by slicing vtkPolyData and rendering the slices in
    the cairo library.
    """

    # Prepare volume for multilabel image data
    volume = np.zeros(imshape[::-1], dtype=np.uint8)

    for obj_nr, label_list in enumerate(sorted_labels):

        #sorted_labels[obj_nr].insert(0,0)

        for label in label_list:

            print('Rendering label {}...'.format(label))
            label_binary = cairo_method_numpy(polydata_dict[obj_nr][label],
                                              imshape, resolution, origin,
                                              verbose=False,
                                              *args, **kwargs)
            mask = label_binary != 0
            volume[mask] = label
            print('    Done.')

    return image.numpy_to_vtkimage(volume, imshape, resolution, origin)

def path_from_index(neighbours, i):
    """
    Traverse path starting at the specified index, removing connections as you
    go. This function has been optimised for speed.
    """

    new_contour = []

    n0, n1 = neighbours[i,:]

    # For efficiency, evaluate inequality only once
    n0ok = n0 != -1
    n1ok = n1 != -1

    # Add first index
    if n0ok or n1ok:
        new_contour.append(i)

    while n0ok or n1ok:

        # Work out which neighbour next, then remove connection
        if n0ok:
            n = n0
            neighbours[i,0] = -1
        else:
            n = n1
            neighbours[i,1] = -1

        # Remove reverse connection
        if neighbours[n,0] == i:
            neighbours[n,0] = -1

            # Do next loop assignments to minimise comparisons
            n0   = -1
            n1   = neighbours[n,1]
            n0ok = False
            n1ok = n1 != -1
        else:
            neighbours[n,1] = -1

            # Do next loop assignments to minimise comparisons
            n0   = neighbours[n,0]
            n1   = -1
            n0ok = n0 != -1
            n1ok = False

        # Add next index to contour
        new_contour.append(n)

        # Update index and continue
        i = n

    return new_contour

def merge_contours(contours):

    if len(contours) < 2:
        return contours

    merges = 0
    orig_len = len(contours)

    while True:

        merged = None

        for i, ctr in enumerate(contours):
            for j, other in enumerate(contours[i+1:]):

                # Check if we should merge
                if ctr[0] == other[0]:
                    merged = other[::-1] + ctr[1:]
                elif ctr[0] == other[-1]:
                    merged = other[:-1] + ctr
                elif ctr[-1] == other[0]:
                    merged = ctr[:-1] + other
                elif ctr[-1] == other[-1]:
                    merged = ctr[:-1] + other[::-1]
                else:
                    # No merging done
                    continue

                # Construct new contours
                jp = i+1+j
                contours = [merged] + contours[:i] \
                         + contours[i+1:jp] + contours[jp+1:]
                merges += 1
                break

            if merged is not None:
                # Break outer for loop to force restart of search
                break

        if merged is None:
            # No merging left to do
            break

    return contours



def vtk_stencil_method(polydata, resolution, dimensions,
                       origin=[0,0,0], inside_value=255):

    """
    Generate an image stack directly from the PolyData surfaces using the vtk
    library.

    This approach seems to be extremely slow for more complex gemetries, so is
    deprecated in favour of the cario-based approach.
    """

    # Prepare argument
    extent = [0, dimensions[0]-1,
              0, dimensions[1]-1,
              0, dimensions[2]-1]

    # Prepare stencil from polydata
    pdtostencil = vtk.vtkPolyDataToImageStencil()
    pdtostencil.SetInputData(polydata)

    # Get the scaling etc. right
    pdtostencil.SetOutputOrigin(origin)
    pdtostencil.SetOutputSpacing(resolution)
    pdtostencil.SetOutputWholeExtent(extent)

    pdtostencil.Update()

    # Convert stencil to binary image
    stentoim = vtk.vtkImageStencilToImage()
    stentoim.SetInputConnection(pdtostencil.GetOutputPort())
    stentoim.SetInsideValue(inside_value)
    stentoim.SetOutputScalarTypeToUnsignedChar()
    stentoim.Update()

    # Return image
    return stentoim.GetOutput()


def stencil_method_numpy(polydata, imshape, resolution, origin=(0., 0., 0.),
                         verbose=False, **kwargs):
    """Render image stack from vtkPolydata using the VTK stencil pipeline.

    Drop-in alternative to :func:`cairo_method_numpy` that needs no cairo.
    Slower than the cairo path for complex geometries, but has no system
    dependency beyond VTK itself. Extra keyword arguments accepted by the cairo
    renderer (e.g. ``clamp_edge_range``) are ignored here.

    Parameters
    ----------
    polydata : vtkPolyData
        Surface mesh bounding object to be rendered
    imshape : 3-tuple of int
        The dimension, in voxels, of the generated image volume
    resolution : 3-tuple of float
        The size of the voxels of the generated image volume
    origin : 3-tuple of float, optional
        The origin of the generated image volume

    Returns
    -------
    array
        3D binary image volume, shaped ``imshape[::-1]`` to match
        :func:`cairo_method_numpy`.
    """

    img = vtk_stencil_method(polydata, resolution, imshape,
                             origin=list(origin), inside_value=255)

    # VTK stores point data x-fastest; reshape to (nz, ny, nx) to match the
    # ordering cairo_method_numpy returns (do NOT use vtkimage_to_numpy, whose
    # transpose gives the opposite axis order).
    flat = vtknp.vtk_to_numpy(img.GetPointData().GetArray(0))
    return flat.reshape(np.array(imshape)[::-1]).astype(np.uint8)


def cairo_available():
    """Return True if the cairo Python module can be imported."""
    try:
        import cairo  # noqa: F401
        return True
    except ImportError:
        return False


def resolve_render_method(method='cairo'):
    """Return the numpy-returning render function for the requested method.

    ``method`` is ``'cairo'`` (default) or ``'vtk'``. When cairo is requested
    but unavailable, warn and fall back to the VTK stencil renderer.
    """

    if method == 'vtk':
        return stencil_method_numpy

    if cairo_available():
        return cairo_method_numpy

    sys.stderr.write('Warning: cairo is not available; falling back to the VTK '
                     'stencil renderer (slower for complex geometries).\n')
    return stencil_method_numpy


if __name__ == '__main__':

    import argparse
    from segtools import image

    parser = argparse.ArgumentParser()
    parser.add_argument('polydata',
                        help='Input polydata file for rendering')
    parser.add_argument('output',
                        help='Output filename or pattern')
    parser.add_argument('--contours',
                        action='store_true',
                        help='Write out slice contours rather than render the '
                            +'image stack')
    parser.add_argument('-r', '--resolution',
                        type=float, nargs=3, default=[1.0,1.0,1.0],
                        help='For image stack rendering, choose output image '
                            +'resolution (default 1 1 1)')
    parser.add_argument('-s', '--shape',
                        type=int, nargs=3,
                        help='Specify size of output image in numbers of '
                            +'voxels (default: determined from extent of '
                            +'polydata and resolution)')
    parser.add_argument('-p', '--padding',
                        type=int, nargs=3, default=[0,0,0],
                        help='When not manually specifying the output image '
                            +'size with --shape, add on this number of extra '
                            +'voxels to all sides of the image')
    parser.add_argument('--clamp-range',
                        type=float, default=0.0,
                        help='Clamp loose ends to edges of data range')
    args = parser.parse_args()

    if type(args.output)==unicode:
      args.output = args.output.encode('ascii', 'replace')

    # Load input data
    print('Reading input data...')
    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(args.polydata)
    reader.Update()
    polydata = reader.GetOutput()
    print('    Done.')

    # Determine output image dimensions
    if args.shape is None:
        bounds = polydata.GetBounds()
        origin = np.array(bounds[::2]) - np.array(args.padding) * np.array(args.resolution)
        upper_bound = np.array(bounds[1::2]) + np.array(args.padding) * np.array(args.resolution)
        real_size = upper_bound - origin
        imshape = np.array(np.ceil(real_size / np.array(args.resolution)), dtype=int)
    else:
        origin = [0, 0, 0]
        imshape = args.shape

    if not args.contours:
        # Render
        print('Rendering image stack with:')
        print('    Origin     {0[0]} {0[1]} {0[2]}'.format(origin))
        print('    Resolution {0[0]} {0[1]} {0[2]}'.format(args.resolution))
        print('    Image size {0[0]} {0[1]} {0[2]} (num voxels)'.format(imshape))

        img = cairo_method(polydata, imshape, args.resolution, origin,
                           clamp_edge_range=args.clamp_range)

        print('Writing to {0}'.format(args.output))
        image.write(img, args.output)

    else:
        # Generate the contours
        print('Generating contours with:')
        print('    Slice spacing {0}'.format(args.resolution[2]))

        contours = vtk_generate_contours(polydata, imshape[2], args.resolution[2])

        # Write out
        print('Writing to {0}'.format(args.output))

        writer = vtk.vtkPolyDataWriter()
        writer.SetFileName(args.output)
        writer.SetInputData(contours)
        writer.Write()

    print('    Done.')


