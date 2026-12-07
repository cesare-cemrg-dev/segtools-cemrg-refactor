"""
Set up common command line options in an argparse parser.
"""

import numpy as np

def rendering(parser):
    # Add group
    group = parser.add_argument_group('rendering options')

    excl = group.add_mutually_exclusive_group()
    excl.add_argument('-r', '--resolution', metavar='RES',
                      type=float, nargs=3,
                      help='specify output resolution')
    excl.add_argument('-rf', '--res-factor', metavar='FACTOR',
                      type=float,
                      help='scale factor to increase resolution relative to '
                           'input (>1 means smaller voxels)')

    group.add_argument('--padding',
                        type=float, nargs=3,
                        help='instead of exporting the same image dimensions as'
                             ' the input, calculate new volume dimensions from '
                             'the segmentation shape, plus this much padding '
                             '(in physical, not voxel, units)')

    group.add_argument('--render-method', choices=['cairo', 'vtk'],
                        default='cairo',
                        help='surface-to-volume rendering backend: "cairo" '
                             '(default, fast) or "vtk" (stencil-based, needs no '
                             'cairo). If cairo is requested but unavailable, '
                             'automatically falls back to "vtk" with a warning.')

    return group

def new_imagevol_info(args, origin, resolution, shape, bb_lower, bb_upper):
    """
    Determine origin, resolution and dimensions of new image volume from command
    line options.
    """

    origin     = np.array(origin)
    resolution = np.array(resolution)
    shape      = np.array(shape)
    bb_lower   = np.array(bb_lower)
    bb_upper   = np.array(bb_upper)

    # Given a new resolution:
    if args.resolution is not None:
        # Calculate physical size
        size = resolution * shape
        # Set new resolution
        resolution = np.array(args.resolution)
        # Redefine shape based on new voxel resolution
        shape = np.ceil(size / resolution).astype(int)

    # Given a constant factor:
    if args.res_factor is not None:
        # Calculate physical size
        size = resolution * shape
        # Calculate new resolution
        resolution /= args.res_factor
        # Redefine shape based on new voxel resolution
        shape = np.ceil(size / resolution).astype(int)
    
    # Redefine bounding box based on object dimensions
    if args.padding is not None:
        # Comput new origin
        origin = bb_lower - np.array(args.padding)
        # Compute new image size
        size = bb_upper - bb_lower + 2 * np.array(args.padding)
        # Recalculate image shape based on current resolution
        shape = np.ceil(size / resolution).astype(int)

    # Sanity check
    if shape[0] * shape[1] * shape[2] > 2**31:
        print('Dimensions: {}-{}-{}'.format(shape[0], shape[1], shape[2]))
        print('WARNING: Output image will have more than 2^31 (2.2x10^9) '
              'voxels - this will probably break the image writer')

    return origin, resolution, shape

def smoothing(parser, voxel_units=False):
    # Add group
    group = parser.add_argument_group('smoothing options')

    group.add_argument('--fuzz-factor',
                       type=float, default=0.5,
                       help='Distance in which nodes are allowed to move '
                            'unpenalized in each direction (default = 0.5).')
    group.add_argument('-ld', '--soft-constraint',
                       type=float, nargs='?', const=5.0,
                       help='Use soft constraints [with given parameter] '
                            '(default parameter: 5.0).')
    group.add_argument('-i', '--iterations', metavar='ITER',
                       type=int, default=5000,
                       help='number of iterations for Graph-Laplacian '
                            'algorithm (default: 5000).')

    if voxel_units:
        group.add_argument('--voxel-units',
                           action='store_true',
                           help='smoothing parameters to be interpreted as '
                                'number of voxels rather than real units')

    return group
