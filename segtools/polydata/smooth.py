#!/usr/bin/env python3
#from __future__ import print_function # Python 2/3 compat

import sys
import numpy as np
from scipy import sparse

from segtools.vtkcompat import vtk
from vtk.util import numpy_support as vtknp
from segtools import vtknumpy

from segtools import polydata
from segtools.polydata import tools as pdtools
from segtools import carp
from segtools import mesh3d

def smooth_polydata(pdata, *args, **kwargs):
    """
    Smooth a vtkPolyData.

    Parameters
    ----------
    pdata : vtkPolyData
        The mesh to smooth
    *args
        Additional arguments for the smoothing function
    **kwargs
        Additional arguments for the smoothing function
    """
    
    # Get the points and edges as numpy arrays
    points, lines, _ = pdtools.extract_edges(pdata)

    # Calculate the smoothing operator
    laplace = get_operator(lines, points.shape[0])
    
    # Do the smoothing, passing through any options to the algorithm
    u = laplacian_smoothing(points, laplace, *args, **kwargs).T
    
    # Apply new points onto the vtkPolyData
    vtkpts = vtknumpy.numpy_to_vtkpoints(u)
    pdata.SetPoints(vtkpts)

def smooth_mergedsurface_collections(collections, gpoints, *args, **kwargs):
    """
    Smooth a set of MergedSurfaceMeshCollections.

    Parameters
    ----------
    collections : list of MergedSurfaceMeshCollections
        The surface meshes to smooth
    gpoints : GlobalPoints
        The global points object used to merge the surfaces
    *args
        Additional arguments for the smoothing function
    **kwargs
        Additional arguments for the smoothing function
    """
    
    # Get the edge sets to smooth
    edgesets = []
    for obj in collections:
        edgesets += list(obj.surface_edges(gpoints))

    # Construct the Laplacian operator
    laplace = get_operator_multi(edgesets, gpoints.npoints())

    # Smooth
    points = gpoints.points()
    u = laplacian_smoothing(points, laplace, *args, blocks=True, **kwargs).T

    # Assign points back onto original meshes
    gpoints.assign_points(u)

def smooth_mesh3d_surface(points, surf, elem, factor, passes, iterations):
    """
    Smooth a surface in a 3D mesh.

    The primary difference of this method from others is that the fuzz_factor
    is calculated on a per-node bases using the neighbouring 3D element
    dimensions. The fuzz_factor is a multiple of the maximum possible distance
    to move each node without inverting an element.

    Parameters
    ----------
    points : array-like
        A (n,3) shape array of the points of the 3D mesh
    surf : array-like
        A (n,3) shape array of the nodes of the surface to smooth
    elem : array-like
        A (n,4) shape array of the nodes of each tetrahedron in the mesh
    factor : float
        The fraction of the max distance to move without risk of inverting an
        element to set as the fuzz_factor
    passes : int
        The number of times to apply the smoothing algorithm
    iterations : int
        The number of iterations in each smoothing pass

    Returns
    -------
    array-like
        The smoothed points for the full mesh
    """
    
    # Back up a label for the original points
    points_orig = points
    # Make a copy to work with
    points = points_orig.copy()
    
    print('Preprocessing...')

    # Get in-surface to global node mappings
    surfpoints = np.unique(surf) # Local to global mapping
    reverse = -np.ones(surfpoints.max() + 1, dtype=int)
    reverse[surfpoints] = np.arange(len(surfpoints))

    # Get reduced points
    reduced_points = points[surfpoints,:]

    # Determine which tetrahedra connect with the surface
    elemonsurf = mesh3d.surface_elements(elem, surf)
    reduced_elem = elem[elemonsurf]
    
    # Wrap mesh to be smoothed in a vtkPolydata
    vtkpoints = vtknumpy.numpy_to_vtkpoints(reduced_points)
    vtkcells  = vtknumpy.numpy_to_vtkcellarray(reverse[surf])

    polydat = vtk.vtkPolyData()
    polydat.SetPoints(vtkpoints)
    polydat.SetPolys(vtkcells)

    # repeating the smoothing 'repetitions' many times, and after each
    # repetition calcualte new maxrange
    for i in range(passes):

        print('Smoothing pass {} of {}:'.format(i+1, passes))
        
        # Set the maximum distance each node on the surface can move
        maxrange = mesh3d.tetrahedron_smallest_heights(points, reduced_elem)[surfpoints]
        
        # fuzz_factor for each node is then this maximum distance times a factor
        fuzz_factor = maxrange * factor
        
        # Do the smoothing
        smooth_polydata(polydat, fuzz_factor, iterations)

        # Copy modified points back into global list
        points[surfpoints,:] = vtknp.vtk_to_numpy(polydat.GetPoints().GetData())
    
    # Calculate and print some mesh statistics
    mesh3d.properties(points, points_orig, reduced_elem)

    return points
    
def get_gradient(edges, npoints):
    """
    Build gradient matrix for a provided set of edges.

    Parameters
    ----------
    edges : array-like
        A list of index pairs describing the edges of the mesh.
    npoints : int
        The number of points in the mesh, to manually determine the size of the
        generated gradient operator
    """

    # Make sure a numpy array
    edges = np.array(edges)
    # Sanity check
    assert edges.ndim == 2 and edges.shape[1] == 2

    nedges = edges.shape[0]
    
    dest0 = np.arange(nedges)
    dest1 = np.arange(nedges)

    src0 = edges[:,0]
    src1 = edges[:,1]
    
    coeff0 = - np.ones(nedges, dtype=np.single)
    coeff1 =   np.ones(nedges, dtype=np.single)
    
    coeff = np.concatenate((coeff0, coeff1))
    dest  = np.concatenate((dest0,  dest1))
    src   = np.concatenate((src0,   src1))
    
    # Use npoints to determine matrix size
    grad = sparse.coo_matrix((coeff, (dest, src)), shape=(nedges, npoints),
                             dtype=np.single)

    return grad

def get_laplace(edges, npoints):
    """
    Compute Laplace matrix.
    """
    
    # Get gradient matrix
    grad = get_gradient(edges, npoints)

    # Compute Laplace
    laplace = -grad.T * grad
    return laplace.tocsr()

def get_operator(edges, npoints):
    return get_operator_multi([edges], npoints)

def get_operator_multi(edgesets, npoints):
    """
    Construct the Laplacian operator from several sets of edges.
    """
   
    # Get the operator for each set
    parts = [get_laplace(edges, npoints) for edges in edgesets]

    # Combine
    laplace0 = sparse.vstack(parts)

    # Set entire matrix
    z = sparse.csr_matrix(laplace0.shape)
    laplace = sparse.vstack((sparse.hstack((laplace0, z, z)),
                             sparse.hstack((z, laplace0, z)),
                             sparse.hstack((z, z, laplace0))))
                          
    return laplace.tocsr()

def laplacian_smoothing(points, laplace, fuzz_factor, maxiter, ld=None,
                        coord_fix=[], blocks=False):

    # Norm estimate. The start vector sets the step sizes (sigma, tau), so a
    # fixed seed makes the output repeatable (it used to be unseeded). Same
    # numbers as np.random.seed(0); np.random.rand(...), without touching the
    # global random state.
    u = np.random.RandomState(0).rand(laplace.shape[1])
    # (laplace.T * laplace) * u, with the matrix product computed once
    # instead of in every iteration (same matrix, same result)
    ltl = laplace.T * laplace
    for i in range(10):
        u = ltl * u
        normsqr = sum(u**2)
        u /= np.sqrt(normsqr)

    # SEGTOOLS_FAST_SMOOTH=0 runs the original loop (for comparisons)
    import os
    if blocks and not coord_fix and os.environ.get("SEGTOOLS_FAST_SMOOTH", "1") != "0":
        # SEGTOOLS_SMOOTH_DEVICE=cuda runs the loop on the GPU (needs torch);
        # without torch or CUDA it falls back to the CPU loop below
        if os.environ.get("SEGTOOLS_SMOOTH_DEVICE", "cpu").lower() == "cuda":
            reason = _torch_cuda_missing()
            if reason is None:
                return _laplacian_smoothing_torch(points, laplace, fuzz_factor,
                                                  maxiter, ld, normsqr)
            print('Warning: SEGTOOLS_SMOOTH_DEVICE=cuda but {}; '
                  'smoothing on the CPU'.format(reason))
        return _laplacian_smoothing_blocks(points, laplace, fuzz_factor,
                                           maxiter, ld, normsqr)
   
    # Sanity checks
    assert points.ndim == 2 and points.shape[1] == 3
    assert laplace.ndim == 2 and laplace.shape[1] == points.shape[0] * 3
    
    #u = np.zeros((3, laplace.shape[1]/3), dtype=np.single)
    #u_ = np.zeros_like(u)
    u  = points.T.copy()
    u_ = points.T.copy()
    p  = np.zeros((3, laplace.shape[0]//3), dtype=np.single)

    sigma = 1.0 / np.sqrt(np.sqrt(normsqr))
    tau   = 1.0 / np.sqrt(np.sqrt(normsqr))

    #left  = points.T - fuzz_factor
    #right = points.T + fuzz_factor
    #radius = np.ones(points.shape[0]) * fuzz_factor
        
    # Clamp coordinates
    axis_clamp = False
    axis_clamp_dist = [None, None, None]
    for coord in coord_fix:
        axis_clamp = True
        # Make sure we have index
        ic = {0:0, 1:1, 2:2, 'x':0, 'y':1, 'z':2}[coord]
        axis_clamp_dist[ic] = 0.
    
    if ld is not None:
        nfac = tau * ld / (1.0 + tau*ld)
        mfac = 1.0 / (1.0 + tau*ld)
        
    for i in range(maxiter):
        #dual update
        p += sigma * (laplace * u_.ravel()).reshape((3, -1))
        p /= 1 + sigma
        
        # primal update
        u_ = u - tau * (laplace.T * p.ravel()).reshape((3, -1))
        if ld is None:
            #u_ = np.clip(u_, left, right)
            u_ = spherical_clipping(u_.T, points, fuzz_factor).T
        else:
            #u_ = nfac * np.clip(u_, left, right) + mfac * u_
            u_ = (nfac * spherical_clipping(u_.T, points, fuzz_factor).T
                  + mfac * u_)

        if axis_clamp:
            axis_clipping(u_.T, points, axis_clamp_dist).T
        
        # extragradient update
        u_old = u
        u = u_
        u_ = 2.0*u - u_old
        
        if i % 10 == 0:
            tpl = '\rSmoothing progress at {:3.0%}'
            frac = float(i) / maxiter
            sys.stdout.write(tpl.format(frac))
            sys.stdout.flush()
    
    sys.stdout.write('\n')

    return u

def _smoothing_threads():
    """Threads for the smoothing loop: SEGTOOLS_THREADS, else up to 8."""
    import os
    try:
        return max(1, int(os.environ.get("SEGTOOLS_THREADS", "")))
    except ValueError:
        return max(1, min(8, os.cpu_count() or 1))

def _laplacian_smoothing_blocks(points, laplace, fuzz_factor, maxiter, ld,
                                normsqr):
    """
    The loop of laplacian_smoothing, faster, with the same result.

    The full operator (from get_operator_multi) is block-diagonal: the same
    matrix acts on the x, y and z coordinates. Here that block (taken out of
    the full operator, so the stored entries and their order are the same) is
    applied once to the (n, 3) array of points, and its transpose is kept as
    CSR. The rows are split into chunks that run in threads (scipy and numpy
    release the GIL); every output value is still the same sum in the same
    order, and every element-wise step is the same operation, so the result
    is bitwise identical to the single-thread 3-block loop (checked on patient
    segmentations). Threads: SEGTOOLS_THREADS (default up to 8).
    """
    from concurrent.futures import ThreadPoolExecutor

    assert points.ndim == 2 and points.shape[1] == 3
    m, n = laplace.shape[0] // 3, points.shape[0]
    assert laplace.shape == (3 * m, 3 * n)
    L = laplace.tocsr()[:m, :n]
    LT = L.T.tocsr()
    LT.sort_indices()

    k = min(_smoothing_threads(), max(1, n // 10000))
    bm = np.linspace(0, m, k + 1).astype(int)
    bn = np.linspace(0, n, k + 1).astype(int)
    Lc = [L[bm[i]:bm[i + 1]] for i in range(k)]
    LTc = [LT[bn[i]:bn[i + 1]] for i in range(k)]
    ff = np.asarray(fuzz_factor)
    per_point = ff.ndim == 2           # (n, 3) radius: split it with the points

    # The points are often float32; the original loop turns u and u_ into
    # float64 after its first step (float32 - float64), so keep them float64
    # here from the start (the float32 values convert exactly).
    u = points.astype(np.float64)
    u_ = u.copy()
    u_new = np.empty_like(u)
    p = np.zeros((m, 3), dtype=np.single)

    sigma = 1.0 / np.sqrt(np.sqrt(normsqr))
    tau = 1.0 / np.sqrt(np.sqrt(normsqr))
    if ld is not None:
        nfac = tau * ld / (1.0 + tau*ld)
        mfac = 1.0 / (1.0 + tau*ld)

    def dual(i):
        r = slice(bm[i], bm[i + 1])
        p[r] += sigma * (Lc[i] @ u_)
        p[r] /= 1 + sigma

    def primal(i):
        r = slice(bn[i], bn[i + 1])
        rad = ff[r] if per_point else ff
        v = u[r] - tau * (LTc[i] @ p)
        if ld is None:
            v = spherical_clipping(v, points[r], rad)
        else:
            v = nfac * spherical_clipping(v, points[r], rad) + mfac * v
        # extragradient update, written into the arrays of the next iteration
        u_[r] = 2.0*v - u[r]
        u_new[r] = v

    with ThreadPoolExecutor(k) as pool:
        for i in range(maxiter):
            list(pool.map(dual, range(k)))      # needs all of u_
            list(pool.map(primal, range(k)))    # needs all of p
            u, u_new = u_new, u

            if i % 10 == 0:
                tpl = '\rSmoothing progress at {:3.0%}'
                frac = float(i) / maxiter
                sys.stdout.write(tpl.format(frac))
                sys.stdout.flush()

    sys.stdout.write('\n')

    # same orientation as laplacian_smoothing returns: (3, n)
    return u.T


def _torch_cuda_missing():
    """None if torch with a CUDA device is available, else the reason."""
    try:
        import torch
    except ImportError:
        return 'torch is not installed'
    if not torch.cuda.is_available():
        return 'torch finds no CUDA device'
    return None


class _EllMatrix:
    """
    Sparse matrix on the GPU for y = A @ x, computed as scipy does: each row
    starts from 0 and adds data*x for its stored entries, in stored order,
    one multiply and one add per entry. torch has no fused multiply-add here
    (separate kernels), so every y is the same float64 value as scipy's.
    Rows are sorted by entry count (descending): term j is added to the
    first n_j rows only, so there is no padding. The result is in sorted
    row order; `order` maps it back (row i of the result is row order[i]).
    """

    def __init__(self, A, device, col_map=None):
        import torch
        c = np.diff(A.indptr)
        self.order = np.argsort(-c, kind='stable')
        cs = c[self.order]
        start = A.indptr[:-1][self.order]
        self.nj, self.idx, self.val = [], [], []
        for j in range(int(c.max()) if c.size else 0):
            n_j = int((cs > j).sum())
            ix = A.indices[start[:n_j] + j].astype(np.int64)
            if col_map is not None:
                ix = col_map[ix]
            self.nj.append(n_j)
            self.idx.append(torch.from_numpy(ix).to(device))
            self.val.append(torch.from_numpy(
                A.data[start[:n_j] + j].astype(np.float64)).to(device)[:, None])
        self.shape = A.shape
        self.device = device

    def __call__(self, x):
        import torch
        y = torch.zeros((self.shape[0], x.shape[1]), dtype=torch.float64,
                        device=self.device)
        for n_j, ix, val in zip(self.nj, self.idx, self.val):
            y[:n_j] += val * x[ix]
        return y


def _laplacian_smoothing_torch(points, laplace, fuzz_factor, maxiter, ld,
                               normsqr):
    """
    The loop of _laplacian_smoothing_blocks on a CUDA GPU with torch, with
    the same operations, dtypes and summation order (sparse products: see
    _EllMatrix; numpy's float64 steps on float32 arrays are done in float64
    and rounded to float32, as numpy does). The result matched the CPU loop
    bitwise on a patient segmentation. Rows of the operator with no entries
    are dropped: their dual values stay 0 and never reach the points.
    """
    import torch
    torch.use_deterministic_algorithms(True)
    dev = torch.device('cuda')

    assert points.ndim == 2 and points.shape[1] == 3
    m, n = laplace.shape[0] // 3, points.shape[0]
    assert laplace.shape == (3 * m, 3 * n)
    L = laplace.tocsr()[:m, :n]
    L = L[np.diff(L.indptr) > 0]
    LT = L.T.tocsr()
    LT.sort_indices()

    A = _EllMatrix(L, dev)                    # dual values p are kept in A's row order
    pos = np.empty(L.shape[0], dtype=np.int64)
    pos[A.order] = np.arange(L.shape[0])
    AT = _EllMatrix(LT, dev, col_map=pos)     # same entries, columns point into sorted p
    back = torch.from_numpy(np.argsort(AT.order)).to(dev)

    pts = torch.from_numpy(points.astype(np.float64)).to(dev)
    ff = torch.from_numpy(np.asarray(fuzz_factor)).to(dev)
    u = pts.clone()
    u_ = pts.clone()
    p = torch.zeros((L.shape[0], 3), dtype=torch.float32, device=dev)

    sigma = 1.0 / np.sqrt(np.sqrt(normsqr))
    tau = 1.0 / np.sqrt(np.sqrt(normsqr))
    if ld is not None:
        nfac = tau * ld / (1.0 + tau*ld)
        mfac = 1.0 / (1.0 + tau*ld)

    def clip(v):                              # spherical_clipping, same steps
        diff_norm = (v - pts) / ff
        sq = diff_norm**2
        norm = torch.sqrt(sq[:, 0] + sq[:, 1] + sq[:, 2])
        norm = torch.where(norm < 1., torch.ones_like(norm), norm)
        return pts + (diff_norm / norm[:, None]) * ff

    for i in range(maxiter):
        p = (p.double() + sigma * A(u_)).float()   # numpy: p += ... (float64, then float32)
        p = (p.double() / (1 + sigma)).float()     # numpy: p /= np.float64
        v = u - tau * AT(p.double())[back]
        if ld is None:
            v = clip(v)
        else:
            v = nfac * clip(v) + mfac * v
        u_ = 2.0*v - u
        u = v

        if i % 10 == 0:
            tpl = '\rSmoothing progress at {:3.0%} (GPU)'
            sys.stdout.write(tpl.format(float(i) / maxiter))
            sys.stdout.flush()

    sys.stdout.write('\n')
    return u.cpu().numpy().T

def spherical_clipping(coordinates, centres, radius):
    """
    Clamp the coordinates such that they lie withing the given radius of their
    corresponding centres.
    """
    
    # Sanity checks
    assert coordinates.ndim == 2 and coordinates.shape[1] == 3
    assert centres.ndim == 2 and centres.shape[1] == 3

    # Get vector to points from their centres
    diff = coordinates - centres

    # Normalise by radius (allows radius to be scalars or per-coordinate)
    diff_norm = diff / radius

    # Calculate the relative (to the radius) distance to the points
    norm = np.sqrt((diff_norm**2).sum(axis=1))
    
    # Make sure points inside the radius are not adjusted
    norm[np.where(norm < 1.)] = 1.
    
    # Apply the adjustment
    diff_norm = diff_norm / norm[:, np.newaxis]
    diff = diff_norm * radius

    # Get the full coordinates and return
    return centres + diff

def axis_clipping(coordinates, centres, maxdistance):
    """
    Clamp the coordinates to given distances along each Cartesian axis..

    Parameters
    ----------
    coordinates : np.array
        The coordinates to be clamped
    centres : np.array
        The centre of the clamping region
    maxdistance : array-like, length 3
        The max distance of coordinates from their centres along each axis.
        Entries can be None to indicate no clamping.
    """

    # Input checks
    assert coordinates.ndim == 2 and coordinates.shape[1] == 3
    assert centres.ndim == 2 and centres.shape[1] == 3
    assert len(maxdistance) == 3

    for icoord, dist in enumerate(maxdistance):
        
        # Ignore coordinates with no clamping applied
        if dist is None:
            continue
        
        if dist == 0.:
            # Simply clamp the values to the centre
            coordinates[:,icoord] = centres[:,icoord]
            continue

        # Get this coordinate's difference from midpoint
        diff = coordinates[:,icoord] - centres[:,icoord]
        
        # Get the relative size to limit
        norm = np.abs(diff) / dist

        # Make sure points inside the limit are not adjusted
        norm[np.where(norm < 1.)] = 1.

        # Apply the adjustment
        diff = diff / norm

        # Assign new values
        coordinates[:,icoord] = centres[:,icoord] + diff

    # Get the adjusted coordinates
    return coordinates
