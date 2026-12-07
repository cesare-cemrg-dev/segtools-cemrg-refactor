"""
This module introduces the concept of a 'mergable surface mesh'. Multiple such
surface meshes may be represented by the MergeableSurfaceMesh class and merged
by the help of the related GlobalPoints class.
"""

from segtools.polydata.tools import extract_edges
import numpy as np
from segtools import image
from segtools import operators
from segtools.vtkcompat import vtk
from segtools import vtknumpy

class PointInfo(object):
    """
    Simple object to store some information about a point.
    """

    def __init__(self, index):
        self._membership = {}
        self._global     = int(index)
        self._tags       = set()

    def add_membership(self, component, index):
        """
        Assign this point as belonging to a surfacemesh.

        Parameters
        ----------
        label : MergeableSurfaceMesh
            The component this belongs to
        index : int
            The local index of this point on that component
        """
        assert isinstance(component, MergeableSurfaceMesh)
        self._membership[component] = int(index)

    def add_tag(self, tag):
        """
        Add an integer tag to this point.

        Parameters
        ----------
        tag : int
            The tag to add
        """
        self._tags.add(int(tag))

    def has_tag(self, tag):
        """
        Test if this point has a given tag.

        Parameters
        ----------
        tag : int
            The tag to check

        Returns
        -------
        bool
            If the point has the tag
        """
        return int(tag) in self._tags

    def iglobal(self):
        """
        Return the global index for this point. Causes an error if not set.

        Returns
        -------
        int
            The global index
        """
        return self._global

    def __eq__(self, other):
        return self.iglobal() == other.iglobal()

    def __hash__(self):
        return self.iglobal()

    def update_coordinate(self, coord):
        """
        Update this point in all its components to the specified coordinate.

        Parameters
        ----------
        coord : array-like
            A 3-element array with the coordinates for this point
        """
        for component, local in zip(self._membership.keys(), self._membership.values()):
            component.assign_point(local, coord)

class GlobalPoints(object):
    """
    The global points list, and information about each point's ownership.
    """

    def __init__(self):
        self._points  = dict()
        self._npoints = 0
        self._mapping = None
        self._intag   = {}

    def merge(self, component):
        """
        Merge the points from a MergeableSurfaceMesh into the global list.

        Parameters
        ----------
        component : MergeableSurfaceMesh
            The component whose points are to be merged
        """

        # Sanity check
        assert isinstance(component, MergeableSurfaceMesh)

        # Since we're adding new points
        self.invalidate_mappings()

        # Collect a list of the global points
        component_points = []

        # Store membership for reverse mapping
        for i, point in enumerate(component.points()):

            try:
                gpoint = self._points[tuple(np.copy(point))]

            except KeyError:
                gpoint = PointInfo(self._npoints)
                self._npoints += 1
                self._points[tuple(np.copy(point))] = gpoint

            gpoint.add_membership(component, i)

            component_points.append(gpoint)

        return component_points
    
    def invalidate_mappings(self):
        """
        Force the regeneration of the mappings the next time they are needed.
        """
        self._mapping = None
        self._intag = {}

    def generate_mapping(self):
        """
        Generate (if needed) and return the mapping objects.

        Returns
        -------
        array
            Shape (n,3) array of the global points
        list of PointInfo
            Length n list for the reverse mapping
        """

        if self._mapping is not None:
            return self._mapping
        
        # Initialise an array for the global points list
        global_pts = np.empty((self._npoints, 3), dtype='float32')

        # Create a list to store an ordered list of pointinfo for the reverse
        # mapping
        reverse_mapping = [None] * self._npoints

        # Loop over points

        for point, pointinfo in zip(self._points.keys(), self._points.values()):
            
            # Store the coordinate in the global points array
            global_pts[pointinfo.iglobal(),:] = np.array(point)

            # Store the point info for the reverse mapping
            reverse_mapping[pointinfo.iglobal()] = pointinfo

        # Save and return the mappings
        self._mapping = global_pts, reverse_mapping
        return self._mapping

    def in_tag(self, tag):
        """
        Return a boolean array indicating if each point is in a tag.

        Parameters
        ----------
        tag : int
            The tag to filter by
        """
        
        # Make sure an int
        tag = int(tag)
        
        # Skip generation if cached
        if tag in self._intag:
            return self._intag[tag]
        
        # Build truth array
        intag = np.zeros(self.npoints(), dtype=bool)
        for point in iter(self._points.values()):
            if point.has_tag(tag):
                intag[point.iglobal()] = True

        # Cache the result
        self._intag[tag] = intag

        return intag

    def filter(self, operator_string):
        """
        Return a boolean array indicating if the points match the tag filters.
        """
        
        # Wrap the in_tag method in a custom object that plays nicely with the
        # operator module
        class KeyMapper(object):
            def __init__(self, func):
                self._func = func
            def __getitem__(self, key):
                return self._func(key)
        intag = KeyMapper(lambda key: self.in_tag(int(key)))

        return operators.process(operator_string, intag)

    def points(self):
        """
        Get a numpy array of all points.

        Returns
        -------
        array
            Shape (n,3) array of the global points
        """
        return self.generate_mapping()[0]

    def npoints(self):
        """
        Return the number of points in the global list.
        
        Returns
        -------
        int
            The total number of points
        """
        return len(self._points)

    def assign_points(self, coordinates):
        """
        Given a numpy array matching the global points, assign onto original
        objects.

        Parameters
        ----------
        coordinates : array-like
            The new coordinates, should be shape (n,3)
        """

        # Sanity check
        assert coordinates.shape == (self.npoints(), 3)

        # Get the reverse mapping
        reverse_mapping = self.generate_mapping()[1]

        # Loop over the points and assign new values
        for i, coord in enumerate(coordinates):
            reverse_mapping[i].update_coordinate(coord)

        # Global points list will have changed
        self.invalidate_mappings()
    
    def coord_to_global(self, coord):
        """
        Determine the global point index from its coordinate.

        Parameters
        ----------
        coord: array-like
            The coordinate to find the global index for
        
        Returns
        -------
        int
            The global index of the point
        """

        # Make sure mapping is generated so that global points are set
        self.generate_mapping()

        # Look up point
        return self._points[tuple(coord)].iglobal()

class Triangle(object):
    """
    Simple triangle object to facilitate easier comparisons.
    """
    def __init__(self, v0, v1, v2):
        self._vertices = np.array([v0, v1, v2])
        self._sorted   = np.array(sorted([v0, v1, v2]))
    def __hash__(self):
        return hash(self._sorted.tostring())
    def __eq__(self, other):
        return (self._sorted == other._sorted).all()
    def __array__(self):
        return self._vertices

class MergeableSurfaceMesh(object):
    """
    A surface mesh that can be merged with others sharing points and edges.

    This class wraps a vtkPolyData object, and together with the GlobalPoints
    class provides functionality for identifying shared points.

    Parameters
    ----------
    polydata : vtkPolyData
        The surface mesh bounding this segmentation component
    """

    def __init__(self, polydata):
        # Save the polydata
        self._polydata = polydata
        # Extract the points and edges of the polydata as numpy arrays
        self._points, self._edges, self._tris = extract_edges(polydata)

    def points(self):
        """
        Get the points array for this component.

        Returns
        -------
        array
            Shape (n,3) array of the coordinates of the points
        """
        return self._points

    def assign_point(self, i, coord):
        """
        Assign a new value for the coordinate of a point.

        Parameters
        ----------
        i : int
            The index of the point
        coord : array-like
            Length 3 array of the new coordinate
        """
        self._points[i,:] = coord

    def nedges(self):
        """
        Return the number of edges in this component.

        Returns
        -------
        int
            The number of edges
        """
        return len(self._edges)

    def edges_global(self, global_points):
        """
        Get the label's edges with global point ordering.

        Given a global points object, this method will use the coordinates of
        each point to determine its global index. A list of global index pairs
        for each line is generated and returned.

        Parameters
        ----------
        global_points : GlobalPoints
        """
        
        # Sanity check
        assert isinstance(global_points, GlobalPoints)
        
        # Get the points array
        pts = self.points()

        edges = []

        for edge in self._edges:

            # Map the coordinates of the ends of the edge to a global index
            p0 = global_points.coord_to_global(pts[edge[0],:])
            p1 = global_points.coord_to_global(pts[edge[1],:])

            # Store the edge in increasing index order
            if p0 < p1:
                edges.append((p0, p1))
            else:
                edges.append((p1, p0))

        # Return the computed edges
        return edges

    def triangles_global(self, global_points):
        """
        Get the label's triangles with global point ordering.

        Given a global points object, this method will use the coordinates of
        each point to determine its global index. A list of global index triples
        for each line is generated and returned.

        Parameters
        ----------
        global_points : GlobalPoints
        """
        
        # Sanity check
        assert isinstance(global_points, GlobalPoints)
        
        # Get the points array
        pts = self.points()

        tris = []

        for tri in self._tris:

            # Map the coordinates of the vertices to a global index
            v = [global_points.coord_to_global(pts[tri[i],:])
                    for i in range(3)]
            
            tris.append(Triangle(*v))

        # Return the computed tris
        return tris

class MergedSurfaceMeshCollection(object):
    """
    A collection of mergeable surfaces.

    Parameters
    ----------
    external_surface : MergeableSurfaceMesh
        The external surface of this object
    internal_surfaces : list of MergeableSurfaceMesh
        Surfaces internal to the object - may have common points and edges with
        each other and the external surface
    """

    def __init__(self, external_surface, *internal_surfaces):
        
        # Sanity check
        assert isinstance(external_surface, MergeableSurfaceMesh)
        for item in internal_surfaces:
            assert isinstance(item, MergeableSurfaceMesh)

        self._external = external_surface
        self._internal = internal_surfaces

    def surface_edges(self, global_points):
        """
        Yield successively smaller sets of unique edges for the surfaces in this
        segmentation object.

        Parameters
        ----------
        global_points : GlobalPoints
            The global points object to use for point indexing

        Yields
        ------
        array
            Shape (n,2) array of edges in each non-degenerate surface component
        """

        # Yield the external surface edges first
        # TODO remove sorting
        eset = set([tuple(sorted(e)) for e in self._external.edges_global(global_points)])
        yield np.array(list(eset))

        # Build list of sets of other surfaces' edges
        edge_sets = [set([tuple(sorted(e)) for e in comp.edges_global(global_points)])
                     for comp in self._internal]

        # Remove external edges from all internal
        for edges in edge_sets:
            edges.difference_update(eset)

        # Loop until remaining edge sets processed
        while len(edge_sets) > 0:
            
            # Sort by number of edges remaining (ascending)
            edge_sets = sorted(edge_sets, key=lambda s:len(s))

            # Get largest set of edges (largest is last)
            next_edges = edge_sets.pop()
            if len(next_edges) > 0: # Skip zero size edge sets
                yield np.array(list(next_edges))

            # Remove edges from other sets
            for edges in edge_sets:
                edges.difference_update(next_edges)
        
        ##TODO: change back to use largest image volume?
        ## Sort in ascending order - pop will take last by default
        #for comp in sorted(self._components, key=lambda c:c.nedges()):
        #    edges = comp.edges_global(global_points)
        #    eset = set([tuple(sorted(e)) for e in edges]) # TODO no need to sort any more
        #    edge_sets.append(eset)

        #while len(edge_sets) > 0:
        #    
        #    # Get largest set of edges
        #    next_edges = edge_sets.pop()
        #    if len(next_edges) > 0: # Skip zero size edge sets
        #        yield np.array(list(next_edges))

        #    # Remove edges from other sets
        #    for edges in edge_sets:
        #        edges.difference_update(next_edges)
        #    
        #    # Re-sort
        #    edge_sets = sorted(edge_sets, key=lambda s:len(s))

    def surface_triangles(self, global_points):
        """
        Yield successively smaller sets of unique triangles for the surfaces in
        this segmentation object.

        Parameters
        ----------
        global_points : GlobalPoints
            The global points object to use for point indexing

        Yields
        ------
        array
            Shape (n,3) array of edges in each non-degenerate surface component
        """

        gp = global_points

        # Yield the external surface edges first
        tset = set(self._external.triangles_global(gp))
        yield np.array([np.array(t) for t in tset])

        # Build list of sets of other surfaces' edges
        tri_sets = [set(comp.triangles_global(gp)) for comp in self._internal]

        # Remove external edges from all internal
        for tris in tri_sets:
            tris.difference_update(tset)

        # Loop until remaining edge sets processed
        while len(tri_sets) > 0:
            
            # Sort by number of edges remaining (ascending)
            tri_sets = sorted(tri_sets, key=lambda s:len(s))

            # Get largest set of edges (largest is last)
            next_tris = tri_sets.pop()
            if len(next_tris) > 0: # Skip zero size edge sets
                yield np.array([np.array(t) for t in next_tris])

            # Remove edges from other sets
            for tris in tri_sets:
                tris.difference_update(next_tris)

    def merged_polydata(self, global_points):
        """
        Merge all surfaces into a single vtkPolyData.
        """

        points = vtknumpy.numpy_to_vtkpoints(global_points.points())

        tris = np.vstack(list(self.surface_triangles(global_points)))
        cells = vtknumpy.numpy_to_vtkcellarray(tris)

        pdata = vtk.vtkPolyData()
        pdata.SetPoints(points)
        pdata.SetPolys(cells)

        return pdata
    
    def surface_polydata(self, global_points):
        """
        Yield separate polydata objects for each surface.
        """

        gpoints_array = global_points.points()

        for tris in self.surface_triangles(global_points):
            
            # Reduce to only the points needed for this surface
            surf_pt_idx = np.unique(tris)
            surf_points = gpoints_array[surf_pt_idx,:]

            reverse_map = np.ones(gpoints_array.shape[0], dtype=int) * -1
            reverse_map[surf_pt_idx] = np.arange(len(surf_pt_idx))

            tris_local = reverse_map[tris]

            vtkpts   = vtknumpy.numpy_to_vtkpoints(surf_points)
            vtkcells = vtknumpy.numpy_to_vtkcellarray(tris_local)

            pdata = vtk.vtkPolyData()
            pdata.SetPoints(vtkpts)
            pdata.SetPolys(vtkcells)

            yield pdata
