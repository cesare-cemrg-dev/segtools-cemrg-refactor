"""
Code related to multilabel segmentations.
"""

import sys
import numpy as np

from segtools import vtknumpy
from segtools.polydata import render
from segtools.polydata import mergeablesurface as mgsf
from segtools import vtknumpy
from segtools import image

def sort_labels(labels, vtkimg):
    """
    Sort labels by image volume.
    """

    img = vtknumpy.vtkimage_to_numpy(vtkimg)

    labels = sorted(labels, key=lambda x: np.count_nonzero(img==x))

    return labels[::-1] # Reverse to decreasing volume order

class MultilabelSegmentation(object):
    """
    This class represents a multilabel segmentation.
    """

    def __init__(self, vtkimage, label_groups):
        self._objects = []
        for lgroup in label_groups:
            obj = MultilabelSegmentationObject(vtkimage, lgroup)
            self._objects.append(obj)

    def merge_surfaces(self):
        global_points = mgsf.GlobalPoints()
        collections = []
        for obj in self._objects:
            collections.append(obj.as_mergedsurfacecollection(global_points))
        return global_points, collections

    def bounding_box(self):
        """
        Determine the bounding box of this segmentation.
        """

        lower = []
        upper = []
        
        # Accumlate bounds for all objects
        for obj in self._objects:
            bounds = obj.bounding_box()
            lower.append(bounds[0])
            upper.append(bounds[1])
        
        # Get outer bounds
        lower = np.array(lower).min(axis=0)
        upper = np.array(upper).max(axis=0)
        
        return lower, upper

    def render_numpy(self, imshape, resolution, origin, *args, **kwargs):
    
        # Prepare volume for rendered image stack
        volume = np.zeros(imshape[::-1], dtype=np.uint8)
    
        for obj in self._objects:

            # Render this object
            nprender = obj.render_numpy(imshape, resolution, origin,
                                        *args, **kwargs)

            # Add to combined volume
            mask = nprender != 0
            volume[mask] = nprender[mask]

        return volume

    def render(self, imshape, resolution, origin, *args, **kwargs):
        volume = self.render_numpy(imshape, resolution, origin, *args, **kwargs)
        return vtknumpy.numpy_to_vtkimage(volume, imshape, resolution, origin)

    def polydata(self):
        """
        Iterate over all contained polydata.
        """
        for obj in self._objects:
            for pdat in obj.polydata():
                yield pdat

class MultilabelSegmentationObject(object):
    """
    Represents an object (a collection of labels whose external surface is more
    important than the internal interfaces) in a multilabel image segmentation.

    This class stores the segmentation labels internally using surface meshes
    bounding the image labels of this object. The image volume may then be
    re-rendered using the appropriate methods.

    Parameters
    ----------
    vtkimage : vtkImageData
        The segmented image volume
    labels : list of int
        The labels present in the above image volume that correspond to this
        object
    """
    
    def __init__(self, vtkimage, labels):

        # Sort labels by image volume size
        self._labels = sort_labels(labels, vtkimage)

        # Construct polydata bounding the segmentation, subtracting one label at
        # a time by the order in the sorted labels.

        # This is achieved by first inverting the mask of the full object:
        mask = image.in_(vtkimage, self._labels)
        negative = image.eq(mask, 0)
        
        # (and storing its bounding surface):
        self._negative_boundaries = [image.discrete_marching_cubes(negative)]
    
        # and then adding the mask of successive labels to this negative to
        # effectively take away that label from the negative. The inner surfaces
        # are thereby constructed from the bounding surfaces of this negative:

        # Take away first label
        negative = image.or_(negative, image.eq(vtkimage, self._labels[0]))
    
        for lab in self._labels[1:]:

            # Store the negative boundary
            boundary = image.discrete_marching_cubes(negative)
            self._negative_boundaries.append(boundary)

            # Remove the next label from the negative
            negative = image.or_(negative, image.eq(vtkimage, lab))

    def as_mergedsurfacecollection(self, global_points):

        assert isinstance(global_points, mgsf.GlobalPoints)
       
        # Wrap each polydata as a MergeableSurfaceMesh
        merged_surfaces = [mgsf.MergeableSurfaceMesh(pdata)
                           for pdata in self._negative_boundaries]

        # Merge the points of each surface into the global points list, keeping
        # a set of the returned points in each surface
        ptsets = []
        for surf in merged_surfaces:
            ptsets.append(set(global_points.merge(surf)))

        # The points bounding label i can be found from the symmetric difference
        # of the points on negative_boundaries i and i+1
        for l, pset1, pset2 in zip(self._labels[:-1], ptsets[:-1], ptsets[1:]):
            label_boundary = pset1.symmetric_difference(pset2)
            # Assign this label as a tag on these points
            map(lambda p: p.add_tag(l), label_boundary)

        # The points bounding the last label can be found from the points of the
        # last negative_boundary - it is the innermost surface
        map(lambda p: p.add_tag(self._labels[-1]), ptsets[-1])
            
        # Return the collection of merged surfaces
        return mgsf.MergedSurfaceMeshCollection(*merged_surfaces)

    def bounding_box(self):
        """
        Determine the bounding box of this object.
        """

        lower = []
        upper = []
        
        # Accumlate bounds for all objects
        for pdata in self._negative_boundaries:
            bounds = pdata.GetBounds()
            lower.append(bounds[::2])
            upper.append(bounds[1::2])
        
        # Get outer bounds
        lower = np.array(lower).min(axis=0)
        upper = np.array(upper).max(axis=0)
        
        return lower, upper

    def render_numpy(self, imshape, resolution, origin, *args, **kwargs):
        """
        Render the image tags for this object and return as a numpy array.
        """

        # Select rendering backend (cairo by default, vtk stencil fallback)
        render_fn = render.resolve_render_method(kwargs.pop('method', 'cairo'))

        # Prepare volume for rendered image stack
        volume = np.zeros(imshape[::-1], dtype=np.uint8)

        for label, negbound in zip(self._labels, self._negative_boundaries):

            # Write status message
            sys.stdout.write('Rendering label {}...'.format(label))
            sys.stdout.flush()

            binary = render_fn(negbound,
                               imshape, resolution, origin,
                               verbose=False,
                               *args, **kwargs)
            mask = binary != 0
            volume[mask] = label

            # Write status message
            sys.stdout.write(' Done.\n')
            sys.stdout.flush()

        return volume

    def polydata(self):
        """
        Iterate over all contained polydata.
        """
        for pdat in self._negative_boundaries:
            yield pdat
