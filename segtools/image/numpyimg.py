
import numpy as np
from segtools.vtkcompat import vtk
from vtk.util import numpy_support as vtknp

__all__ = ['vtkimage_to_numpy',
           'numpy_to_vtkimage']

def vtkimage_to_numpy(image):
    """
    Get the data array from a vtk image in the way we would like to use it
    (meaning element 0,0,0 is at the origin and axes form a RHS coordinate)
    system.
    """
    assert isinstance(image, vtk.vtkImageData)
    data = vtknp.vtk_to_numpy(image.GetPointData().GetArray(0))
    assert data.ndim == 1, 'Should be a grayscale image'
    dim = image.GetDimensions()[::-1]
    data = data.reshape(*dim).T
    return data

class vtkImageDataMod(vtk.vtkImageData):
    """
    Hacked vtkImageData class adding an additional method.
    """

    def StoreReference(self, reference):
        """
        Hold a reference to a Python object to prevent garbage collection
        while this vtk object exists.
        """
        self._reference = reference

def numpy_to_vtkimage(array, shape, resolution, origin=None):
    """
    Create a vtkImageData object from the provided array and resolution/
    origin information.
    """

    assert isinstance(array, np.ndarray)
    assert array.ndim == 3
    assert len(resolution) == 3
    assert len(shape) == 3
    assert origin is None or len(origin) == 3
   
    flat = array.flatten()
    vtk_data_array = vtknp.numpy_to_vtk(flat)

    image = vtkImageDataMod()
    image.SetDimensions(shape)
    image.SetSpacing(resolution)

    if origin is not None:
        image.SetOrigin(origin)

    points = image.GetPointData()
    points.SetScalars(vtk_data_array)

    image.StoreReference(flat)

    return image
