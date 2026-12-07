
from segtools.image import numpyimg
from segtools.vtkcompat import vtk
import numpy as np

def autoslice(vtkimg):
    """
    Automatically extract a single slice from a volume.
    """
    
    # Get the slice
    npslice, org, res = autoslice_numpy(vtkimg)

    # Make a vtkimage of the needed volume
    slce = vtk.vtkImageData()
    slce.SetOrigin(org)
    slce.SetDimensions(npslice.shape[0], npslice.shape[1], 1)
    slce.SetSpacing(res[0], res[1], 1)
    slce.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)

    # Retreive the numpy array
    npslce = numpyimg.vtkimage_to_numpy(slce)
    # Set the data
    npslce[:,:,0] = npslice

    slce.Modified()

    return slce

def autoslice_numpy(vtkimg):
    """
    Automatically extract a single slice from a volume, and return as numpy
    array.
    """

    # Get numpy array
    npimg = numpyimg.vtkimage_to_numpy(vtkimg)

    # Determine slice plane
    for axis in range(3):
        # Compress other dimensions
        compressed = npimg.sum(axis=((axis+1)%3, (axis+2)%3))
        # Check if only one slice had data in it
        if (compressed != 0).sum() == 1:
            islice = compressed.argmax()
            break
    else:
        raise Exception('Slice not detected')
    
    org = np.array(vtkimg.GetOrigin())
    res = np.array(vtkimg.GetSpacing())
    org[axis] += res[axis] * islice

    if axis == 0:
        npslice = npimg[islice,:,:]
        res = res[[1,2]]
    elif axis == 1:
        npslice = npmg[:,islice,:]
        res = res[[0,2]]
    elif axis == 2:
        npslice = npimg[:,:,islice]
        res = res[[0,1]]

    return npslice, org, res
