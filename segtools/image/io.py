#!/usr/bin/env python3
"""
segtools.image.io

Functionality for reading and writing image types in smoother
"""

import os
import numpy as np

from segtools.vtkcompat import vtk
from segtools.image import extraio

__all__ = ['read',
           'write']

def read(filename, fmt=None, dtype=None, verbose=False):
    """
    Read a volume or image stack from a file
    """

    if not isinstance(filename, str):
        filename = filename.encode('utf-8')

    # Check file exists
    if '%' in filename:
        if (not os.path.isfile(filename % 0) and
            not os.path.isfile(filename % 1)):
            # Neither 0-file or 1-file exists
            raise Exception('No file found with pattern {}'.format(filename))
    else:
        if not os.path.isfile(filename):
           raise Exception('Cannot find file {}'.format(filename))
        
    # Determine format
    fmt = get_format(filename, fmt)

    # Special case, DICOM reader takes directory
    if fmt == 'dicom':
        assert os.path.isdir(filename)
        reader = vtk.vtkDICOMImageReader()
        reader.SetDirectoryName(filename)
        reader.Update()
        return reader.GetOutput()

    # Map formats to readers
    seq_readers = {'bmp':  vtk.vtkBMPReader,
                   'jpeg': vtk.vtkJPEGReader,
                   'png':  vtk.vtkPNGReader,
                   'tiff': vtk.vtkTIFFReader}
    vol_readers = {#'nifti': vtk.vtkNIFTIImageReader,
                   'vtk':   vtk.vtkStructuredPointsReader,
                   'vox':   extraio.vtkVoxReader,
                   'nrrd':  extraio.vtkNRRDReader,
                   'inr':   extraio.vtkINRReader}

    # Read the data and return it
    if fmt in seq_readers:
        reader = seq_readers[fmt]()
        fnames = vtk.vtkStringArray()
        for i in range(10000):
            f = filename % i
            if os.path.exists(f): fnames.InsertNextValue(f)
            elif i > 0: break
        reader.SetFileNames(fnames)
        reader.Update()
        img = reader.GetOutput()

        # Default slice thickness to first spacing size
        spacing = img.GetSpacing()
        spacing = (spacing[0], spacing[1], spacing[0])
        img.SetSpacing(spacing)

    elif fmt in vol_readers:
        reader = vol_readers[fmt]()
        reader.SetFileName(filename)
        reader.Update()
        img = reader.GetOutput()
        if fmt=='vox':
          #spacing        = reader._importer.GetDataSpacing()
          spacing        = img.GetSpacing()
          img.SetSpacing = spacing

    else:
        raise Exception('Invalid file format {}'.format(fmt))

    assert img.GetPointData().GetNumberOfArrays() != 0
    
    if verbose:
        print('Input image stack info:')
        print_stack_info(img)
    
    if dtype is None:
        return img
    
    else:
        # Get vtk data type
        dtypes = {
            'bit':            vtk.VTK_BIT, 
            'char':           vtk.VTK_CHAR, 
            'signed char':    vtk.VTK_SIGNED_CHAR, 
            'unsigned char':  vtk.VTK_UNSIGNED_CHAR, 
            'short':          vtk.VTK_SHORT, 
            'unsigned short': vtk.VTK_UNSIGNED_SHORT, 
            'int':            vtk.VTK_INT, 
            'unsigned int':   vtk.VTK_UNSIGNED_INT, 
            'long':           vtk.VTK_LONG, 
            'unsigned long':  vtk.VTK_UNSIGNED_LONG, 
            'float':          vtk.VTK_FLOAT, 
            'double':         vtk.VTK_DOUBLE
        }
        
        if dtype in dtypes.values():
            pass
        else:
            dtype = dtypes[dtype]
        
        # Cast to specified data type
        cast = vtk.vtkImageCast()
        cast.SetInputData(img)
        cast.SetOutputScalarType(dtype)
        cast.ClampOverflowOn()
        cast.Update()
        return cast.GetOutput()

def write(vtkimage, filename, encoding=None, fmt=None, binary=False, verbose=False):
    """
    Write an image to a file or file series, depending on format
    """
    
    # Sanity checks
    assert isinstance(vtkimage, vtk.vtkImageData)
    assert isinstance(filename, str)
    
    # Determine format
    fmt = get_format(filename, fmt)

    # Map formats to writers
    seq_writers = {'bmp':  vtk.vtkBMPWriter,
                   'jpeg': vtk.vtkJPEGWriter,
                   'png':  vtk.vtkPNGWriter,
                   'tiff': vtk.vtkTIFFWriter}
    vol_writers = {#'nifti': vtk.vtkNIFTIImageWriter,
                   'vtk':   vtk.vtkStructuredPointsWriter,
                   'vti':   vtk.vtkXMLImageDataWriter,
                   'vox':   extraio.vtkVoxWriter,
                   'nrrd':  extraio.vtkNRRDWriter,
                   'inr':   extraio.vtkINRWriter}

    # Write out the data
    if fmt in seq_writers:
        writer = seq_writers[fmt]()
        writer.SetFilePattern(filename)
        writer.SetInputData(vtkimage)
        writer.Write()

    elif fmt in vol_writers:
        writer = vol_writers[fmt]()
        writer.SetFileName(filename)
        writer.SetInputData(vtkimage)
        if binary:
            if isinstance(writer, vtk.vtkDataWriter):
                writer.SetFileTypeToBinary()
            if isinstance(writer, vtk.vtkXMLWriter):
                writer.SetDataModeToBinary()
        else:
            if isinstance(writer, vtk.vtkDataWriter):
                writer.SetFileTypeToASCII()
            if isinstance(writer, vtk.vtkXMLWriter):
                writer.SetDataModeToAppended()
                writer.SetEncodeAppendedData(0) # raw encoding
        if isinstance(writer, extraio.vtkNRRDWriter):
            if encoding is not None:
                writer.SetFileEncoding(encoding)
        writer.Write()

    else:
        raise Exception('Invalid file format {}'.format(fmt))

    if verbose:
        print('Output image stack info:')
        print_stack_info(vtkimage)
    
def get_format(filename, fmt=None):
    """
    Helper function to determine the format of a supplied
    filename
    """

    # Ignore .gz when determining format
    if filename.endswith('.gz'):
        filename = filename[:-3]

    # Only work out filename from path if no format specified
    if fmt is None:
        # Get file extension
        fmt = os.path.splitext(filename)[-1]
    
    # Clean extension
    fmt = fmt.lstrip('.')
 
    # Convert fmt to standard lower case name
    fmt = fmt.lower()
    fmtmap = {'jpg': 'jpeg',
              'tif': 'tiff',
              'nii': 'nifti'}
    if fmt in fmtmap:
        fmt = fmtmap[fmt]

    return fmt

def print_stack_info(vtkimage):
    dim = vtkimage.GetDimensions()
    tot = np.prod(dim)
    print('    size:    {0[0]}x{0[1]}x{0[2]} ({1} total)'.format(dim, tot))
    print('    origin:  {:.1f} {:.1f} {:.1f}'.format(*vtkimage.GetOrigin()))
    print('    spacing: {:.3f} {:.3f} {:.3f}'.format(*vtkimage.GetSpacing()))

# Verify given directory is valid
def tfExistDir(dir):
	if os.path.isdir(dir): 
		return True
	else:
		print(dir,  "does not exist!")
		return False
# end tfExistDir

# Verify given filename is valid
def tfExistFile(file):
	if os.path.isfile(file): 
		return True
	else:
		print(file,  "does not exist!")
		return False
# end tfExistFile
