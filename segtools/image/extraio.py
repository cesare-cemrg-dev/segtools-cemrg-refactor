"""
segtools.image.extraio

Additional vtk-style classes for reading/writing additional formats into vtk.
"""

import sys
import numpy as np
from vtk.util import numpy_support as vtknp

from segtools.vtkcompat import vtk
from segtools.exten import voxio
from segtools.image.numpyimg import *

class vtkGenericReader(object):
    """
    Simple class for use in the generic read function. Subclass and reimplement
    _read for new file formats.
    """
    def __init__(self):
        self._infile  = None
        self._importer = vtk.vtkImageImport()

    def SetFileName(self, filename):
        self._infile = filename

    def _read(self, filename):
        """
        Reimplement this function in subclass, returning four variables: the
        image as a numpy array, shape, origin, resolution, and orientation
        """
        raise NotImplementedError

    def Update(self):
        assert self._infile is not None

    def GetOutput(self):
        data, shape, origin, resolution, orientation = self._read(self._infile)
        return numpy_to_vtkimage(data, shape, resolution, origin)

class vtkGenericWriter(object):
    """
    Simple dummy class for use in the generic write function. Reimplement the
    _write method in subclasses to add new formats.
    """
    def __init__(self):
        self._outfile  = None
        self._vtkimage = None
        self._encoding = None

    def SetFileName(self, filename):
        self._outfile = filename

    def SetInputData(self, vtkimage):
        self._vtkimage = vtkimage

    def SetFileEncoding(self, value):
        self._encoding = value

    def Write(self):
        assert self._outfile  is not None
        assert self._vtkimage is not None
    
        # Do the writing
        data = vtknp.vtk_to_numpy(self._vtkimage.GetPointData().GetArray(0))
        dim = self._vtkimage.GetDimensions()
        data = data.reshape(*dim)
        
        ## in case the images are not stored with respect to standard 
        ## anatomical view following operations are required
        # data = data.reshape(dim[2], dim[1], dim[0])
        # data = data[:, ::-1, :]        # right handed cartesian coordinates system

        # The default datatype for output is int16. Change to uint8 if possible.
        if data.all() < pow(2,8):
            data = data.astype(np.uint8)
        
        # if the image stack is just black and white,
        # replace white (255) by 1
        if len(np.unique(data)) <= 2:
            data = np.clip(data, 0, 1)

        self._write(self._outfile, data, self._vtkimage.GetOrigin(),
                    self._vtkimage.GetSpacing(), None)

    def _write(self, filename, data, origin, resolution, orientation):
        """
        Reimplement this function in subclass
        """
        raise NotImplementedError

class vtkVoxReader(vtkGenericReader):

    def _read(self, filename):

        compressed = filename.endswith('.gz')
        data, resolution = voxio.read(filename, gzip=compressed)

        return data, data.shape, None, resolution, None

class vtkVoxWriter(vtkGenericWriter):

    def _write(self, filename, data, origin, resolution, orientation):

        if data.dtype != 'uint8':
            print('Changing data type from %s to uint8!' % str(data.dtype))
            data = data.astype('uint8')

        compress = filename.endswith('.gz')

        voxio.write(filename, data, resolution, gzip=compress)

class vtkNRRDReader(vtkGenericReader):

    def _read(self, filename):

        try:
            import nrrd
        except ImportError:
            raise ImportError('pynrrd not installed: Please install with pip'+
                              ' or your system package manager to read/write'+
                              ' nrrd files')

        data, hdr = nrrd.read(filename)    

        # nnrd labels vary depending on the type of data used for storage
        # e.g. Seg3D::unsigned char
        #      itksnap::unsigned short

        if 'axis mins' in hdr:
            origin =  hdr.get('axis mins')
        elif 'space origin' in hdr:
            origin = hdr.get('space origin')
        else:
            origin = [0, 0, 0]
            
        if 'spacings' in hdr:
            spacings = hdr.get('spacings')
        else:
            spacings = [hdr['space directions'][0][0],
                        hdr['space directions'][1][1],
                        hdr['space directions'][2][2]]

        # enforce numpy array structure
        origin   = np.asarray(origin,   dtype=float)
        spacings = np.asarray(spacings, dtype=float)

        return data.T, data.shape, origin, spacings, None
        
class vtkNRRDWriter(vtkGenericWriter):

    def _write(self, filename, data, origin, resolution, orientation):

        try:
            import nrrd
        except ImportError:
            raise ImportError('pynrrd not installed: Please install with pip'+
                              ' or your system package manager to read/write'+
                              ' nrrd files')
        
        # Build meta dictionary
        meta = {'spacings': list(resolution)}
        if origin is not None:
            meta['axis mins'] = list(origin)

        data_reshape = data.reshape(data.shape[::-1])

        if self._encoding is not None:
            meta['encoding'] = self._encoding

        #print('enforcing zero compression')
        meta['encoding'] = 'raw'

        nrrd.write(filename, data_reshape.T, header=meta)


# INR Image IO Functionality

# Based on:
#   http://serdis.dis.ulpgc.es/~krissian/InrView1/IOformat.html
#   https://github.com/CGAL/cgal/blob/master/CGAL_ImageIO/src/CGAL_ImageIO/inr.cpp

# Note:
#   It seems that INR supports origin and orientation information, as read/
#   written in the above file and explained in more detail in:
#   https://github.com/CGAL/cgal/blob/master/CGAL_ImageIO/include/CGAL/ImageIO.h

class vtkINRReader(vtkGenericReader):

    def _read(self, filename):

        with open(filename, 'rb') as fp:

            hdr = fp.read(256)
            
            # Sanity checks
            assert hdr.startswith('#INRIMAGE-4#{')
            assert hdr.rstrip().endswith('##}')
            
            # Process header into dict
            content = {}
            for line in hdr.split('\n'):
                if '=' in line:
                    key, val = line.strip().split('=')
                    content[key.upper()] = val
            
            # Get image dimensions
            shape = [int(content['XDIM']),
                     int(content['YDIM']),
                     int(content['ZDIM'])]

            # Get image resolution
            resolution = [float(content['VX']),
                          float(content['VY']),
                          float(content['VZ'])]

            # Get endianness
            if content['CPU'] in ['decm', 'alpha', 'pc']:
                endianness = '<' # little
            else:
                endianness = '>' # big

            # Get data type
            kind = {'float':          'f',
                    'signed fixed':   'i',
                    'unsigned fixed': 'u'}[content['TYPE']]

            # Get data size
            itemsize = int(content['PIXSIZE'].split()[0])/8

            # Construct numpy data type
            dtype = np.dtype(endianness + kind + str(itemsize))
            
            # Read data
            data = np.fromfile(fp, dtype=dtype)
        
        return data.reshape(shape), shape, None, resolution, None

class vtkINRWriter(vtkGenericWriter):

    def _write(self, filename, data, origin, resolution, orientation):

        # Prepare header
        hdr = '#INRIMAGE-4#{\n'

        hdr += 'XDIM={0}\n'.format(data.shape[0])
        hdr += 'YDIM={0}\n'.format(data.shape[1])
        hdr += 'ZDIM={0}\n'.format(data.shape[2])

        hdr += 'VDIM=1\n'

        hdr += 'VX={0}\n'.format(resolution[0])
        hdr += 'VY={0}\n'.format(resolution[1])
        hdr += 'VZ={0}\n'.format(resolution[2])

        inr_type = {'f': 'float',
                    'i': 'signed fixed',
                    'u': 'unsigned fixed'}[data.dtype.kind]
        hdr += 'TYPE={0}\n'.format(inr_type)

        # Following the example of CGAL_ImageIO
        if data.dtype.kind in ['i', 'u']:
            hdr += 'SCALE=2**0\n'

        bits = data.dtype.itemsize * 8
        hdr += 'PIXSIZE={0} bits\n'.format(bits)

        if data.dtype.byteorder in ['=', '|']:
            endianness = 'decm' if sys.byteorder == 'little' else 'sun'
        else:
            endianness = {'<': 'decm',
                          '>': 'sun'}[data.dtype.byteorder]
        hdr += 'CPU={0}\n'.format(endianness)

        # Add filler
        hdr += '\n' * (256 - len(hdr) - 4)

        # End header
        hdr += '##}\n'

        # Write file
        with open(filename, 'wb') as fp:
            
            # Write header
            fp.write(hdr)

            # Write content
            data.tofile(fp)

