
from segtools import image

def convert(infile, outfile,
            resolution=None, # Override the input data's resolution
            extent=None,     # Specify image stack size
            origin=None,     # Override image origin
            binary=False,    # write binary or ascii
            dicom=False):


    # Read in the file
    if dicom:
        img = image.read(infile, fmt='dicom')
    else:
        img = image.read(infile)

    # Apply any of the specified metadata (!) changes
    if resolution is not None:
        assert len(resolution) == 3
        img.SetSpacing(resolution)

    if extent is not None:
        assert len(extent) == 3
        spacing = [e/d for e, d in zip(extent, img.GetDimensions())]
        img.SetSpacing(spacing)

    if origin is not None:
        assert len(origin) == 3
        img.SetOrigin(origin)

    # Check for 32bit integer overflow which Tarantula can not handle
    #if 2**(32-1) > (img.GetDimensions()[0]*img.GetDimensions()[1]*img.GetDimensions()[2]):
    #    print "Image array size exceeds 32bit integer limit of Tarantula!"
    
    # for some strange reason the above if does not work
    print("Imagestack size:  {0:10d}".format(img.GetDimensions()[0]*
                                             img.GetDimensions()[1]*
                                             img.GetDimensions()[2]))
    print("Imagestack limit: {0:10d}".format(2**(32-1)))
    
    # Write out the image
    image.write(img, outfile, binary=binary)
