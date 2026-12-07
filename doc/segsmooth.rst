.. _segsmooth:

=====================
Segmentation Smoother
=====================

The segmentation smoothing tool segsmooth follows, in general, a three step
process:

1. Generate surface mesh using Marching Cubes algorithm.
2. Smooth surface using Total Generalised Variation algorithm.
3. Render new segmentation volume at arbitraritly higher resolution.

Usage
=====

There are several usage modes for segsmooth, depending on whether you are
smoothing a binary or multi label segmentation, and how you wish to interpret
labels in the latter case.

.. note::

  A multi label segmentation is one which encodes anatomical or other regional
  information by means of different integer pixel values, as opposed to a
  binary segmentation which only records two values for tissue and non-tissue.
  This is useful information to preserve and later map to a model, as it
  facilitates the assignment of regional variations in tissue properties and
  boundary conditions.

All arguments of segsmooth can be inspected by running with the
``--help``/``-h`` option.
In general, you should specify a resolution for the output image with the
``--resolution``/``-r`` option, in the same units as the source image. Ideally,
the output image should be rendered at a finer resolution than the source, to
take advantage of the smoothing.

Binary Segmentation
-------------------

To smooth a binary segmentation, run with the 'binary' strategy (the default):

.. code-block:: bash

  segsmooth input.vtk output.vtk -s binary -r 0.2 0.2 0.2

By default, all non-zero voxels are treated as 'tissue'. To smooth a multi
label segmentation as a binary, specify the tissue values with the
``--tissue``/``-t`` option. For example, with voxel values 1, 2 and 3
representing tissue:

.. code-block:: bash

  segsmooth input.vtk output.vtk -s binary -t 1 2 3 -r 0.2 0.2 0.2

Multi Label Segmentation
------------------------

There are two available strategies for smoothing a multi label segmentation.
The first, and recommended, strategy is 'multisurf', which generates bounding
surfaces for each label value in the source image, merges them, and smooths the
resulting complex surface.

Without special treatment, applying the smoothing algorithm at three (or more)
way junctions of these surfaces results in unusual 'kinks' in the external
surface of the myocardium. In order to avoid this, the user must specify groups
of labels that together represent an 'object', such as all the segmented
tissue. The outer surface of this combined object is smoothed independently of
the inner interfaces between labels.

For example, consider the example of a multi label segmentation below. In this
segmentation, the labels 1, 2, 3 and 4 correspond to healthy myocardium, 5
corresponds to scar tissue and 11, 12, 13 and 14 correspond to segmentations of
the chamber cavities.

.. |label_group_explanation| image:: images/label_group_explanation.*

.. centered:: |label_group_explanation|

In order to smooth the outer surface of the myocardium without artifacts at the
interfaces of 3 or more labels, the myocardium should be specified as a single
label group. The other groups of labels present here are the LA/LV blood pools
and RA/RV blood pools, which should each be passed as a label group.

Label groups are specified on the command line with the
``--label-group``/``-l`` option:

.. code-block:: bash

  segsmooth input.vtk output.vtk -s multisurf \\
                                 -l 1 2 3 4 5 \\ # Myocardium
                                 -l 11 13     \\ # LV/LA blood pools
                                 -l 12 14     \\ # RV/RA blood pools
                                 -r 0.2 0.2 0.2

remap Strategy                                 
^^^^^^^^^^^^^^

An alternative strategy to the multisurf method is to first smooth the
segmentation by the binary method, then attempt to map tags to the new
segmentation from the source by a nearest neighbour approach.

In order to preserve the smoothing, voxels in the smoothed image whose nearest
neighbour is of a different binary value (0 nearest neighbour in source when
smoothed pixel is 1, and vice versa) are left unset, and are filled in by
dilation of successfully mapped voxels.

.. note::

  As this method only smooths the surface of the binary segmentation, it leaves
  undesirable rough internal interfaces in a multi label segmentation. The
  multisurf method is therefore recommended for most use cases.

To use the remap strategy, set it with the ``--strategy``/``-s`` option and
specify the tag values to be considered as tissue as in the binary strategy
above. For example, with the multi label example above:

.. code-block:: bash

  segsmooth input.vtk output.vtk -s remap -t 1 2 3 4 5 -r 0.2 0.2 0.2

.. topic:: Acknowledgements

  The segmentation smoothing algorithm was developed by Martin Holler
  (martin.holler@uni-graz.at) with user interface and code structuring
  contributions from Andrew Crozier (andrew.crozier@medunigraz.at).
