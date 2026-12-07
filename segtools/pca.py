
"""
segtools.pca

Get centroid and principal axes of some image volume
"""
import numpy as np
from segtools.vtkcompat import vtk

def apical_basal_direction(vtkimg, lv_cavity, base):
    """
    Determine the apical-basal direction by prinicpal component analysis of
    the coordinates of voxels in the LV cavity. A tag region in a more basal
    position than the LV cavity is required to get the correct up/down
    orientation.
    """

    centroid, evecs = image_pca(vtkimg, lv_cavity)
    base_centroid = image_centroid(vtkimg, base)

    # Get apical-basal direction
    cav2base = base_centroid - centroid
    if np.dot(evecs[0], cav2base) > 0:
        apical_basal = evecs[0]
    else:
        apical_basal = -evecs[0]

    return apical_basal

def image_centroid(vtkimg, label):
    polydata = threshold(vtkimg, label)
    return points_centroid(polydata)

def image_pca(vtkimg, label):
    polydata = threshold(vtkimg, label)
    return points_pca(polydata)

def threshold(vtkimg, label):
    thres = vtk.vtkThreshold()
    thres.SetInputData(vtkimg)
    thres.ThresholdBetween(label-0.5, label+0.5)
    thres.Update()
    return thres.GetOutput()

def points_centroid(polydata):
    if polydata.GetNumberOfPoints() == 0:
        raise Exception('No points in polydata - label missing from image')
    centroid = [0.0 for i in range(3)]
    for i in range(polydata.GetNumberOfPoints()):
        for j, v in enumerate(polydata.GetPoint(i)):
            centroid[j] += v
    return np.array([v/polydata.GetNumberOfPoints() for v in centroid])

def points_pca(polydata):

    centroid = points_centroid(polydata)

    # Prepare empty vtkDoubleArrays
    def coord_arr(name):
        arr = vtk.vtkDoubleArray()
        arr.SetNumberOfComponents(1)
        arr.SetName(name)
        return arr
    coords = [coord_arr(c) for c in ['x', 'y', 'z']]
    
    # Fill arrays with coord - centroid
    for i in range(polydata.GetNumberOfPoints()):
        for j, v in enumerate(polydata.GetPoint(i)):
            coords[j].InsertNextValue(v - centroid[j])
    
    # Assemble data table
    data_table = vtk.vtkTable()
    for col in coords:
        data_table.AddColumn(col)
    
    # Perform PCA on data table
    pca = vtk.vtkPCAStatistics()
    pca.SetInputData(vtk.vtkStatisticsAlgorithm.INPUT_DATA, data_table)
    for c in ['x', 'y', 'z']:
        pca.SetColumnStatus(c, 1)
    pca.RequestSelectedColumns()
    pca.SetDeriveOption(True)
    pca.Update()
    
    # Get Eigenvectors
    eigenvecs = []
    for i in range(3):
        vec = vtk.vtkDoubleArray()
        pca.GetEigenvector(i, vec)
        npvec = np.array([vec.GetValue(i) for i in range(3)])
        eigenvecs.append(npvec)

    return centroid, eigenvecs


if __name__ == '__main__':

    import argparse
    from segtools.image import read
    from segtools import viz

    parser = argparse.ArgumentParser()
    parser.add_argument('image',
                        help='Image file name')
    parser.add_argument('cavity',
                        type=int,
                        help='Label for ventricle cavity')
    parser.add_argument('base',
                        type=int,
                        help='Label for a basal region')
    args = parser.parse_args()

    img = read(args.image)

    cav  = threshold(img, args.cavity)
    base = threshold(img, args.base)

    centroid, evecs = points_pca(cav)
    base_centroid = points_centroid(base)

    # Get apical-basal direction
    cav2base = base_centroid - centroid
    if np.dot(evecs[0], cav2base) > 0:
        apical_basal = evecs[0]
    else:
        apical_basal = -evecs[0]

    # Visualise
    win = viz.VTKWindow()

    # Visualise point clouds
    win.add_actor(viz.points_actor(cav))
    win.add_actor(viz.points_actor(base, colour=(0,0.7,0)))

    # Visualise principal directions
    colours = [(1,0,0), (0,1,0), (0,0,1)]
    for vec, col in zip(evecs, colours):
        win.add_actor(viz.line_actor(centroid, centroid+vec*10, 5, col))

    # Visualise apical-basal direction
    win.add_actor(viz.arrow_actor(centroid - apical_basal*40,
                                  centroid + apical_basal*40))

    win.run()
