
import sys
import numpy as np

def surface_elements(elements, faces):
    """
    Determine which elements are on the surface (have at least one node on the
    surface).
    """

    # Make sure both are numpy arrays
    elements = np.array(elements)
    faces    = np.array(faces)
    
    # Get lower bound on number of points
    npts = max([elements.max(), faces.max()]) + 1

    # Build a map of points on the surface
    surf_points = np.zeros(npts, dtype=bool)
    surf_points[faces] = True

    # Apply map to elements
    elem_nodes_on_surf = surf_points[elements]

    # Count number of nodes on surface
    nnode_on_surf = elem_nodes_on_surf.sum(axis=1)
    
    # Return elements with >= 3 nodes on the surface
    return nnode_on_surf >= 1

def tetrahedron_smallest_heights(coo, elements):
    """
    calculates for each point the minimal height of all elements adjecent to the
    point and returns them in a np.array
    """

    npts  = coo.shape[0]
    
    # Get coordinates for each point in tet
    coo0 = coo[elements[:,0]]
    coo1 = coo[elements[:,1]]
    coo2 = coo[elements[:,2]]
    coo3 = coo[elements[:,3]]

    # Compute edges
    a = coo1 - coo0
    b = coo2 - coo0
    c = coo3 - coo0
    d = coo3 - coo1
    e = coo2 - coo1
    f = coo3 - coo2

    # Calculate element volumes via determinants
    d1 = a[:,0]*b[:,1]*c[:,2] + a[:,1]*b[:,2]*c[:,0] + a[:,2]*b[:,0]*c[:,1]
    d2 = c[:,0]*b[:,1]*a[:,2] + c[:,1]*b[:,2]*a[:,0] + c[:,2]*b[:,0]*a[:,1]
    vol = (d1 - d2)/2
    
    # Calculate area of the triangles
    a1 = np.linalg.norm(np.cross(a, b), axis=1)
    a2 = np.linalg.norm(np.cross(a, c), axis=1)
    a3 = np.linalg.norm(np.cross(d, e), axis=1)
    a4 = np.linalg.norm(np.cross(f, e), axis=1)
    
    # Get maximum area
    amax = np.vstack([a1, a2, a3, a4]).max(axis=0)
    
    # Smallest height corresponds to largest area
    h = 3 * vol / amax

    # Determine minimum height 
    minheight = np.ones(npts) * np.inf
    nelem = elements.shape[0]
    step = int(float(nelem) / 1000)
    for i, (enodes, height) in enumerate(zip(elements, h)):
        if i % step == 0:
            sys.stdout.write('\rMinimum height calc at {:3.0%}'.format(float(i)/nelem))
            sys.stdout.flush()
        minheight[enodes[height < minheight[enodes]]] = height

    sys.stdout.write('\n')

    return minheight

def properties(coo, cooold, elements):
    """
    is used to calculate the properties of the new elements compared to the
    original one
    """

    Tetra_list0 = elements[:,0]
    Tetra_list1 = elements[:,1]
    Tetra_list2 = elements[:,2]
    Tetra_list3 = elements[:,3]

    cooold0=cooold[Tetra_list0].T; cooold1=cooold[Tetra_list1].T
    cooold2=cooold[Tetra_list2].T; cooold3=cooold[Tetra_list3].T
    
    a1=cooold1-cooold0;    b1=cooold2-cooold0;    c1=cooold3-cooold0
    #calculate Vol of old elements
    d1=a1[0,:]*b1[1,:]*c1[2,:]+a1[1,:]*b1[2,:]*c1[0,:]+a1[2,:]*b1[0,:]*c1[1,:]
    d2=c1[0,:]*b1[1,:]*a1[2,:]+c1[1,:]*b1[2,:]*a1[0,:]+c1[2,:]*b1[0,:]*a1[1,:]
    volold=(d1-d2)/2
    del a1;del b1;del c1;del d1; del d2
    del cooold0;del cooold1; del cooold2; del cooold3; del cooold


    coonew1=coo[Tetra_list1].T
    coonew0=coo[Tetra_list0].T
    coonew2=coo[Tetra_list2].T
    coonew3=coo[Tetra_list3].T

    #calculate vol of new elements
    a2=coonew1-coonew0;    b2=coonew2-coonew0;    c2=coonew3-coonew0
    d1=a2[0,:]*b2[1,:]*c2[2,:]+a2[1,:]*b2[2,:]*c2[0,:]+a2[2,:]*b2[0,:]*c2[1,:]
    d2=c2[0,:]*b2[1,:]*a2[2,:]+c2[1,:]*b2[2,:]*a2[0,:]+c2[2,:]*b2[0,:]*a2[1,:]
    volnew=(d1-d2)/2
    
    detrel=volnew/volold

    print('Determinants:')
    perc = [np.percentile(detrel, t) for t in [1, 5, 10]]
    print('    percentile 1%: {} and 5%: {} and: 10% {}'.format(*perc))
    print('    min detrelation is {}'.format(min(detrel)))

    VT=abs(volnew)    
    volnew=volnew*2

    x12=0.5*(coonew0+coonew1);x13=0.5*(coonew0+coonew2);x14=0.5*(coonew0+coonew3)
    x=np.zeros((3,volnew.shape[0]),float)
    #cramers rule (for x middlepoint)
    B=np.zeros((3,volnew.shape[0]),float)
    B[0,:]=x12[0,:]*a2[0,:]+x12[1,:]*a2[1,:]+x12[2,:]*a2[2,:];B[1,:]=x13[0,:]*b2[0,:]+x13[1,:]*b2[1,:]+x13[2,:]*b2[2,:]
    B[2,:]=x14[0,:]*c2[0,:]+x14[1,:]*c2[1,:]+x14[2,:]*c2[2,:]
    

    d1=B[0,:]*b2[2,:]*c2[0,:]+B[1,:]*c2[2,:]*a2[0,:]+B[2,:]*a2[2,:]*b2[0,:]
    d2=B[0,:]*b2[0,:]*c2[2,:]+B[1,:]*c2[0,:]*a2[2,:]+B[2,:]*a2[0,:]*b2[2,:]
    x[1,:]=(d1-d2)/volnew

    d1=B[0,:]*b2[0,:]*c2[1,:]+B[1,:]*c2[0,:]*a2[1,:]+B[2,:]*b2[1,:]*a2[0,:]    
    d2=B[0,:]*b2[1,:]*c2[0,:]+B[1,:]*c2[1,:]*a2[0,:]+B[2,:]*b2[0,:]*a2[1,:]
    x[2,:]=(d1-d2)/volnew
    
    d1=B[0,:]*b2[1,:]*c2[2,:]+B[1,:]*c2[1,:]*a2[2,:]+B[2,:]*a2[1,:]*b2[2,:]
    d2=B[0,:]*c2[1,:]*b2[2,:]+B[1,:]*a2[1,:]*c2[2,:]+B[2,:]*b2[1,:]*a2[2,:]
    x[0,:]=(d1-d2)/volnew

    #calculate skewness
    r=coonew0-x
    r=(r[0,:]**2+r[1,:]**2+r[2,:]**2)**0.5
    VK=4.*np.pi*r**(3.)/3
    VRT=VK*2*3.**(0.5)/(3*np.pi)
    skewness=VT/VRT

    # output information:
    print('Skewness:')
    perc = [np.percentile(skewness, t) for t in [1, 5, 10]]
    print('    percentile 1%: {} and 5%: {} and: 10% {}'.format(*perc))
