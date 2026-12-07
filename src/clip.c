// Disable deprecated API versions
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define PY_SSIZE_T_CLEAN
#include "Python.h"
#include "numpy/arrayobject.h"
#include "typechecks.h"
#include <math.h>

double dot3(double *vec1, double *vec2) {
    return vec1[0]*vec2[0] + vec1[1]*vec2[1] + vec1[2]*vec2[2];
}
double magnitude3(double *vec) {
    return sqrt(dot3(vec, vec));
}

static PyObject *clip_clip(PyObject *self, PyObject *args, PyObject *keywds) {
  
    // Generic indices
    //unsigned int i,j,k;

    static char *kwlist[] = {"segmentation", "cliptag", "origin", "normal",
                             "resolution", "imorigin", "modtag",
                             NULL};

    // Arguments without defaults
    PyArrayObject *pyseg;// = NULL;
    uint8_t       cliptag;
    PyObject      *pyorigin, *pynormal;
    
    // Arguments with defaults
    PyObject *pyimres    = Py_BuildValue("ddd", 1.0, 1.0, 1.0);
    PyObject *pyimorigin = Py_BuildValue("ddd", 0.0, 0.0, 0.0);
    uint8_t  modtag  = 0;

    // Parse arguments
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "ObOO|OOb", kwlist,
                                     &pyseg, &cliptag, &pyorigin, &pynormal,
                                     &pyimres, &pyimorigin, &modtag))
        return NULL;

    // Arrays
    if (pyseg == NULL) {
        PyErr_SetString(PyExc_ValueError, "Invalid segmentation array");
        return NULL;
    }

    // Check array is uint8 type and 3D
    if ((PyArray_TYPE(pyseg) != NPY_UINT8) || (PyArray_NDIM(pyseg) != 3)) {
        PyErr_SetString(PyExc_ValueError, "Segmentation array not 3D and of dtype uint8");
        return NULL;
    }
    
    // 3 Value tuples
    if (!is_3val_tuple(pyorigin)) {
        PyErr_SetString(PyExc_ValueError, "origin must be a three length tuple");
        return NULL;
    }
    if (!is_3val_tuple(pynormal)) {
        PyErr_SetString(PyExc_ValueError, "normal must be a three length tuple");
        return NULL;
    }
    if (!is_3val_tuple(pyimres)) {
        PyErr_SetString(PyExc_ValueError, "imres must be a three length tuple");
        return NULL;
    }
    if (!is_3val_tuple(pyimorigin)) {
        PyErr_SetString(PyExc_ValueError, "imorigin must be a three length tuple");
        return NULL;
    }

    // Get values as C arrays
    double origin[3];
    for (int i=0; i<3; i++) origin[i] = PyFloat_AsDouble(PyTuple_GetItem(pyorigin, i));
    double normal[3];
    for (int i=0; i<3; i++) normal[i] = PyFloat_AsDouble(PyTuple_GetItem(pynormal, i));
    double imres[3];
    for (int i=0; i<3; i++) imres[i] = PyFloat_AsDouble(PyTuple_GetItem(pyimres, i));
    double imorigin[3];
    for (int i=0; i<3; i++) imorigin[i] = PyFloat_AsDouble(PyTuple_GetItem(pyimorigin, i));

    // Checks
    if (magnitude3(normal) < 1e-4) {
        PyErr_SetString(PyExc_ValueError, "must provide a nonzero normal vector");
        return NULL;
    }

    // Get image dimensions
    npy_intp *dim = PyArray_DIMS(pyseg);
    // Dimension strides - number of bytes to skip to
    // index in each dimension
    npy_intp *stride = PyArray_STRIDES(pyseg);
    // Get internal C array
    uint8_t *seg = (uint8_t *) PyArray_DATA(pyseg);

    // How to determine if a voxel is on the "positive" side of the plane?
    //   
    //   When position of a point is r, the origin of the plane is o, and
    //   the normal of the plane is n, then r is on the positive side if:
    //
    //   (r - o) . n > 0
    //
    //   or, writing out components:
    //
    //   (rx - ox) nx + (ry - oy) ny + (rz - oz) nz > 0
    //   (rx - ox) nx + (ry - oy) ny > -(rz - oz) nz
    //   oz - [(rx - ox) nx + (ry - oy) ny] / nz > rz
    
    #pragma omp parallel for schedule(dynamic)
    for (int i=0; i<dim[0]; i++) {

        double x = imorigin[0] + imres[0] * i;

        for (int j=0; j<dim[1]; j++) {

            double y = imorigin[1] + imres[1] * j;

            int k_threshold;
            unsigned char right; 

            // Take care of special cases
            if (normal[2] == 0) {
                if (normal[1] == 0) {
                    // Consider as threshold on x axis
                    //   As above, in 1D, on positive side of plane if:
                    //   (rx - ox) nx > 0
                    k_threshold = -1;
                    right = ((x - origin[0]) * normal[0]) >= 0;
                } else {
                    // Consider as line on x-y plane
                    //   As above, in 2D, on positive side of plane if:
                    //   (rx - ox) nx + (ry - oy) ny > 0
                    k_threshold = -1;
                    right = ((x - origin[0]) * normal[0] +
                             (y - origin[1]) * normal[1]  ) >= 0;
                }
            } else {
                // Calculate intersection of plane with z axis going through this
                // (x,y)
                double z_threshold = origin[2] - ((x - origin[0]) * normal[0] +
                                                  (y - origin[1]) * normal[1]) / normal[2];
                k_threshold = (z_threshold - imorigin[2]) / imres[2];
                right = normal[2] >= 0;
            }
            
            // Determine the extent of indices to check
            int kfirst, kend;
            if (right) {
                // Points to right of threshold are to be clipped
                if (k_threshold < -1)
                    kfirst = 0;
                else
                    kfirst = k_threshold + 1;
                kend = dim[2];
            } else {
                // Points to left of threshold are to be clipped
                kfirst = 0;
                if (k_threshold >= dim[2])
                    kend = dim[2];
                else
                    kend = k_threshold + 1;
            }

            // Get the start of the slice
            unsigned long istart = stride[0] * i + stride[1] * j;
            unsigned long iseg;
            for (int k=kfirst; k<kend; k++) {
                iseg = istart + stride[2] * k;
                if (seg[iseg] == cliptag)
                    seg[iseg] = modtag;
            }
        }
    }

    Py_RETURN_NONE;
}

static PyMethodDef ClipMethods[] = {
    {"clip", (PyCFunction)(void(*)(void))clip_clip, METH_VARARGS|METH_KEYWORDS,
        "Clip a tag in an image volume with a plane."},
    {NULL, NULL, 0, NULL}
};

/*
PyMODINIT_FUNC initclip(void) {
    (void) Py_InitModule("clip", ClipMethods);
    import_array();
}
*/

static struct PyModuleDef ClipModule = {
    PyModuleDef_HEAD_INIT,
    "clip",    /* name of module */
    NULL,       /* module documentation, may be NULL */
    -1,         /* size of per-interpreter state of the module,
                   or -1 if the module keeps state in global variables. */
    ClipMethods
};

PyMODINIT_FUNC
PyInit_clip(void)
{
    return PyModule_Create(&ClipModule);
}
