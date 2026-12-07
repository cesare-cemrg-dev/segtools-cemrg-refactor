// Disable deprecated API versions
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define PY_SSIZE_T_CLEAN
#include "Python.h"
#include "numpy/arrayobject.h"
#include "dilate.h"

static PyObject *dilate_dilate(PyObject *self, PyObject *args, PyObject *keywds) {
  
    // Generic indices
    unsigned int i;
    unsigned long il;

    static char *kwlist[] = {"seg_arr", "from", "into", "newlabel", "iterations",
                             "kernel_size", "verbose", NULL};

    // Arguments without defaults
    PyArrayObject *pyseg;
    uint8_t        from;
    PyObject      *pyinto;
    uint8_t        newlabel;

    // Arguments with defaults
    int iterations = 0;
    Kernel kernel;
    kernel.size = 1;
    kernel.shape = SPHERE;
    unsigned char verbose = 0;

    // Parse arguments
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "OiOi|iib", kwlist,
                                     &pyseg, &from, &pyinto, &newlabel,
                                     &iterations, &kernel.size, &verbose)) {
        return NULL;
    }


    // ------------------------------------------------------------------------
    // Validate arguments

    // Arrays
    if (pyseg == NULL) {
        PyErr_SetString(PyExc_ValueError, "Invalid segmentation array");
        return NULL;
    }

    // Tag list
    if (!PyList_Check(pyinto) || (PyList_Size(pyinto) == 0)) {
        PyErr_SetString(PyExc_ValueError, "into must be a list of at least one value");
        return NULL;
    }

    // Check array is uint8 type and 3D
    if ((PyArray_TYPE(pyseg) != NPY_UINT8) || (PyArray_NDIM(pyseg) != 3)) {
        PyErr_SetString(PyExc_ValueError, "Segmentation array not 3D and of dtype uint8");
        return NULL;
    }

    // Generate C structs of processing configuration
    Labels into;
    into.n = (size_t) PyList_Size(pyinto);
    uint8_t labels[into.n];
    into.labels = labels;
    for (i=0; i<into.n; i++)
        into.labels[i] = PyLong_AsLong(PyList_GetItem(pyinto, i));

    // Get image dimensions
    npy_intp *dim = PyArray_DIMS(pyseg);

    // Dimension strides - number of bytes to skip to
    // index in each dimension
    npy_intp *stride = PyArray_STRIDES(pyseg);
    
    // Get internal C arrays
    uint8_t *seg = (uint8_t *) PyArray_DATA(pyseg);

    unsigned long segsize;
    segsize = dim[0] * dim[1] * dim[2];
    
    // Initialise mapped array
    uint8_t *mapped;
    mapped = (uint8_t*) malloc(sizeof(uint8_t) * segsize);
    #pragma omp parallel for
    for (il=0; il<segsize; il++)
        mapped[il] = UNMAPPED;

    if (verbose) {
        printf("Image dimension: %d %d %d\n", (int)dim[0], (int)dim[1], (int)dim[2]);
        printf("Dilation settings:\n");
        printf("  Dilating tag:  %d\n", from);
        printf("  Dilating into: [%d", into.labels[0]);
        for (i=1; i<into.n; i++)
            printf(", %d", into.labels[i]);
        printf("]\n");
        printf("  Kernel size:   %d\n", kernel.size);
        printf("  Iterations:    %d\n", iterations);
    }
    
    // For progress tracker
    unsigned long matches = 0;

    // Dilate valve into source regions
    int iter;
    for (iter=0; iter<iterations; iter++) {

        if (verbose)
            printf("Beginning dilation iteration %d\n", iter+1);
        
        // Perform dilation
        matches = dilate(seg, mapped, dim, stride, from, into, newlabel, kernel);

        // After the first iteration need to dilate the new label
        from = newlabel;

        // Assign mapped tags back onto segmentation
        #pragma omp parallel for
        for (il=0; il<segsize; il++)
            if (mapped[il] != UNMAPPED)
                seg[il] = mapped[il];

        if (verbose) {
            printf("Voxels altered: %ld\n", matches);
            printf("Dilation iteration %d done.\n", iter+1);
        }
    }

    // Free memory
    free(mapped);

    Py_RETURN_NONE;
}


static PyMethodDef DilateMethods[] = {
    {"dilate", (PyCFunction)(void(*)(void))dilate_dilate, METH_VARARGS|METH_KEYWORDS,
        "Perform an image dilation."},
    {NULL, NULL, 0, NULL}
};

/*
PyMODINIT_FUNC initdilate(void) {
    (void) Py_InitModule("dilate", DilateMethods);
}
*/

static struct PyModuleDef DilateModule = {
    PyModuleDef_HEAD_INIT,
    "dilate",   /* name of module */
    NULL,       /* module documentation, may be NULL */
    -1,         /* size of per-interpreter state of the module,
                   or -1 if the module keeps state in global variables. */
    DilateMethods
};

PyMODINIT_FUNC
PyInit_dilate(void)
{
    return PyModule_Create(&DilateModule);
}

