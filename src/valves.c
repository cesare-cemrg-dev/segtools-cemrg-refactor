// Disable deprecated API versions
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define PY_SSIZE_T_CLEAN
#include "Python.h"
#include "numpy/arrayobject.h"
#include "typechecks.h"
#include "dilate.h"

typedef struct Valve_ {
    uint8_t src1;
    uint8_t src2;
    uint8_t tag;
} Valve;

typedef struct Valves_ {
    uint8_t n;
    Valve *v;
} Valves;

// Helper functions
uint8_t search_neighbours(uint8_t *img, int i, int j, int k,
                          npy_intp *dim, npy_intp *stride,
                          uint8_t value) {

    int ip, jp, kp;

    // Loop over all neighbours, ignoring any out of bounds
    for (ip=i-1; ip<=i+1; ip++) {
        if ((ip < 0) || (ip >= dim[0])) continue;
        for (jp=j-1; jp<=j+1; jp++) {
            if ((jp < 0) || (jp >= dim[1])) continue;
            for (kp=k-1; kp<=k+1; kp++) {
                if ((kp < 0) || (kp >= dim[2])) continue;

                // Ignore self
                if ((i == ip) && (j == jp) && (k == kp))
                    continue;

                if (img[  ip * stride[0]
                        + jp * stride[1]
                        + kp * stride[2]] == value)
                    return 1;

            }
        }
    }
    
    return 0;
}

static PyObject *valves_valves(PyObject *self, PyObject *args, PyObject *keywds) {
  
    // Generic indices
    unsigned int i,j,k;
    unsigned long il;

    static char *kwlist[] = {"seg_arr", "tag_triples", "dilations",
                             "kernel_size", "verbose", NULL};

    // Arguments without defaults
    PyArrayObject *pyseg;
    PyObject      *pytagtriples; // Should be array of 3-elem tuples containing
                                 // 2 tags to build valve from then valve tag ID

    // Arguments with defaults
    int n_dilations = 0;
    Kernel kernel;
    kernel.size = 1;
    kernel.shape = SPHERE;
    unsigned char verbose = 0;

    // Parse arguments
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "OO|iib", kwlist,
                                     &pyseg, &pytagtriples,
                                     &n_dilations, &kernel.size, &verbose)) {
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
    if (!PyList_Check(pytagtriples)) {
        PyErr_SetString(PyExc_ValueError, "tag_triples must be a list of 3 value tuples");
        return NULL;
    }
    for (i=0; i<PyList_Size(pytagtriples); i++) {
        if (!is_3val_tuple(PyList_GetItem(pytagtriples, i))) {
            PyErr_SetString(PyExc_ValueError, "tag_triples must be a list of 3 value tuples");
            return NULL;
        }
    }

    // Check array is uint8 type and 3D
    if ((PyArray_TYPE(pyseg) != NPY_UINT8) || (PyArray_NDIM(pyseg) != 3)) {
        PyErr_SetString(PyExc_ValueError, "Segmentation array not 3D and of dtype uint8");
        return NULL;
    }

    // Generate C structs of processing configuration
    Valves valves;
    valves.n = (int) PyList_Size(pytagtriples);
    valves.v = (Valve *) malloc(valves.n * sizeof(Valve));
    
    PyObject *triple;

    for (i=0; i<valves.n; i++) {
        triple = PyList_GetItem(pytagtriples, i);
        Valve v;
        v.src1 = PyLong_AsLong(PyTuple_GetItem(triple, 0));
        v.src2 = PyLong_AsLong(PyTuple_GetItem(triple, 1));
        v.tag  = PyLong_AsLong(PyTuple_GetItem(triple, 2));
        valves.v[i] = v;
    }

    // Get image dimensions
    npy_intp *dim  = PyArray_DIMS(pyseg);

    // Dimension strides - number of bytes to skip to
    // index in each dimension
    npy_intp *stride  = PyArray_STRIDES(pyseg);

    // Get internal C arrays
    uint8_t *seg;
    seg = (uint8_t *) PyArray_DATA(pyseg);

    unsigned long segsize;
    segsize = dim[0] * dim[1] * dim[2];
    
    uint8_t *mapped;
    mapped = (uint8_t*) malloc(sizeof(uint8_t) * segsize);
    #pragma omp parallel for
    for (il=0; il<segsize; il++)
        mapped[il] = UNMAPPED;

    if (verbose) {
        printf("Image dimension: %d %d %d\n", (int)dim[0], (int)dim[1], (int)dim[2]);
        printf("%d valves to process:\n", valves.n);
        Valve *v = valves.v;
        for (i=0; i<valves.n; i++, v++) {
            printf("  Valve %d:\n", i+1);
            printf("    Src tag 1: %d\n", v->src1);
            printf("    Src tag 2: %d\n", v->src2);
            printf("    New tag:   %d\n", v->tag);
        }
        printf("Beginning initial valve extraction...\n");
    }
    
    // For progress tracker
    //unsigned int percent = (int) segsize/100.;
    //unsigned long lookups = 0;
    unsigned long matches = 0;

    // Initial Valve Extraction
    #pragma omp parallel for private(i,j,k) reduction(+:matches) schedule(dynamic)
    for (i=0; i<dim[0]; i++) {
        for (j=0; j<dim[1]; j++) {
            for (k=0; k<dim[2]; k++) {
                
                // Index
                unsigned long i_seg;
                i_seg = stride[0] * i
                      + stride[1] * j
                      + stride[2] * k;

                uint8_t tag;
                tag = seg[i_seg];

                uint8_t i_v;
                Valve *valve = valves.v;
                for (i_v=0; i_v<valves.n; i_v++, valve++) {
                    if (((tag == valve->src1) &&
                         search_neighbours(seg, i,j,k, dim, stride, valve->src2))
                        ||
                        ((tag == valve->src2) &&
                         search_neighbours(seg, i,j,k, dim, stride, valve->src1))) {
                        mapped[i_seg] = valve->tag;
                        matches++;
                    }
                }

            }
        }
    }
    
    // Assign mapped tags back onto segmentation
    #pragma omp parallel for
    for (il=0; il<segsize; il++)
        if (mapped[il] != UNMAPPED)
            seg[il] = mapped[il];

    if (verbose) {
        printf("\nInitial valve extraction all done.\n");
        printf("Summary:\n");
        printf("    All lookups: %d\n",   (int) segsize);
        printf("    Matches:     %d\n",   (int) matches);
    }

    
    // Dilate valve into source regions
    int iter;
    for (iter=0; iter<n_dilations; iter++) {

        if (verbose)
            printf("Beginning dilation iteration %d\n", iter+1);
        
        matches = 0;

        // Loop over defined valves
        uint8_t i_v;
        Valve *valve = valves.v;
        for (i_v=0; i_v<valves.n; i_v++, valve++) {
            if (verbose)
                printf("  Processing valve %d...\n", i_v+1);
            
            // Set up inputs
            Labels dilate_into;
            dilate_into.n = 2;
            uint8_t labels[2];
            labels[0] = valve->src1;
            labels[1] = valve->src2;
            dilate_into.labels = labels;

            matches += dilate(seg, mapped, dim, stride,
                              valve->tag, dilate_into, valve->tag,
                              kernel);
        }

        // Assign mapped tags back onto segmentation
        #pragma omp parallel for
        for (il=0; il<segsize; il++)
            if (mapped[il] != UNMAPPED)
                seg[il] = mapped[il];

        if (verbose) {
            printf("\nDilation iteration %d done.\n", iter+1);
            printf("Summary:\n");
            printf("    All lookups: %d\n",   (int) segsize);
            printf("    Matches:     %d\n",   (int) matches);
        }
    }

    // Free memory
    free(mapped);
    free(valves.v);

    Py_RETURN_NONE;
}


static PyMethodDef ValvesMethods[] = {
    {"valves", (PyCFunction)(void(*)(void))valves_valves, METH_VARARGS|METH_KEYWORDS,
        "Add valves to image segmentation at tag region interfaces."},
    {NULL, NULL, 0, NULL}
};

/*
PyMODINIT_FUNC initvalves(void) {
    (void) PyModule_Create("valves", ValvesMethods);
}
*/

static struct PyModuleDef ValvesModule = {
    PyModuleDef_HEAD_INIT,
    "valves",   /* name of module */
    NULL,       /* module documentation, may be NULL */
    -1,         /* size of per-interpreter state of the module,
                   or -1 if the module keeps state in global variables. */
    ValvesMethods
};

PyMODINIT_FUNC
PyInit_valves(void)
{
    return PyModule_Create(&ValvesModule);
}
