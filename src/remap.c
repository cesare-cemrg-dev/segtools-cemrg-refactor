// Disable deprecated API versions
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define PY_SSIZE_T_CLEAN
#include "Python.h"
#include "numpy/arrayobject.h"
#include "typechecks.h"

// Helper functions
uint8_t tag_in_tissue(uint8_t tag, uint8_t *tissuetags, uint8_t ntags);

uint8_t SearchNeighbors(int       N,       // 3 
                        int       i,
                        int       j,
                        int       k,
                        npy_intp *dest_dim,
                        npy_intp *dest_stride,
                        uint8_t  *tagsource,
                        uint8_t  *tagmapped,
                        int       ntags,
                        uint8_t  *tissuetags,
                        uint8_t   tissue,
                        uint8_t  *tag);

uint8_t tag_in_tissue(uint8_t tag, uint8_t *tissuetags, uint8_t ntags) {

    int i;

    for (i=0; i<ntags; i++) {
        if (tissuetags[i] == tag)
            return 1;
    }
    return 0;
}

uint8_t SearchNeighbors(int       N, // Size of kernel
                        int       i,
                        int       j,
                        int       k,
                        npy_intp *dest_dim,
                        npy_intp *dest_stride,
                        uint8_t  *tagdest,
                        uint8_t  *tagmapped,
                        int       ntags,
                        uint8_t  *tissuetags,
                        uint8_t  tissue,
                        uint8_t  *tag) {

    // Some temporary variables
    uint8_t       tag_;
    unsigned long i_dest;
    int           i_, j_, k_;

    // Tag counter
    unsigned int tagcount[256];
    memset(&tagcount, 0, sizeof(tagcount));

    for (i_=i-N; i_<=i+N; i_++) {
        if ((i_<0) || (i_>=dest_dim[0])) continue;     // check bbox
            
        for (j_=j-N; j_<=j+N; j_++) {
            if ((j_<0) || (j_>=dest_dim[1])) continue;   // check bbox
    
            for (k_=k-N; k_<=k+N; k_++) {
                if ((k_<0) || (k_>=dest_dim[2])) continue; // check bbox

                // source image array index
                i_dest = dest_stride[0] * i_
                       + dest_stride[1] * j_
                       + dest_stride[2] * k_;
                
                // Only include tags for voxels which have been mapped
                // before this iteration
                if (tagmapped[i_dest] != 0)
                    continue;

                // lookup corresponding tag
                tag_ = tagdest[i_dest];

                tagcount[tag_]++;
            }
        }
    }

    // take tissuetag with most hits in neighborhood
    unsigned int counts  = 0;
    uint8_t      success = 0;
    int          idx;
    for (idx=0; idx<255; idx++) { // with the knowledge that 255 is reserved

      // Ignore tags which do not match the intended tissue/non tissue state
      if (tag_in_tissue(idx, tissuetags, ntags) != tissue)
        continue;

      // Find most popular suitable tag
      if (tagcount[idx] > counts) {
        tag[0]  = idx;
        counts  = tagcount[idx];
        success = 1;
        if (tag[0] == 255)
          continue;
      }
    }
    return success;
}



static PyObject *remap_remap(PyObject *self, PyObject *args, PyObject *keywds) {
  
    // Generic indices
    unsigned int i,j,k;

    static char *kwlist[] = {"src_arr",    "dest_arr",
                             "tissuetags",
                             "src_res",    "dest_res",
                             "src_origin", "dest_origin",
                             "oob_extend", "verbose",
                             NULL};

    // Arguments without defaults
    PyArrayObject *pytagsource, *pytagdest;
    PyObject      *pytissuetags;

    // Arguments with defaults
    PyObject *src_res      = Py_BuildValue("fff", 1.0, 1.0, 1.0);
    PyObject *dest_res     = Py_BuildValue("fff", 1.0, 1.0, 1.0);
    PyObject *src_origin   = Py_BuildValue("fff", 0.0, 0.0, 0.0);
    PyObject *dest_origin  = Py_BuildValue("fff", 0.0, 0.0, 0.0);
    unsigned char oob_extend = 0;
    unsigned char verbose    = 0;


    // Parse arguments
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "OOO|OOOObb",
                                     kwlist,
                                     &pytagsource, &pytagdest,
                                     &pytissuetags,
                                     &src_res,     &dest_res,
                                     &src_origin,  &dest_origin,
                                     &oob_extend,  &verbose)) {
        return NULL;
    }


    // ------------------------------------------------------------------------
    // Validate arguments

    // Arrays
    if (pytagsource == NULL) {
        PyErr_SetString(PyExc_ValueError, "Invalid source array");
        return NULL;
    }
    if (pytagdest == NULL) {
        PyErr_SetString(PyExc_ValueError, "Invalid dest array");
        return NULL;
    }

    // Tag list
    if (!PyList_Check(pytissuetags)) {
        PyErr_SetString(PyExc_ValueError, "tissuetags must be a list of ints");
        return NULL;
    }
    for (i=0; i<PyList_Size(pytissuetags); i++) {
        if (!PyLong_Check(PyList_GetItem(pytissuetags, i))) {
            PyErr_SetString(PyExc_ValueError, "tissuetags must be a list of ints");
            return NULL;
        }
    }

    // Resolution and origin tuples
    if (!is_3val_tuple(src_res)) {
        PyErr_SetString(PyExc_ValueError, "src_res must be a three length tuple");
        return NULL;
    }
    if (!is_3val_tuple(dest_res)) {
        PyErr_SetString(PyExc_ValueError, "dest_res must be a three length tuple");
        return NULL;
    }
    if (!is_3val_tuple(src_origin)) {
        PyErr_SetString(PyExc_ValueError, "src_origin must be a three length tuple");
        return NULL;
    }
    if (!is_3val_tuple(dest_origin)) {
        PyErr_SetString(PyExc_ValueError, "dest_origin must be a three length tuple");
        return NULL;
    }


    // Check arrays are uint8 type and 3D
    if ((PyArray_TYPE(pytagsource) != NPY_UINT8) || (PyArray_NDIM(pytagsource) != 3)) {
        PyErr_SetString(PyExc_ValueError, "Source array not 3D and of dtype uint8");
        return NULL;
    }
    if ((PyArray_TYPE(pytagdest) != NPY_UINT8) || (PyArray_NDIM(pytagdest) != 3)) {
        PyErr_SetString(PyExc_ValueError, "Destination array not 3D and of dtype uint8");
        return NULL;
    }

    // Precompute values for simple lookup-mapping
    double offset[3];
    double scale[3];

    for (i=0; i<3; i++) {

        double srcr  = PyFloat_AsDouble(PyTuple_GetItem(src_res, i));
        double destr = PyFloat_AsDouble(PyTuple_GetItem(dest_res, i));

        scale[i]     = destr/srcr;

        double srco  = PyFloat_AsDouble(PyTuple_GetItem(src_origin, i));
        double desto = PyFloat_AsDouble(PyTuple_GetItem(dest_origin, i));

        offset[i]    = (desto - srco)/srcr;
    }

    // get image dimensions
    npy_intp *src_dim  = PyArray_DIMS(pytagsource);
    npy_intp *dest_dim = PyArray_DIMS(pytagdest);

    // Dimension strides - number of bytes to skip to
    // index in each dimension
    npy_intp *src_stride  = PyArray_STRIDES(pytagsource);
    npy_intp *dest_stride = PyArray_STRIDES(pytagdest);

    // Get internal C arrays
    uint8_t *tagsource, *tagdest;
    tagsource = (uint8_t *) PyArray_DATA(pytagsource);
    tagdest   = (uint8_t *) PyArray_DATA(pytagdest);

    // Get tissue tags as C array
    unsigned int ntags = PyList_Size(pytissuetags);
    uint8_t     tissuetags[ntags];
    for (i=0; i<ntags; i++)
        tissuetags[i] = PyLong_AsLong(PyList_GetItem(pytissuetags, i));

    // Loop data structures
    unsigned long i_dest, i_src;
    uint8_t       tissue, tag;
    unsigned int  i0, j0, k0;

    // For progress tracker
    unsigned int percent = (unsigned int) dest_dim[0]*dest_dim[1]*dest_dim[2]/100.;

    if (verbose) {
        printf("Source image dimension: %d %d %d\n", (int)src_dim[0], (int)src_dim[1], (int)src_dim[2]);
        printf("Dest image dimension:   %d %d %d\n", (int)dest_dim[0], (int)dest_dim[1], (int)dest_dim[2]);
        printf("%d tissue tags:\n", ntags);
        for (i=0; i<ntags; i++)
            printf("    %d\n", tissuetags[i]);
    }

    
    // track matching stats
    unsigned long matches    = 0;
    unsigned long nonmatches = 0;
    unsigned long lookups    = 0;
    uint8_t success    = 0;
    uint8_t UNKNOWNTAG = 255;

    // Mask for later use in dilation corrections
    unsigned long destsize;
    destsize = dest_dim[0] * dest_dim[1] * dest_dim[2];
    uint8_t *mapped;
    mapped = (uint8_t*) malloc(sizeof(uint8_t) * destsize);
        
    // First, ensure binary
    for (i=0; i<destsize; i++)
        if (tagdest[i] > 0)
            tagdest[i] = 1;

    // Main loop
    for (i=0; i<dest_dim[0]; i++) {
        for (j=0; j<dest_dim[1]; j++) {
            for (k=0; k<dest_dim[2]; k++) {
           
                //if ((i==236 && j==129 && k==246)==0)
                  //continue;

                // destination index
                i_dest = dest_stride[0] * i
                       + dest_stride[1] * j
                       + dest_stride[2] * k;

                
                // get current tissue type
                tissue = tagdest[i_dest] != 0;
                
                // get remapped indices
                i0 = (int) offset[0] + scale[0]*i;
                j0 = (int) offset[1] + scale[1]*j;
                k0 = (int) offset[2] + scale[2]*k;

                // checks
                if ((i0 > src_dim[0])||
                    (j0 > src_dim[1])||
                    (k0 > src_dim[2])) {
                        char err[100];
                        sprintf(err, "Index %d %d %d out of bounds.",
                                i0, j0, k0);
                        PyErr_SetString(PyExc_IndexError, err);
                        return NULL;
                }


                // source image array index
                i_src = src_stride[0] * i0
                      + src_stride[1] * j0
                      + src_stride[2] * k0;

                // lookup corresponding tag
                tag = tagsource[i_src];

                if (tissue == tag_in_tissue(tag, tissuetags, ntags)) {
                    // perfect match of tissue/bath in src and dest
                    mapped[i_dest] = 0;
                    matches++;
                } else {
                    mapped[i_dest] = tissue + 1; // 3 for tissue, 2 for nontissue
                    // assign temporary tag
                    nonmatches++;
                    tag = UNKNOWNTAG;
                }

                // simply assign for now, no fancy logic
                tagdest[i_dest] = tag;
                
                // progress counter
                lookups++;

                if (verbose && ((lookups % 100000) == 0))
                    printf("\rInitial lookups %ld%% complete.", lookups/(destsize/100));

            }
        }
    }
    

    if (verbose) {
        printf("\nInitial lookups all done.\n");
        printf("Summary (no searches):\n");
        printf("    All lookups: %d\n",   (int) lookups);
        printf("    Successful:  %d\n",   (int) matches);
        printf("    Failed:      %d\n\n", (int) nonmatches);
    }

    // Dilate mapped tags into voxels which did not match the tissue/nontissue
    // status
    int n_loops = 0;
    unsigned long prev_nonmatches;

    // Keep going as long as there are non-matches, and the algorithm is
    // still matching some voxels
    while ((matches != 0) && (nonmatches != 0)) {
       
        n_loops++;
        printf("Beginning dilation iteration %d.\n", n_loops);

        prev_nonmatches = nonmatches;
        lookups    = 0;
        nonmatches = 0;
        matches    = 0;

        for (i=0; i<dest_dim[0]; i++) {
            for (j=0; j<dest_dim[1]; j++) {
                for (k=0; k<dest_dim[2]; k++) {
               
                    // Destination index
                    i_dest = dest_stride[0] * i
                           + dest_stride[1] * j
                           + dest_stride[2] * k;
                    
                    // Skip if already assigned
                    if (tagdest[i_dest] != UNKNOWNTAG)
                        continue;
                    
                    // Determine intended tissue/nontissue status from mask array
                    tissue = mapped[i_dest] == 2;
                    
                    // Search surrounding voxels for suitable tags
                    success = SearchNeighbors(1, i,j,k, dest_dim, dest_stride, 
                                              tagdest, mapped, ntags, tissuetags,
                                              tissue, &tag);

                    if (success) {
                        // Assign tag
                        tagdest[i_dest] = tag;
                        matches++;
                    } else
                        nonmatches++;

                    // For progress counter
                    lookups++;

                    if (verbose && ((lookups % 1000) == 0))
                       printf("\rDilation loop %ld%% complete.", lookups/(prev_nonmatches/100));
                }
            }
        }

        if (verbose) {
            printf("\n");
            printf("Summary:\n");
            printf("    Searches attempted: %d\n",   (int) lookups);
            printf("    Successful:         %d\n",   (int) matches);
            printf("    Failed:             %d\n\n", (int) nonmatches);
        }

        // Update mask array
        // This is deliberately done separately to avoid a cascade effect causing
        // sequential dilations in a preferred direction inside a single iteration
        for (i=0; i<destsize; i++)
            if (tagdest[i] != UNKNOWNTAG)
                mapped[i] = 0;

    }

    // Free memory
    free(mapped);

    Py_RETURN_NONE;
}


static PyMethodDef RemapMethods[] = {
    {"remap", (PyCFunction)(void(*)(void))remap_remap, METH_VARARGS|METH_KEYWORDS, "Remap destination image using source image's values."},
    {NULL, NULL, 0, NULL}
};

/*
PyMODINIT_FUNC initremap(void) {
    (void) Py_InitModule("remap", RemapMethods);
}
*/

static struct PyModuleDef RemapModule = {
    PyModuleDef_HEAD_INIT,
    "remap",   /* name of module */
    NULL, /* module documentation, may be NULL */
    -1,       /* size of per-interpreter state of the module,
              or -1 if the module keeps state in global variables. */
    RemapMethods
};

PyMODINIT_FUNC
PyInit_remap(void)
{
    return PyModule_Create(&RemapModule);
}
