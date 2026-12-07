#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include "Python.h"
#include "numpy/arrayobject.h"
#include "typechecks.h"
#include <zlib.h>

#define BUFSIZE 256
#define BUFFERLINES 1000

PyObject *vox_read(PyObject *filename) {

    char buffer[BUFSIZE];

    // Open file
    FILE *fp;
    fp = fopen(PyUnicode_AsUTF8(filename), "r");

    // Read header
    int dim[3];
    fgets(buffer, BUFSIZE, fp);
    sscanf(buffer, "%d %d %d", dim, dim+1, dim+2);

    float res[3];
    fgets(buffer, BUFSIZE, fp);
    sscanf(buffer, "%f %f %f", res, res+1, res+2);

    // Initialise array
    npy_intp npdim[3] = {dim[0], dim[1], dim[2]};
    PyArrayObject *pyarray;
    pyarray = (PyArrayObject *) PyArray_SimpleNew(3, npdim, NPY_UINT8);

    // Get internal C array
    uint8_t *array;
    array = (uint8_t *) PyArray_DATA(pyarray);

    // Read body
    unsigned int i;
    unsigned int val;  // sscanf("%u") writes a full int; truncated to uint8 below
    unsigned int nvoxels = dim[0] * dim[1] * dim[2];

    for (i=0; i<nvoxels; i++) {
        fgets(buffer, BUFSIZE, fp);
        sscanf(buffer, "%u", &val);
        array[i] = val;
    }

    // Close file
    fclose(fp);

    // Prepare tuple for return
    PyObject *pyres = Py_BuildValue("fff", res[0], res[1], res[2]);
    PyObject *ret = Py_BuildValue("OO", pyarray, pyres);

    return ret;
}

PyObject *vox_read_zlib(PyObject *filename) {

    char buffer[BUFSIZE];

    // Open file
    gzFile file = gzopen(PyUnicode_AsUTF8(filename), "r");

    // Read header
    int dim[3];
    gzgets(file, buffer, BUFSIZE);
    sscanf(buffer, "%d %d %d", dim, dim+1, dim+2);

    float res[3];
    gzgets(file, buffer, BUFSIZE);
    sscanf(buffer, "%f %f %f", res, res+1, res+2);

    // Initialise array
    npy_intp npdim[3] = {dim[0], dim[1], dim[2]};
    PyArrayObject *pyarray;
    pyarray = (PyArrayObject *) PyArray_SimpleNew(3, npdim, NPY_UINT8);

    // Get internal C array
    uint8_t *array;
    array = (uint8_t *) PyArray_DATA(pyarray);

    // Read body
    unsigned int i;
    unsigned int val;  // sscanf("%u") writes a full int; truncated to uint8 below
    unsigned int nvoxels = dim[0] * dim[1] * dim[2];

    for (i=0; i<nvoxels; i++) {
        gzgets(file, buffer, BUFSIZE);
        sscanf(buffer, "%u", &val);
        array[i] = val;
    }

    // Close file
    gzclose(file);

    // Prepare tuple for return
    PyObject *pyres = Py_BuildValue("fff", res[0], res[1], res[2]);
    PyObject *ret = Py_BuildValue("OO", pyarray, pyres);

    return ret;
}

static PyObject *voxio_read(PyObject *self, PyObject *args, PyObject *keywds) {

    static char *kwlist[] = {"filename", "gzip", NULL};

    PyObject      *filename;
    unsigned char compress = 0;

    // Parse arguments
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "O|b", kwlist,
                                     &filename, &compress))
        return NULL;

    // Check filename
    if (!PyUnicode_Check(filename)) {
        PyErr_SetString(PyExc_ValueError, "filename must be a string");
        return NULL;
    }

    // Write the file
    if (compress) return vox_read_zlib(filename);
    else return vox_read(filename);
}

void vox_write(PyObject *filename, PyArrayObject *pyarray, PyObject *resolution) {

    // Open file
    FILE *fp;
    fp = fopen(PyUnicode_AsUTF8(filename), "w");

    // Write header
    npy_intp *dim  = PyArray_DIMS(pyarray);
    fprintf(fp, "%ld %ld %ld\n", (long) dim[0], (long) dim[1], (long) dim[2]);
    fprintf(fp, "%g %g %g\n", PyFloat_AsDouble(PyTuple_GetItem(resolution, 0)),
                              PyFloat_AsDouble(PyTuple_GetItem(resolution, 1)),
                              PyFloat_AsDouble(PyTuple_GetItem(resolution, 2)));

    // Get internal C array
    uint8_t *array;
    array = (uint8_t *) PyArray_DATA(pyarray);

    // Write body
    unsigned int i;
    unsigned int nvoxels = dim[0] * dim[1] * dim[2];
    for (i=0; i<nvoxels; i++)
        fprintf(fp, "%d\n", array[i]);

    // Close file
    fclose(fp);
}

void vox_write_zlib(PyObject *filename, PyArrayObject *pyarray, PyObject *resolution) {

    // Open file
    gzFile file = gzopen(PyUnicode_AsUTF8(filename), "w");

    // Write header
    npy_intp *dim  = PyArray_DIMS(pyarray);
    gzprintf(file, "%ld %ld %ld\n", (long) dim[0], (long) dim[1], (long) dim[2]);
    gzprintf(file, "%e %e %e\n", PyFloat_AsDouble(PyTuple_GetItem(resolution, 0)),
                                 PyFloat_AsDouble(PyTuple_GetItem(resolution, 1)),
                                 PyFloat_AsDouble(PyTuple_GetItem(resolution, 2)));
    
    // Prepare buffer
    char buffer[BUFFERLINES*4 + 1];
    char *bufptr;

    // Get internal C array
    uint8_t *array;
    array = (uint8_t *) PyArray_DATA(pyarray);

    // Write body
    unsigned int blockstart, blockend, i;
    unsigned int nvoxels = dim[0] * dim[1] * dim[2];

    for (blockstart=0; blockstart<nvoxels; blockstart+=BUFFERLINES) {

        // Work out end of block
        blockend = blockstart + BUFFERLINES;
        // Clamp last block to nvoxels
        blockend = blockend > nvoxels ? nvoxels : blockend;

        // Clear buffer
        buffer[0] = '\0';
        // Reset pointer
        bufptr = buffer;

        // Fill buffer
        for (i=blockstart; i<blockend; i++) {
            bufptr += sprintf(bufptr, "%d\n", array[i]);
        }
        
        // Write out buffer
        gzprintf(file, buffer);
    }

    // Close file
    gzclose(file);
}

static PyObject *voxio_write(PyObject *self, PyObject *args, PyObject *keywds) {

    static char *kwlist[] = {"filename", "array", "resolution",
                             "gzip", NULL};

    PyObject      *filename;
    PyArrayObject *pyarray;
    PyObject      *resolution;
    unsigned char compress = 0;

    // Parse arguments
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "OOO|b", kwlist,
                                     &filename, &pyarray, &resolution, &compress))
        return NULL;

    // Check filename
    if (!PyUnicode_Check(filename)) {
        PyErr_SetString(PyExc_ValueError, "filename must be a string");
        return NULL;
    }

    // Check array
    if (pyarray == NULL) {
        PyErr_SetString(PyExc_ValueError, "Invalid array");
        return NULL;
    }
    // Check arrays are uint8 type and 3D
    if ((PyArray_TYPE(pyarray) != NPY_UINT8) || (PyArray_NDIM(pyarray) != 3)) {
        PyErr_SetString(PyExc_ValueError, "array not 3D and of dtype uint8");
        return NULL;
    }

    // Resolution
    if (!is_3val_tuple(resolution)) {
        PyErr_SetString(PyExc_ValueError, "resolution must be a three length tuple");
        return NULL;
    }

    // Write the file
    if (compress) vox_write_zlib(filename, pyarray, resolution);
    else vox_write(filename, pyarray, resolution);

    Py_RETURN_NONE;
}

static PyMethodDef VoxioMethods[] = {
    {"read", (PyCFunction)(void(*)(void))voxio_read, METH_VARARGS|METH_KEYWORDS, "Read vox file as numpy array."},
    {"write", (PyCFunction)(void(*)(void))voxio_write, METH_VARARGS|METH_KEYWORDS, "Write out vox file from numpy array."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef VoxioModule = {
    PyModuleDef_HEAD_INIT,
    "voxio",    /* name of module */
    NULL,       /* module documentation, may be NULL */
    -1,         /* size of per-interpreter state of the module,
                   or -1 if the module keeps state in global variables. */
    VoxioMethods
};

PyMODINIT_FUNC
PyInit_voxio(void)
{
    PyObject *module = PyModule_Create(&VoxioModule);
    if (module == NULL)
        return NULL;
    // Required before any PyArray_* API call (e.g. PyArray_SimpleNew below);
    // import_array() returns NULL on failure.
    import_array();
    return module;
}
