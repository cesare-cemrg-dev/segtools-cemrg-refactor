// Disable deprecated API versions
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define PY_SSIZE_T_CLEAN
#include <math.h>
#include "Python.h"
#include "numpy/arrayobject.h"
#include "typechecks.h"

typedef enum {CYLINDER, CONE} cushion_type;

typedef struct Cushion_ {
    double start[3];
    double offset[3]; // Negative of start
    double axis[3];
    double length;
    double end_thickness;
    double radius;
    double cosine;
    cushion_type type;
} Cushion;

// Prototypes
void copy3(double *from, double *to);
void scale3(double *input, double scale, double *result);
void add3(double *input1, double *input2, double *result);
double magnitude3(double *vec);
double dot3(double *vec1, double *vec2);
void init_cylinder(Cushion *cushion, double *start, double *axis,
                   double length, double end_thickness, double radius);
void init_cone(Cushion *cushion, double *start, double *axis,
               double length, double end_thickness, double angle);
char in_cushion(Cushion *cushion, double *coord);
char validate_arguments(PyArrayObject *pyseg, PyObject *start, PyObject *axis,
                        PyObject *res, PyObject *origin);

// Implementations
void copy3(double *from, double *to) {
    uint8_t i;
    for (i=0; i<3; i++) to[i] = from[i];
}
void scale3(double *input, double scale, double *result) {
    uint8_t i;
    for (i=0; i<3; i++) result[i] = input[i] * scale;
}
void add3(double *input1, double *input2, double *result) {
    uint8_t i;
    for (i=0; i<3; i++) result[i] = input1[i] + input2[i];
}
double magnitude3(double *vec) {
    return sqrt(dot3(vec, vec));
}
double dot3(double *vec1, double *vec2) {
    return vec1[0]*vec2[0] + vec1[1]*vec2[1] + vec1[2]*vec2[2];
}

void init_cylinder(Cushion *cushion, double *start, double *axis,
                   double length, double end_thickness, double radius) {
    cushion->type = CYLINDER;   
    copy3(start, cushion->start);
    scale3(start, -1., cushion->offset);
    double mag = magnitude3(axis);
    scale3(axis, 1./mag, cushion->axis);
    cushion->length = length;
    cushion->end_thickness = end_thickness;
    cushion->radius = radius;
}

void init_cone(Cushion *cushion, double *start, double *axis,
               double length, double end_thickness, double angle) {
    cushion->type = CONE;   
    copy3(start, cushion->start);
    scale3(start, -1., cushion->offset);
    double mag = magnitude3(axis);
    scale3(axis, 1./mag, cushion->axis);
    cushion->length = length;
    cushion->end_thickness = end_thickness;
    cushion->cosine = cos(angle);
}

char in_cushion(Cushion *cushion, double *coord) {

    double from_centre[3];
    add3(coord, cushion->offset, from_centre);

    // Get distance along axis
    double dist;
    dist = dot3(from_centre, cushion->axis);

    // Is it in direction of axis?
    if (dist < 0.0) return 0;

    // Is it in allowed length?
    if (dist > cushion->length) return 0;

    double r, cosine;

    switch (cushion->type) {

        case CYLINDER:

            // Get distance from axis
            r = sqrt(dot3(from_centre, from_centre) - dist*dist);

            if (r <= cushion->radius) {
                if (dist >= (cushion->length - cushion->end_thickness))
                    return 2;
                else
                    return 1;
            }
            break;

        case CONE:

            // Get cosine angle from axis
            cosine = dist/magnitude3(from_centre);

            // If angle inside bounds, cosine will be greater
            if (cosine >= cushion->cosine) {
                if (dist >= (cushion->length - cushion->end_thickness))
                    return 2;
                else
                    return 1;
            }
            break;
    }

    return 0;
}

char validate_arguments(PyArrayObject *pyseg, PyObject *start, PyObject *axis,
                        PyObject *res, PyObject *origin) {
    // Arrays
    if (pyseg == NULL) {
        PyErr_SetString(PyExc_ValueError, "Invalid segmentation array");
        return 0;
    }
    // Check array is uint8 type and 3D
    if ((PyArray_TYPE(pyseg) != NPY_UINT8) || (PyArray_NDIM(pyseg) != 3)) {
        PyErr_SetString(PyExc_ValueError, "Segmentation array not 3D and of dtype uint8");
        return 0;
    }
    
    // 3 Value tuples
    if (!is_3val_tuple(start)) {
        PyErr_SetString(PyExc_ValueError, "start must be a three length tuple");
        return 0;
    }
    if (!is_3val_tuple(axis)) {
        PyErr_SetString(PyExc_ValueError, "axis must be a three length tuple");
        return 0;
    }
    if (!is_3val_tuple(res)) {
        PyErr_SetString(PyExc_ValueError, "res must be a three length tuple");
        return 0;
    }
    if (!is_3val_tuple(origin)) {
        PyErr_SetString(PyExc_ValueError, "origin must be a three length tuple");
        return 0;
    }
    return 1;
}

void cushion_process(PyArrayObject *pyseg, PyObject *pyres, PyObject *pyorigin,
                     Cushion *cushion, uint8_t modtag, uint8_t newtag,
                     uint8_t endtag) {

    // Precompute values for simple lookup-mapping
    double offset[3];
    for (int i=0; i<3; i++) offset[i] = PyFloat_AsDouble(PyTuple_GetItem(pyorigin, i));
    double scale[3];
    for (int i=0; i<3; i++) scale[i]  = PyFloat_AsDouble(PyTuple_GetItem(pyres, i));
    
    // Get image dimensions
    npy_intp *dim  = PyArray_DIMS(pyseg);
    // Dimension strides - number of bytes to skip to
    // index in each dimension
    npy_intp *stride  = PyArray_STRIDES(pyseg);
    // Get internal C array
    uint8_t *seg;
    seg = (uint8_t *) PyArray_DATA(pyseg);

    #pragma omp parallel for schedule(dynamic)
    for (unsigned int i=0; i<dim[0]; i++) {
        for (unsigned int j=0; j<dim[1]; j++) {
            for (unsigned int k=0; k<dim[2]; k++) {
                
                unsigned long i_seg;

                i_seg = stride[0] * i
                      + stride[1] * j
                      + stride[2] * k;

                if (seg[i_seg] != modtag) continue;

                // Get point position
                double coord[3];
                coord[0] = offset[0] + scale[0] * i;
                coord[1] = offset[1] + scale[1] * j;
                coord[2] = offset[2] + scale[2] * k;

                // Check if in cushion, and if in end slice
                char ret = in_cushion(cushion, coord);
                if (ret == 1)
                    seg[i_seg] = newtag;
                else if (ret == 2)
                    seg[i_seg] = endtag;
            }
        }
    }
}

static PyObject *cushion_cone(PyObject *self, PyObject *args, PyObject *keywds) {
  
    // Generic indices
    unsigned int i;

    static char *kwlist[] = {"segmentation",
                             "newtag", "start", "axis", "length", "angle",
                             "resolution", "origin", "modtag",
                             "endthick", "endtag",
                             NULL};

    // Arguments without defaults
    PyArrayObject *pyseg = NULL;
    int           newtag;
    PyObject      *start, *axis;
    double        length, angle;
    
    // Arguments with defaults
    PyObject *res    = Py_BuildValue("ddd", 1.0, 1.0, 1.0);
    PyObject *origin = Py_BuildValue("ddd", 0.0, 0.0, 0.0);
    int      modtag  = 0;
    double   end_thickness = 0.0;
    int      endtag  = 255;

    // Parse arguments
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "OiOOdd|OOidi", kwlist,
                                     &pyseg, &newtag, &start, &axis,
                                     &length, &angle, &res, &origin,
                                     &modtag, &end_thickness, &endtag))
        return NULL;
    if (!validate_arguments(pyseg, start, axis, res, origin)) return NULL;

    // Prepare cushion C struct
    Cushion cone;

    double cstart[3];
    for (i=0; i<3; i++) cstart[i] = PyFloat_AsDouble(PyTuple_GetItem(start, i));
    double caxis[3];
    for (i=0; i<3; i++) caxis[i] = PyFloat_AsDouble(PyTuple_GetItem(axis, i));

    init_cone(&cone, cstart, caxis, length, end_thickness, angle);
    cushion_process(pyseg, res, origin, &cone,
                    (uint8_t) modtag, (uint8_t) newtag, (uint8_t) endtag);

    Py_RETURN_NONE;
}

static PyObject *cushion_cylinder(PyObject *self, PyObject *args, PyObject *keywds) {
  
    // Generic indices
    unsigned int i;

    static char *kwlist[] = {"segmentation",
                             "newtag", "start", "axis", "length", "radius",
                             "resolution", "origin", "modtag",
                             "endthick", "endtag",
                             NULL};

    // Arguments without defaults
    PyArrayObject *pyseg = NULL;
    int           newtag;
    PyObject      *start, *axis;
    double        length, radius;
    
    // Arguments with defaults
    PyObject *res    = Py_BuildValue("ddd", 1.0, 1.0, 1.0);
    PyObject *origin = Py_BuildValue("ddd", 0.0, 0.0, 0.0);
    int      modtag  = 0;
    double   end_thickness = 0.0;
    int      endtag  = 255;

    if (!PyArg_ParseTupleAndKeywords(args, keywds, "OiOOdd|OOidi", kwlist,
                                     &pyseg, &newtag, &start, &axis,
                                     &length, &radius, &res, &origin,
                                     &modtag, &end_thickness, &endtag))
        return NULL;
    if (!validate_arguments(pyseg, start, axis, res, origin)) return NULL;

    // Prepare cushion C struct
    Cushion cylinder;

    double cstart[3];
    for (i=0; i<3; i++) cstart[i] = PyFloat_AsDouble(PyTuple_GetItem(start, i));
    double caxis[3];
    for (i=0; i<3; i++) caxis[i] = PyFloat_AsDouble(PyTuple_GetItem(axis, i));

    init_cylinder(&cylinder, cstart, caxis, length, end_thickness, radius);

    cushion_process(pyseg, res, origin, &cylinder,
                    (uint8_t) modtag, (uint8_t) newtag, (uint8_t) endtag);

    Py_RETURN_NONE;
}

static PyMethodDef CushionMethods[] = {
    {"cone", (PyCFunction)(void(*)(void))cushion_cone, METH_VARARGS|METH_KEYWORDS,
        "Add cone shaped cushion to image segmentation."},
    {"cylinder", (PyCFunction)(void(*)(void))cushion_cylinder, METH_VARARGS|METH_KEYWORDS,
        "Add cylinder shaped cushion to image segmentation."},
    {NULL, NULL, 0, NULL}
};

/*
PyMODINIT_FUNC initcushion(void) {
    (void) Py_InitModule("cushion", CushionMethods);
    import_array();
}
*/

static struct PyModuleDef CushionModule = {
    PyModuleDef_HEAD_INIT,
    "cushion",  /* name of module */
    NULL,       /* module documentation, may be NULL */
    -1,         /* size of per-interpreter state of the module,
                   or -1 if the module keeps state in global variables. */
    CushionMethods
};

PyMODINIT_FUNC
PyInit_cushion(void)
{
    return PyModule_Create(&CushionModule);
}
