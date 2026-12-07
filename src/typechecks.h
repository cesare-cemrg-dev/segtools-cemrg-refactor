
#ifndef TYPECHECKS_H
#define TYPECHECKS_H

int is_numeric(PyObject *o);
int is_3val_tuple(PyObject *o);

int is_numeric(PyObject *o) {
    return (PyFloat_Check(o) || PyLong_Check(o));
}

int is_3val_tuple(PyObject *o) {
    if (!PyTuple_Check(o))
        return 0;
    if (PyTuple_Size(o) != 3)
        return 0;
    uint8_t i;
    for (i=0; i<3; i++)
        if (!is_numeric(PyTuple_GetItem(o, i)))
            return 0;
    return 1;
}

#endif
