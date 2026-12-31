#include <Python.h>
#include <numpy/arrayobject.h>


// PyObject *einsum_mnij_mnij(PyObject *self, PyObject *args);
// PyObject *einsum_ij_mn2mnij(PyObject *self, PyObject *args);
// PyObject *einsum_m_n2mn(PyObject *self, PyObject *args);

// PyObject *phonon_modes_sum(PyObject *self, PyObject *args);

// PyObject *eliashberg_spectrum_cal_helper(PyObject *self, PyObject *args);
PyObject *eliashberg_spectrum_cal_EPC_helper_sparse(PyObject *self, PyObject *args);
PyObject *eliashberg_spectrum_cal_EPC_helper_sparse_batch(PyObject *self, PyObject *args);
PyObject *eliashberg_spectrum_cal_EPC_helper_sparse_soc(PyObject *self, PyObject *args);

PyObject *epc_elements_cal_helper_sparse(PyObject *self, PyObject *args);
PyObject *epc_project_initial_sparse(PyObject *self, PyObject *args);

PyObject *scattering_rate_cal_EPC_helper_sparse_soc(PyObject *self, PyObject *args);
PyObject *scattering_rate_cal_EPC_helper_sparse(PyObject *self, PyObject *args);
PyObject *scattering_rate_cal_EPC_helper_sparse_batch(PyObject *self, PyObject *args);

PyObject *breakdown_rate_cal_EPC_helper_sparse(PyObject *self, PyObject *args);

PyObject *transport_eliashberg_function_cal_EPC_iso_helper_sparse(PyObject *self, PyObject *args);

PyObject *dynamics_setup_helper_sparse(PyObject *self, PyObject *args);

PyObject *electron_self_energy_cal_EPC_helper_sparse(PyObject *self, PyObject *args);
PyObject *prepare_sparse_grad_cache(PyObject *self, PyObject *args);
PyObject *electron_self_energy_cal_EPC_helper_sparse_batch(PyObject *self, PyObject *args);
PyObject *prepare_grad_mat(PyObject *self, PyObject *args);
PyObject *free_grad_mat_context(PyObject *self, PyObject *args);
PyObject *epc_profile_reset(PyObject *self, PyObject *args);
PyObject *epc_profile_snapshot(PyObject *self, PyObject *args);

static PyMethodDef functions[] = {
    {"eliashberg_spectrum_cal_EPC_helper_sparse", (PyCFunction)eliashberg_spectrum_cal_EPC_helper_sparse, METH_VARARGS, 0},
    {"eliashberg_spectrum_cal_EPC_helper_sparse_batch", (PyCFunction)eliashberg_spectrum_cal_EPC_helper_sparse_batch, METH_VARARGS, 0},
    {"eliashberg_spectrum_cal_EPC_helper_sparse_soc", (PyCFunction)eliashberg_spectrum_cal_EPC_helper_sparse_soc, METH_VARARGS, 0},
    {"epc_elements_cal_helper_sparse", (PyCFunction)epc_elements_cal_helper_sparse, METH_VARARGS, 0},
    {"epc_project_initial_sparse", epc_project_initial_sparse, METH_VARARGS, 0},
    {"scattering_rate_cal_EPC_helper_sparse_soc", (PyCFunction)scattering_rate_cal_EPC_helper_sparse_soc, METH_VARARGS, 0},
    {"scattering_rate_cal_EPC_helper_sparse", (PyCFunction)scattering_rate_cal_EPC_helper_sparse, METH_VARARGS, 0},
    {"scattering_rate_cal_EPC_helper_sparse_batch", (PyCFunction)scattering_rate_cal_EPC_helper_sparse_batch, METH_VARARGS, 0},
    {"breakdown_rate_cal_EPC_helper_sparse", (PyCFunction)breakdown_rate_cal_EPC_helper_sparse, METH_VARARGS, 0},
    {"transport_eliashberg_function_cal_EPC_iso_helper_sparse", (PyCFunction)transport_eliashberg_function_cal_EPC_iso_helper_sparse, METH_VARARGS, 0},
    {"dynamics_setup_helper_sparse", (PyCFunction)dynamics_setup_helper_sparse, METH_VARARGS, 0},
    {"electron_self_energy_cal_EPC_helper_sparse", (PyCFunction)electron_self_energy_cal_EPC_helper_sparse, METH_VARARGS, 0},
    {"prepare_sparse_grad_cache", (PyCFunction)prepare_sparse_grad_cache, METH_VARARGS, 0},
    {"electron_self_energy_cal_EPC_helper_sparse_batch", (PyCFunction)electron_self_energy_cal_EPC_helper_sparse_batch, METH_VARARGS, 0},
    {"prepare_grad_mat", (PyCFunction)prepare_grad_mat, METH_VARARGS, 0},
    {"free_grad_mat_context", (PyCFunction)free_grad_mat_context, METH_VARARGS, 0},
    {"epc_profile_reset", (PyCFunction)epc_profile_reset, METH_NOARGS, 0},
    {"epc_profile_snapshot", (PyCFunction)epc_profile_snapshot, METH_NOARGS, 0},
    {NULL, NULL, 0, NULL}};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_native",
    "C-extension for QTrans",
    -1,
    functions};

PyMODINIT_FUNC PyInit__native(void)
{
    Py_Initialize();
    import_array();
    PyObject *module = PyModule_Create(&moduledef);
    if (module && PyModule_AddIntConstant(module, "HAS_PROJECTED_AMPLITUDES", 1) < 0) {
        Py_DECREF(module);
        return NULL;
    }
    return module;
}
