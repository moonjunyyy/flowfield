#include "device/python.h"
#include "flow.h"

#include <mutex>

/* flowfield._flow: what fluid.py calls. */
namespace {

using namespace m00nny::device;
using flowfield::Flow;
using flowfield::Law;

struct FlowObject
{
    PyObject_HEAD
    Flow* flow;
    std::mutex* busy;                           // one call at a time: they share the flow's room
};

Py_ssize_t numbers(const Flow& flow, int fields)
{
    Py_ssize_t all = fields;
    for (int i = 0; i < flow.law.dimensions; i++) all *= flow.law.grid;
    return all;
}

/* act() without the GIL, and alone. */
template <typename F>
void alone(FlowObject* self, F&& act)
{
    const LibM00nnyNoGILScope without;
    const std::lock_guard<std::mutex> lock(*self->busy);
    act();
}

PyObject* bytes(Py_ssize_t count)
{
    PyObject* out = PyByteArray_FromStringAndSize(NULL, count * static_cast<Py_ssize_t>(sizeof(double)));
    if (!out) throw PythonError();
    return out;
}

double* numbers_in(PyObject* array) { return reinterpret_cast<double*>(PyByteArray_AS_STRING(array)); }

PyObject*
Flow_new
(PyTypeObject *type, PyObject *args, PyObject *)
{
    Law law;
    int bath, cut, newton, threads;
    if (!PyArg_ParseTuple(args, "iidddddpppi", &law.dimensions, &law.grid, &law.tau, &law.heat, &law.power, &law.reach, &law.close, &bath, &cut, &newton,
                          &threads)) return NULL;
    law.bath = bath, law.cut = cut, law.newton = newton;
    return guarded([&]
    {
        auto flow = std::make_unique<Flow>(law, threads);
        auto* self = reinterpret_cast<FlowObject*>(type->tp_alloc(type, 0));
        if (!self) throw PythonError();
        self->busy = new std::mutex, self->flow = flow.release();
        return reinterpret_cast<PyObject*>(self);
    });
}

void
Flow_dealloc
(FlowObject *self)
{
    delete self->flow;
    delete self->busy;
    PyTypeObject* type = Py_TYPE(self);
    type->tp_free(reinterpret_cast<PyObject*>(self));
    Py_DECREF(type);
}

PyObject*
Flow_set
(FlowObject *self, PyObject *args)
{
    PyObject *u_object, *theta_object;
    if (!PyArg_ParseTuple(args, "OO", &u_object, &theta_object)) return NULL;
    return guarded([&]
    {
        const Array u(u_object, "d", 1);
        std::unique_ptr<Array> theta;
        if (theta_object != Py_None) theta = std::make_unique<Array>(theta_object, "d", 1);
        if (u.view.shape[0] != numbers(*self->flow, self->flow->law.dimensions) || (theta && theta->view.shape[0] != numbers(*self->flow, self->flow->pairs)))
            throw std::invalid_argument("the arrays do not fit the grid");
        alone(self, [&] { self->flow->set(static_cast<const double*>(u.view.buf), theta ? static_cast<const double*>(theta->view.buf) : nullptr); });
        Py_INCREF(Py_None);
        return Py_None;
    });
}

PyObject*
Flow_get
(FlowObject *self, PyObject *)
{
    return guarded([&]
    {
        const int d = self->flow->law.dimensions;
        PyObject *const u = bytes(numbers(*self->flow, d)), *const l = bytes(numbers(*self->flow, d * d));
        PyObject* const theta = bytes(self->flow->law.newton ? 0 : numbers(*self->flow, self->flow->pairs));
        alone(self, [&] { self->flow->get(numbers_in(u), numbers_in(l), numbers_in(theta)); });
        return Py_BuildValue("NNN", u, l, theta);
    });
}

PyObject*
Flow_change
(FlowObject *self, PyObject *)
{
    return guarded([&]
    {
        PyObject* const u = bytes(numbers(*self->flow, self->flow->law.dimensions));
        PyObject* const theta = bytes(self->flow->law.newton ? 0 : numbers(*self->flow, self->flow->pairs));
        alone(self, [&] { self->flow->change(numbers_in(u), numbers_in(theta)); });
        return Py_BuildValue("NN", u, theta);
    });
}

PyObject*
Flow_step
(FlowObject *self, PyObject *args)
{
    double dt;
    int count;
    if (!PyArg_ParseTuple(args, "di", &dt, &count)) return NULL;
    return guarded([&]
    {
        alone(self, [&] { self->flow->step(dt, count); });
        Py_INCREF(Py_None);
        return Py_None;
    });
}

PyObject*
Flow_longest_step
(FlowObject *self, PyObject *)
{
    return guarded([&]
    {
        double dt = 0;
        alone(self, [&] { dt = self->flow->longest_step(); });
        return PyFloat_FromDouble(dt);
    });
}

PyObject*
Flow_measure
(FlowObject *self, PyObject *)
{
    return guarded([&]
    {
        flowfield::Measure m;
        alone(self, [&] { m = self->flow->measure(); });
        return Py_BuildValue("{sdsdsdsdsdsdsdsdsdsdsdsi}", "motion", m.motion, "warmth", m.warmth, "information", m.information,
                             "exchange", m.exchange, "strain", m.strain, "spin", m.spin, "least_heat", m.least_heat, "most_heat", m.most_heat,
                             "most_speed", m.most_speed, "most_strain", m.most_strain, "broken", m.broken,
                             "turns", self->flow->turns);
    });
}

PyMethodDef Flow_methods[] =
{
    {"set",          (PyCFunction)Flow_set,          METH_VARARGS, "(u, Theta or None), flat; the part of u with a divergence is left out."},
    {"get",          (PyCFunction)Flow_get,          METH_NOARGS,  "(u, d_j u_i, Theta) as bytearrays."},
    {"change",       (PyCFunction)Flow_change,       METH_NOARGS,  "(du/dt, dTheta/dt) as bytearrays."},
    {"step",         (PyCFunction)Flow_step,         METH_VARARGS, "(dt, how many)"},
    {"longest_step", (PyCFunction)Flow_longest_step, METH_NOARGS,  "A time step that is stable now and follows tau."},
    {"measure",      (PyCFunction)Flow_measure,      METH_NOARGS,  "Means over the box and the farthest values."},
    {NULL, NULL, 0, NULL} /* sentinel */
};

PyType_Slot Flow_slots[] =
{
    {Py_tp_new, (void*)Flow_new}, {Py_tp_dealloc, (void*)Flow_dealloc}, {Py_tp_methods, Flow_methods},
    {Py_tp_doc, (void*)"Flow(dimensions, grid, tau, heat, power, reach, close, bath, cut, newton, threads)"}, {0, NULL}
};

PyType_Spec Flow_spec = {"flowfield._flow.Flow", sizeof(FlowObject), 0, Py_TPFLAGS_DEFAULT, Flow_slots};

PyModuleDef Flow_Module =
{
    .m_base    = PyModuleDef_HEAD_INIT,
    .m_name    = "_flow",
    .m_doc     = "The mean velocity and the heat tensor of a fluid in a periodic box",
    .m_size    = -1,
    .m_methods = NULL,
};

} // namespace

PyMODINIT_FUNC
PyInit__flow
(void)
{
    PyObject* module = LibM00nnyCreateModule(&Flow_Module);
    if (!module) return NULL;
    PyObject* type = PyType_FromSpec(&Flow_spec);
    if (!type || PyModule_AddObjectRef(module, "Flow", type) < 0) { Py_XDECREF(type); Py_DECREF(module); return NULL; }
    Py_DECREF(type);
    return module;
}
