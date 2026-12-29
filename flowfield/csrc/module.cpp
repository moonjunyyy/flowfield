#include "device/python.h"
#include "flow.h"
#include "gas.h"
#include "solid.h"

#include <mutex>

/* flowfield._flow: what fluid.py calls. */
namespace {

using namespace m00nny::device;
using flowfield::Flow;
using flowfield::Gas;
using flowfield::Law;

struct FlowObject
{
    PyObject_HEAD
    Flow* flow;
    std::mutex* busy;                           // one call at a time: they share the flow's room
};

struct GasObject
{
    PyObject_HEAD
    Gas* gas;
    std::mutex* busy;
};

template <typename Fluid>
Py_ssize_t numbers(const Fluid& flow, int fields)
{
    Py_ssize_t all = fields;
    for (int i = 0; i < flow.law.dimensions; i++) all *= flow.law.grid;
    return all;
}

/* act() without the GIL, and alone. */
template <typename Object, typename F>
void alone(Object* self, F&& act)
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

PyObject* described(const flowfield::Measure& m, int turns)
{
    return Py_BuildValue("{sdsdsdsdsdsdsdsdsdsdsdsi}", "motion", m.motion, "warmth", m.warmth, "information", m.information,
                         "exchange", m.exchange, "strain", m.strain, "spin", m.spin, "least_heat", m.least_heat, "most_heat", m.most_heat,
                         "most_speed", m.most_speed, "most_strain", m.most_strain, "broken", m.broken,
                         "turns", turns);
}

PyObject*
Flow_new
(PyTypeObject *type, PyObject *args, PyObject *)
{
    Law law;
    int bath, cut, newton, threads;
    if (!PyArg_ParseTuple(args, "iiidddddpppi", &law.dimensions, &law.grid, &law.order, &law.tau, &law.heat, &law.power, &law.reach, &law.close, &bath, &cut, &newton,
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
Flow_carry
(FlowObject *self, PyObject *other)
{
    if (Py_TYPE(other) != Py_TYPE(self) || other == reinterpret_cast<PyObject*>(self)) { PyErr_SetString(PyExc_TypeError, "another Flow is needed"); return NULL; }
    return guarded([&]
    {
        auto* const from = reinterpret_cast<FlowObject*>(other);
        {
            const LibM00nnyNoGILScope without;
            const std::scoped_lock lock(*self->busy, *from->busy);
            self->flow->carry(*from->flow);
        }
        Py_INCREF(Py_None);
        return Py_None;
    });
}

PyObject*
Flow_hold
(FlowObject *self, PyObject *args)
{
    PyObject *rate_object, *velocity_object, *heat_object;
    if (!PyArg_ParseTuple(args, "OOO", &rate_object, &velocity_object, &heat_object)) return NULL;
    return guarded([&]
    {
        if (rate_object == Py_None) alone(self, [&] { self->flow->hold(nullptr, nullptr, nullptr); });
        else
        {
            const Array rate(rate_object, "d", 1), velocity(velocity_object, "d", 1), heat(heat_object, "d", 1);
            if (rate.view.shape[0] != numbers(*self->flow, 1) || heat.view.shape[0] != rate.view.shape[0]
                || velocity.view.shape[0] != numbers(*self->flow, self->flow->law.dimensions)) throw std::invalid_argument("the arrays do not fit the grid");
            alone(self, [&] { self->flow->hold(static_cast<const double*>(rate.view.buf), static_cast<const double*>(velocity.view.buf), static_cast<const double*>(heat.view.buf)); });
        }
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
        return described(m, self->flow->turns);
    });
}

PyMethodDef Flow_methods[] =
{
    {"set",          (PyCFunction)Flow_set,          METH_VARARGS, "(u, Theta or None), flat; the part of u with a divergence is left out."},
    {"carry",        (PyCFunction)Flow_carry,        METH_O,       "Begins with what is in another flow of the same grid."},
    {"hold",         (PyCFunction)Flow_hold,         METH_VARARGS, "(rate, velocity, heat), flat: what stands in the fluid; a heat that is no number is kept. None: nothing."},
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
    {Py_tp_doc, (void*)"Flow(dimensions, grid, order, tau, heat, power, reach, close, bath, cut, newton, threads)"}, {0, NULL}
};

PyType_Spec Flow_spec = {"flowfield._flow.Flow", sizeof(FlowObject), 0, Py_TPFLAGS_DEFAULT, Flow_slots};

/* Numbers of an array, or null for None. */
struct Given
{
    std::unique_ptr<Array> array;
    const double* data = nullptr;
    Given(PyObject* object, Py_ssize_t count)
    {
        if (object == Py_None) return;
        array = std::make_unique<Array>(object, "d", 1);
        if (array->view.shape[0] != count) throw std::invalid_argument("the arrays do not fit the grid");
        data = static_cast<const double*>(array->view.buf);
    }
};

PyObject*
Gas_new
(PyTypeObject *type, PyObject *args, PyObject *)
{
    Law law;
    int bath, cut, newton, inner, threads;
    if (!PyArg_ParseTuple(args, "iiidddddpppii", &law.dimensions, &law.grid, &law.order, &law.tau, &law.heat, &law.power, &law.reach, &law.close, &bath, &cut, &newton,
                          &inner, &threads)) return NULL;
    law.bath = bath, law.cut = cut, law.newton = newton;
    return guarded([&]
    {
        auto gas = std::make_unique<Gas>(law, inner, threads);
        auto* self = reinterpret_cast<GasObject*>(type->tp_alloc(type, 0));
        if (!self) throw PythonError();
        self->busy = new std::mutex, self->gas = gas.release();
        return reinterpret_cast<PyObject*>(self);
    });
}

void
Gas_dealloc
(GasObject *self)
{
    delete self->gas;
    delete self->busy;
    PyTypeObject* type = Py_TYPE(self);
    type->tp_free(reinterpret_cast<PyObject*>(self));
    Py_DECREF(type);
}

PyObject*
Gas_set
(GasObject *self, PyObject *args)
{
    PyObject *density, *u, *theta;
    if (!PyArg_ParseTuple(args, "OOO", &density, &u, &theta)) return NULL;
    return guarded([&]
    {
        const Gas& gas = *self->gas;
        const Given a(density, numbers(gas, 1)), b(u, numbers(gas, gas.law.dimensions)), c(theta, numbers(gas, gas.pairs));
        alone(self, [&] { self->gas->set(a.data, b.data, c.data); });
        Py_INCREF(Py_None);
        return Py_None;
    });
}

PyObject*
Gas_hold
(GasObject *self, PyObject *args)
{
    PyObject *rate, *velocity, *heat, *density;
    if (!PyArg_ParseTuple(args, "OOOO", &rate, &velocity, &heat, &density)) return NULL;
    return guarded([&]
    {
        const Gas& gas = *self->gas;
        const Given a(rate, numbers(gas, 1)), b(velocity, numbers(gas, gas.law.dimensions)), c(heat, numbers(gas, 1)), e(density, numbers(gas, 1));
        if (a.data && !(b.data && c.data && e.data)) throw std::invalid_argument("what holds the gas has a velocity, a heat and a density");
        alone(self, [&] { self->gas->hold(a.data, b.data, c.data, e.data); });
        Py_INCREF(Py_None);
        return Py_None;
    });
}

PyObject*
Gas_carry
(GasObject *self, PyObject *other)
{
    if (Py_TYPE(other) != Py_TYPE(self) || other == reinterpret_cast<PyObject*>(self)) { PyErr_SetString(PyExc_TypeError, "another Gas is needed"); return NULL; }
    return guarded([&]
    {
        auto* const from = reinterpret_cast<GasObject*>(other);
        {
            const LibM00nnyNoGILScope without;
            const std::scoped_lock lock(*self->busy, *from->busy);
            self->gas->carry(*from->gas);
        }
        Py_INCREF(Py_None);
        return Py_None;
    });
}

PyObject*
Gas_get
(GasObject *self, PyObject *)
{
    return guarded([&]
    {
        const int d = self->gas->law.dimensions;
        PyObject *const density = bytes(numbers(*self->gas, 1)), *const u = bytes(numbers(*self->gas, d));
        PyObject *const l = bytes(numbers(*self->gas, d * d)), *const theta = bytes(numbers(*self->gas, self->gas->pairs));
        alone(self, [&] { self->gas->get(numbers_in(density), numbers_in(u), numbers_in(l), numbers_in(theta)); });
        return Py_BuildValue("NNNN", density, u, l, theta);
    });
}

PyObject*
Gas_step
(GasObject *self, PyObject *args)
{
    double dt;
    int count;
    if (!PyArg_ParseTuple(args, "di", &dt, &count)) return NULL;
    return guarded([&]
    {
        alone(self, [&] { self->gas->step(dt, count); });
        Py_INCREF(Py_None);
        return Py_None;
    });
}

PyObject*
Gas_longest_step
(GasObject *self, PyObject *)
{
    return guarded([&]
    {
        double dt = 0;
        alone(self, [&] { dt = self->gas->longest_step(); });
        return PyFloat_FromDouble(dt);
    });
}

PyObject*
Gas_push
(GasObject *self, PyObject *)
{
    return guarded([&]
    {
        double out[3] = {0, 0, 0};
        alone(self, [&] { self->gas->push(out); });
        return self->gas->law.dimensions == 2 ? Py_BuildValue("dd", out[0], out[1]) : Py_BuildValue("ddd", out[0], out[1], out[2]);
    });
}

PyObject*
Gas_measure
(GasObject *self, PyObject *)
{
    return guarded([&]
    {
        flowfield::GasMeasure m;
        alone(self, [&] { m = self->gas->measure(); });
        PyObject* const all = described(m, self->gas->turns);
        if (!all) return all;
        for (const auto& [name, value] : {std::pair{"least_density", m.least_density}, {"most_density", m.most_density}, {"mach", m.mach}, {"held_back", m.held_back}})
        {
            PyObject* const number = PyFloat_FromDouble(value);
            const bool wrong = !number || PyDict_SetItemString(all, name, number) < 0;
            Py_XDECREF(number);
            if (wrong) { Py_DECREF(all); return static_cast<PyObject*>(NULL); }
        }
        return all;
    });
}

PyMethodDef Gas_methods[] =
{
    {"set",          (PyCFunction)Gas_set,          METH_VARARGS, "(density, u, Theta), flat; None: 1, still, the heat of the law."},
    {"carry",        (PyCFunction)Gas_carry,        METH_O,       "Begins with what is in another gas of the same grid."},
    {"hold",         (PyCFunction)Gas_hold,         METH_VARARGS, "(rate, velocity, heat, density), flat: what stands in the gas; a heat or a density that is no number is kept. None: nothing."},
    {"get",          (PyCFunction)Gas_get,          METH_NOARGS,  "(density, u, d_j u_i, Theta) as bytearrays."},
    {"step",         (PyCFunction)Gas_step,         METH_VARARGS, "(dt, how many)"},
    {"longest_step", (PyCFunction)Gas_longest_step, METH_NOARGS,  "A time step that is stable now and follows tau."},
    {"push",         (PyCFunction)Gas_push,         METH_NOARGS,  "The momentum given to what stands in the gas since the last time."},
    {"measure",      (PyCFunction)Gas_measure,      METH_NOARGS,  "Means over the box and the farthest values."},
    {NULL, NULL, 0, NULL} /* sentinel */
};

PyType_Slot Gas_slots[] =
{
    {Py_tp_new, (void*)Gas_new}, {Py_tp_dealloc, (void*)Gas_dealloc}, {Py_tp_methods, Gas_methods},
    {Py_tp_doc, (void*)"Gas(dimensions, grid, order, tau, heat, power, reach, close, bath, cut, newton, inner, threads)"}, {0, NULL}
};

PyType_Spec Gas_spec = {"flowfield._flow.Gas", sizeof(GasObject), 0, Py_TPFLAGS_DEFAULT, Gas_slots};

/* (triangles [n][3][3] in 0 .. 1 of each axis, nx, ny, nz) -> bytes [nx][ny][nz], 1 inside. */
PyObject*
Solid_voxels
(PyObject *, PyObject *args)
{
    PyObject* object;
    int n[3];
    if (!PyArg_ParseTuple(args, "Oiii", &object, &n[0], &n[1], &n[2])) return NULL;
    return guarded([&]
    {
        const Array triangles(object, "d", 3);
        if (triangles.view.shape[1] != 3 || triangles.view.shape[2] != 3 || n[0] < 1 || n[1] < 1 || n[2] < 1) throw std::invalid_argument("triangles are [n][3][3]");
        PyObject* out = PyByteArray_FromStringAndSize(NULL, static_cast<Py_ssize_t>(n[0]) * n[1] * n[2]);
        if (!out) throw PythonError();
        const LibM00nnyNoGILScope without;
        flowfield::voxels(static_cast<const double*>(triangles.view.buf), triangles.view.shape[0], n, reinterpret_cast<unsigned char*>(PyByteArray_AS_STRING(out)));
        return out;
    });
}

/* (points [n][2] in pixels, y downward, where each outline begins [m], width, height, by parity or by winding) -> bytes [height][width]. */
PyObject*
Solid_fill
(PyObject *, PyObject *args)
{
    PyObject *points_object, *starts_object;
    int width, height, parity;
    if (!PyArg_ParseTuple(args, "OOiip", &points_object, &starts_object, &width, &height, &parity)) return NULL;
    return guarded([&]
    {
        const Array points(points_object, "d", 2), starts(starts_object, "i", 1);
        if (points.view.shape[1] != 2 || width < 1 || height < 1) throw std::invalid_argument("points are [n][2]");
        PyObject* out = PyByteArray_FromStringAndSize(NULL, static_cast<Py_ssize_t>(width) * height);
        if (!out) throw PythonError();
        const LibM00nnyNoGILScope without;
        flowfield::fill(static_cast<const double*>(points.view.buf), points.view.shape[0], static_cast<const int*>(starts.view.buf), starts.view.shape[0],
                        width, height, parity != 0, reinterpret_cast<unsigned char*>(PyByteArray_AS_STRING(out)));
        return out;
    });
}

/* (bytes [height][width], not 0 where something is) -> bytes, 1 where it is or is shut in by it: a drawing's outline becomes its silhouette. */
PyObject*
Solid_shut
(PyObject *, PyObject *object)
{
    return guarded([&]
    {
        const Array marks(object, "B", 2);
        PyObject* out = PyByteArray_FromStringAndSize(NULL, marks.view.len);
        if (!out) throw PythonError();
        const LibM00nnyNoGILScope without;
        flowfield::shut(static_cast<const unsigned char*>(marks.view.buf), static_cast<int>(marks.view.shape[1]), static_cast<int>(marks.view.shape[0]),
                        reinterpret_cast<unsigned char*>(PyByteArray_AS_STRING(out)));
        return out;
    });
}

PyMethodDef Solid_functions[] =
{
    {"voxels", (PyCFunction)Solid_voxels, METH_VARARGS, "What lies inside a surface of triangles."},
    {"fill",   (PyCFunction)Solid_fill,   METH_VARARGS, "What lies inside outlines."},
    {"shut",   (PyCFunction)Solid_shut,   METH_O,       "The silhouette of a drawing."},
    {NULL, NULL, 0, NULL} /* sentinel */
};

PyModuleDef Flow_Module =
{
    .m_base    = PyModuleDef_HEAD_INIT,
    .m_name    = "_flow",
    .m_doc     = "The mean velocity and the heat tensor of a fluid in a periodic box",
    .m_size    = -1,
    .m_methods = Solid_functions,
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
    type = PyType_FromSpec(&Gas_spec);
    if (!type || PyModule_AddObjectRef(module, "Gas", type) < 0) { Py_XDECREF(type); Py_DECREF(module); return NULL; }
    Py_DECREF(type);
    return module;
}
