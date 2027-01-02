#include "device/python.h"
#include "flow.h"
#include "cells.h"
#include "gas.h"
#include "grains.h"

#include <mutex>

/* flowfield._flow: what fluid.py calls. */
namespace {

using namespace m00nny::device;
using flowfield::Flow;
using flowfield::Cells;
using flowfield::Gas;
using flowfield::Law;

struct FlowObject
{
    PyObject_HEAD
    Flow* flow;
    std::mutex* busy;                           // one call at a time: they share the flow's room
};

struct CellsObject
{
    PyObject_HEAD
    Cells* gas;
    std::mutex* busy;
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

PyObject* Flow_kick(FlowObject*, PyObject*);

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
    {"kick",         (PyCFunction)Flow_kick,         METH_O,       "Momentum [d][places], flat, given at once."},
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
    int bath, cut, newton, inner, threads, single = 0;
    const char* device = "cpu";
    if (!PyArg_ParseTuple(args, "iiidddddpppii|sp", &law.dimensions, &law.grid, &law.order, &law.tau, &law.heat, &law.power, &law.reach, &law.close, &bath, &cut, &newton,
                          &inner, &threads, &device, &single)) return NULL;
    law.bath = bath, law.cut = cut, law.newton = newton;
    return guarded([&]
    {
        auto gas = std::make_unique<Gas>(law, inner, threads, device, single);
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

template <typename Object>
PyObject* kicked(Object* self, PyObject* given, auto Object::* fluid)
{
    return guarded([&]() -> PyObject*
    {
        const Array momentum(given, "d", 1);
        if (momentum.view.shape[0] != numbers(*(self->*fluid), (self->*fluid)->law.dimensions)) throw std::invalid_argument("a momentum has dimensions times the places of the grid");
        alone(self, [&] { (self->*fluid)->kick(static_cast<const double*>(momentum.view.buf)); });
        Py_RETURN_NONE;
    });
}

PyObject* Gas_kick(GasObject* self, PyObject* given) { return kicked(self, given, &GasObject::gas); }
PyObject* Flow_kick(FlowObject* self, PyObject* given) { return kicked(self, given, &FlowObject::flow); }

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

/* ── the cells: as a gas, and how they lie ── */

PyObject*
Cells_new
(PyTypeObject *type, PyObject *args, PyObject *)
{
    Law law;
    int bath, cut, newton, inner, threads, single = 0, dealt = 0;
    const char* device = "cpu";
    if (!PyArg_ParseTuple(args, "iiidddddpppii|spp", &law.dimensions, &law.grid, &law.order, &law.tau, &law.heat, &law.power, &law.reach, &law.close, &bath, &cut, &newton,
                          &inner, &threads, &device, &single, &dealt)) return NULL;
    law.bath = bath, law.cut = cut, law.newton = newton;
    return guarded([&]
    {
        auto gas = std::make_unique<Cells>(law, inner, threads, device, single, dealt);
        auto* self = reinterpret_cast<CellsObject*>(type->tp_alloc(type, 0));
        if (!self) throw PythonError();
        self->busy = new std::mutex, self->gas = gas.release();
        return reinterpret_cast<PyObject*>(self);
    });
}

void
Cells_dealloc
(CellsObject *self)
{
    delete self->gas;
    delete self->busy;
    PyTypeObject* type = Py_TYPE(self);
    type->tp_free(reinterpret_cast<PyObject*>(self));
    Py_DECREF(type);
}

PyObject*
Cells_set
(CellsObject *self, PyObject *args)
{
    PyObject *density, *u, *theta;
    if (!PyArg_ParseTuple(args, "OOO", &density, &u, &theta)) return NULL;
    return guarded([&]
    {
        const Cells& gas = *self->gas;
        const Given a(density, numbers(gas, 1)), b(u, numbers(gas, gas.law.dimensions)), c(theta, numbers(gas, gas.pairs));
        alone(self, [&] { self->gas->set(a.data, b.data, c.data); });
        Py_INCREF(Py_None);
        return Py_None;
    });
}

PyObject*
Cells_hold
(CellsObject *self, PyObject *args)
{
    PyObject *rate, *velocity, *heat, *density;
    if (!PyArg_ParseTuple(args, "OOOO", &rate, &velocity, &heat, &density)) return NULL;
    return guarded([&]
    {
        const Cells& gas = *self->gas;
        const Given a(rate, numbers(gas, 1)), b(velocity, numbers(gas, gas.law.dimensions)), c(heat, numbers(gas, 1)), e(density, numbers(gas, 1));
        if (a.data && !(b.data && c.data && e.data)) throw std::invalid_argument("what holds the gas has a velocity, a heat and a density");
        alone(self, [&] { self->gas->hold(a.data, b.data, c.data, e.data); });
        Py_INCREF(Py_None);
        return Py_None;
    });
}

PyObject*
Cells_lean
(CellsObject *self, PyObject *how)
{
    const int on = PyObject_IsTrue(how);
    if (on < 0) return NULL;
    return guarded([&]
    {
        alone(self, [&] { self->gas->lean(on > 0); });
        Py_INCREF(Py_None);
        return Py_None;
    });
}

PyObject*
Cells_sides
(CellsObject *self, PyObject *what)
{
    return guarded([&]
    {
        const Py_ssize_t size = PyObject_Length(what);
        if (size < 0) throw std::invalid_argument("sides are numbers");
        const Given a(what, size);
        alone(self, [&] { self->gas->sides(size ? a.data : nullptr, static_cast<int>(size / 11)); });
        Py_INCREF(Py_None);
        return Py_None;
    });
}

PyObject*
Cells_carry
(CellsObject *self, PyObject *other)
{
    if (Py_TYPE(other) != Py_TYPE(self) || other == reinterpret_cast<PyObject*>(self)) { PyErr_SetString(PyExc_TypeError, "other Cells are needed"); return NULL; }
    return guarded([&]
    {
        auto* const from = reinterpret_cast<CellsObject*>(other);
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
Cells_get
(CellsObject *self, PyObject *)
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
Cells_step
(CellsObject *self, PyObject *args)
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
Cells_longest_step
(CellsObject *self, PyObject *)
{
    return guarded([&]
    {
        double dt = 0;
        alone(self, [&] { dt = self->gas->longest_step(); });
        return PyFloat_FromDouble(dt);
    });
}

PyObject* Cells_kick(CellsObject* self, PyObject* given) { return kicked(self, given, &CellsObject::gas); }

PyObject*
Cells_push
(CellsObject *self, PyObject *)
{
    return guarded([&]
    {
        double out[3] = {0, 0, 0};
        alone(self, [&] { self->gas->push(out); });
        return self->gas->law.dimensions == 2 ? Py_BuildValue("dd", out[0], out[1]) : Py_BuildValue("ddd", out[0], out[1], out[2]);
    });
}

PyObject*
Cells_measure
(CellsObject *self, PyObject *)
{
    return guarded([&]
    {
        flowfield::CellsMeasure m;
        alone(self, [&] { m = self->gas->measure(); });
        PyObject* const all = described(m, self->gas->turns);
        if (!all) return all;
        for (const auto& [name, value] : {std::pair{"least_density", m.least_density}, {"most_density", m.most_density}, {"mach", m.mach}, {"held_back", m.held_back}, {"uneven", m.uneven}, {"amount", m.kept[0]}, {"along_x", m.kept[1]},
                                         {"along_y", m.kept[2]}, {"along_z", m.kept[3]}})
        {
            PyObject* const number = PyFloat_FromDouble(value);
            const bool wrong = !number || PyDict_SetItemString(all, name, number) < 0;
            Py_XDECREF(number);
            if (wrong) { Py_DECREF(all); return static_cast<PyObject*>(NULL); }
        }
        return all;
    });
}

PyObject*
Cells_walls
(CellsObject *self, PyObject *args)
{
    PyObject* solid;
    int bodies, fine;
    if (!PyArg_ParseTuple(args, "Oii", &solid, &bodies, &fine)) return NULL;
    return guarded([&]
    {
        if (fine < 1 || bodies < 0) throw std::invalid_argument("fine is 1 or more");
        Py_ssize_t many = numbers(*self->gas, bodies);
        for (int a = 0; a < self->gas->law.dimensions; a++) many *= fine;
        const Given a(solid, many);
        alone(self, [&] { self->gas->walls(a.data, bodies, fine); });
        Py_INCREF(Py_None);
        return Py_None;
    });
}

PyObject*
Cells_bodies
(CellsObject *self, PyObject *poses)
{
    return guarded([&]
    {
        const Given a(poses, static_cast<Py_ssize_t>(self->gas->standing()) * (4 * self->gas->law.dimensions + 3));
        if (a.data) alone(self, [&] { self->gas->bodies(a.data); });
        Py_INCREF(Py_None);
        return Py_None;
    });
}

PyObject*
Cells_places
(CellsObject *self, PyObject *)
{
    return guarded([&]
    {
        const Py_ssize_t many = self->gas->many();
        PyObject *const middle = bytes(many * self->gas->law.dimensions), *const variance = bytes(many * self->gas->pairs);
        alone(self, [&] { self->gas->places(numbers_in(middle), numbers_in(variance)); });
        return Py_BuildValue("NN", middle, variance);
    });
}

PyObject*
Cells_parts
(CellsObject *self, PyObject *)
{
    return guarded([&]
    {
        std::vector<double> edges, rooms;
        alone(self, [&] { self->gas->parts(edges, rooms); });
        PyObject *const lines = bytes(static_cast<Py_ssize_t>(edges.size())), *const room = bytes(static_cast<Py_ssize_t>(rooms.size()));
        std::copy(edges.begin(), edges.end(), numbers_in(lines)), std::copy(rooms.begin(), rooms.end(), numbers_in(room));
        return Py_BuildValue("NN", lines, room);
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
    {"kick",         (PyCFunction)Gas_kick,         METH_O,       "Momentum [d][places], flat, given at once."},
    {"push",         (PyCFunction)Gas_push,         METH_NOARGS,  "The momentum given to what stands in the gas since the last time."},
    {"measure",      (PyCFunction)Gas_measure,      METH_NOARGS,  "Means over the box and the farthest values."},
    {NULL, NULL, 0, NULL} /* sentinel */
};

PyType_Slot Gas_slots[] =
{
    {Py_tp_new, (void*)Gas_new}, {Py_tp_dealloc, (void*)Gas_dealloc}, {Py_tp_methods, Gas_methods},
    {Py_tp_doc, (void*)"Gas(dimensions, grid, order, tau, heat, power, reach, close, bath, cut, newton, inner, threads, device, single)"}, {0, NULL}
};

PyType_Spec Gas_spec = {"flowfield._flow.Gas", sizeof(GasObject), 0, Py_TPFLAGS_DEFAULT, Gas_slots};

PyMethodDef Cells_methods[] =
{
    {"set",          (PyCFunction)Cells_set,          METH_VARARGS, "(density, u, Theta), flat; None: 1, still, the heat of the law."},
    {"carry",        (PyCFunction)Cells_carry,        METH_O,       "Begins with what is in other cells of the same lattice."},
    {"hold",         (PyCFunction)Cells_hold,         METH_VARARGS, "(rate, velocity, heat, density), flat: what the gas passes; a heat or a density that is no number is kept. None: nothing."},
    {"get",          (PyCFunction)Cells_get,          METH_NOARGS,  "(density, u, d_j u_i, Theta) as bytearrays."},
    {"step",         (PyCFunction)Cells_step,         METH_VARARGS, "(dt, how many)"},
    {"longest_step", (PyCFunction)Cells_longest_step, METH_NOARGS,  "A time step that is stable now and follows tau."},
    {"kick",         (PyCFunction)Cells_kick,         METH_O,       "Momentum [d][places], flat, given at once."},
    {"push",         (PyCFunction)Cells_push,         METH_NOARGS,  "The momentum given to what stands in the gas since the last time."},
    {"measure",      (PyCFunction)Cells_measure,      METH_NOARGS,  "Means over the box and the farthest values."},
    {"walls",        (PyCFunction)Cells_walls,        METH_VARARGS, "(solid [bodies][lattice so many times finer], bodies, fine): what throws the gas back; None: nothing."},
    {"bodies",       (PyCFunction)Cells_bodies,       METH_O,       "Of each body: the middle about which it turned [d], where that is now [d], the angle, its velocity [d], its turning, how its surface slides [d], its heat."},
    {"sides",        (PyCFunction)Cells_sides,        METH_O,       "What is open of the sides of the box, 11 numbers each: axis, high side, where it is, from, to along the first other axis, the velocity outside [3], heat, density, and whether as much comes in as goes out in place of what that density sends."},
    {"lean",         (PyCFunction)Cells_lean,         METH_O,       "Whether the cells are dealt out by the velocity as well as by the place."},
    {"places",       (PyCFunction)Cells_places,       METH_NOARGS,  "(middles [each][d], variances of the places [each][pairs]) as bytearrays."},
    {"parts",        (PyCFunction)Cells_parts,        METH_NOARGS,  "(lines round the parts that the cells have of the plane, or of that in the middle of the box [n][x0, y0, x1, y1], how large each part is [each]) as bytearrays."},
    {NULL, NULL, 0, NULL} /* sentinel */
};

PyType_Slot Cells_slots[] =
{
    {Py_tp_new, (void*)Cells_new}, {Py_tp_dealloc, (void*)Cells_dealloc}, {Py_tp_methods, Cells_methods},
    {Py_tp_doc, (void*)"Cells(dimensions, grid, order, tau, heat, power, reach, close, bath, cut, newton, inner, threads, device, single)"}, {0, NULL}
};

PyType_Spec Cells_spec = {"flowfield._flow.Cells", sizeof(CellsObject), 0, Py_TPFLAGS_DEFAULT, Cells_slots};

/* ── grains ── */

long of_grid(int dimensions, int grid)
{
    if (dimensions < 2 || dimensions > 3 || grid < 3) throw std::invalid_argument("two dimensions or three, and three places or more along each");
    return dimensions == 2 ? static_cast<long>(grid) * grid : static_cast<long>(grid) * grid * grid;
}

double* to_write(const Array& a)
{
    if (a.view.readonly) throw std::invalid_argument("the array is written to, and this one is read-only");
    return static_cast<double*>(a.view.buf);
}

template <bool INTO>
PyObject* Grains_trade(PyObject*, PyObject* args)
{
    return guarded([&]() -> PyObject*
    {
        PyObject *in, *at, *to;
        int grid;
        double side;
        if (!PyArg_ParseTuple(args, "OidOO", &in, &grid, &side, &at, &to)) throw PythonError();
        const Array values(in, "d", 2), places(at, "d", 2), out(to, "d", 2);
        const int dimensions = static_cast<int>(places.view.shape[1]), count = static_cast<int>(values.view.shape[0]);
        const long all = of_grid(dimensions, grid), many = places.view.shape[0];
        const Array &fields = INTO ? out : values, &each = INTO ? values : out;
        if (fields.view.shape[1] != all || each.view.shape[1] != many || fields.view.shape[0] != each.view.shape[0]) throw std::invalid_argument("fields are [count][places of the grid], what the grains have is [count][grains]");
        double* const place = to_write(out);
        const auto of = [](const Array& a) { return static_cast<const double*>(a.view.buf); };
        for (long n = 0; n < many * dimensions; n++) if (!(std::abs(of(places)[n]) < 1e6)) throw std::invalid_argument("a grain is nowhere");
        const LibM00nnyNoGILScope without;
        if constexpr (INTO) flowfield::spread(of(values), count, dimensions, grid, side, of(places), many, place);
        else flowfield::gather(of(values), count, dimensions, grid, side, of(places), many, place);
        Py_RETURN_NONE;
    });
}

PyObject* Grains_apart(PyObject*, PyObject* args)
{
    return guarded([&]() -> PyObject*
    {
        PyObject *at, *owners, *radii, *shares, *to;
        double side;
        if (!PyArg_ParseTuple(args, "OOOOdO", &at, &owners, &radii, &shares, &side, &to)) throw PythonError();
        const Array beads(at, "d", 2), owner(owners, "i", 1), radius(radii, "d", 1), share(shares, "d", 1), move(to, "d", 2);
        const Py_ssize_t many = beads.view.shape[0];
        if (owner.view.shape[0] != many || radius.view.shape[0] != many || share.view.shape[0] != many || move.view.shape[0] != many || move.view.shape[1] != beads.view.shape[1] || beads.view.shape[1] < 2 || beads.view.shape[1] > 3)
            throw std::invalid_argument("each bead has a place, an owner, a radius, a share and a move");
        double* const out = to_write(move);
        long pairs;
        {
            const LibM00nnyNoGILScope without;
            pairs = flowfield::apart(static_cast<const double*>(beads.view.buf), static_cast<const int*>(owner.view.buf), static_cast<const double*>(radius.view.buf),
                                     static_cast<const double*>(share.view.buf), many, static_cast<int>(beads.view.shape[1]), side, out);
        }
        return PyLong_FromLong(pairs);
    });
}

PyMethodDef Flow_functions[] =
{
    {"cuda_ptx", (PyCFunction)Device_cuda_ptx, METH_O, "The kernels, by CUDA's compiler alone; whether in 32 bits."},
    {"metal_text", (PyCFunction)Device_metal_text, METH_NOARGS, "The kernels as Metal is given them."},
    {"gather", Grains_trade<false>, METH_VARARGS, "(fields [count][places], grid, side, grains [many][d], out [count][many])"},
    {"spread", Grains_trade<true>,  METH_VARARGS, "(values [count][many], grid, side, grains [many][d], out [count][places]), added to out"},
    {"apart",  Grains_apart,        METH_VARARGS, "(beads [many][d], owner, radius, share, side, move [many][d]) -> how many pairs overlap"},
    {NULL, NULL, 0, NULL} /* sentinel */
};

PyModuleDef Flow_Module =
{
    .m_base    = PyModuleDef_HEAD_INIT,
    .m_name    = "_flow",
    .m_doc     = "The mean velocity and the heat tensor of a fluid in a periodic box",
    .m_size    = -1,
    .m_methods = Flow_functions,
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
    type = PyType_FromSpec(&Cells_spec);
    if (!type || PyModule_AddObjectRef(module, "Cells", type) < 0) { Py_XDECREF(type); Py_DECREF(module); return NULL; }
    Py_DECREF(type);
    return module;
}
