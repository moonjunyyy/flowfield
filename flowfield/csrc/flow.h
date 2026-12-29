#ifndef FLOWFIELD_FLOW_H
#define FLOWFIELD_FLOW_H

#include "device/crew.h"
#include "lanes.h"

#include <functional>
#include <memory>

namespace flowfield {

/*
The mean velocity u and the heat tensor Theta of a fluid that keeps its density, in a periodic box of side 2 pi:

    du/dt     + div(u u)     = - grad p - div Theta + force
    dTheta/dt + div(u Theta) = - L Theta - Theta L^T - (Theta - its round part) / tau - D[Theta]        L_ij = d_j u_i

D is what the jet does that is cut off above the second order: at the wave number k it takes Theta away at the rate

    D(k) = 2 h k^2 / (1/tau + sqrt(3 h) |k|),        h = the mean Theta along k.

The round part is tr Theta / d (the heat stays in the fluid, `bath` false), or a given heat (`bath` true).
With `newton` the fluid is Navier and Stokes' of the viscosity heat * tau, and Theta is not there.
*/
struct Law
{
    int dimensions = 3, grid = 32;
    double tau = 0.1, heat = 1, power = 0, reach = 2.5;     // power: given to the wave numbers up to reach
    bool bath = false, cut = true, newton = false;
};

/* Means over the box, and the farthest values. */
struct Measure
{
    double motion = 0, warmth = 0, information = 0, exchange = 0, strain = 0, spin = 0;     // |u|^2/2, tr Theta/2, log det Theta/2, -Theta:L, S:S, w.w
    double least_heat = 1e300, most_heat = 0, most_speed = 0, most_strain = 0, broken = 0;  // broken: the share of places where Theta is no variance
};

class Flow
{
public:
    Flow(const Law& law, int threads);
    ~Flow();
    void set(const double* u, const double* theta);         // [dimensions, or its pairs][grid] .. [grid]
    void get(double* u, double* gradient, double* theta);   // any may be null; gradient: [i][j] = d_j u_i
    void change(double* u, double* theta);                  // the right side of the equations, the relaxation too
    void step(double dt, int count);
    double longest_step();                                  // that is still stable and follows tau
    Measure measure();
    const Law law;
    const int pairs, wide;                                  // of Theta; wide: the wave numbers that are kept along a line

private:
    struct Parts;
    using Columns = std::function<void(int thread, int column, double* const* in, double* const* out)>;
    void columns(const double* state, int loaded, int made, const Columns& act);    // act: LANES lines along the first axis
    void rates(const double* state, double* out);                                   // all but the relaxation
    void relax(double* state, double time);                                         // the relaxation, exactly
    std::unique_ptr<Parts> own;
};

} // namespace flowfield
#endif // FLOWFIELD_FLOW_H
