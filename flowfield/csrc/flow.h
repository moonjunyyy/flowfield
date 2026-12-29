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

D is what the jet does that is cut off above the second order. Where Theta is the same everywhere it takes the wave number
k away at the rate 2 h / (1/tau + sqrt(3 h)), h = k . Theta k: how far the heat along k reaches. Theta is not the same
everywhere, so h is the operator it stands for,

    D = 2 A / (1/tau + sqrt(3 A)),        A = - div(Theta(x) grad),

of the Theta of each place. A takes nothing from a mean, so D keeps the energy; and D only mixes the Theta of places with
weights above 0, so Theta stays a variance and log det Theta grows.

With `order` 3 or 4 the third and fourth cumulants of the velocities are followed too (ladder.h): then - d_k Q_ijk is added to
the change of Theta, and D stands at the last order N + 1 that is kept, D = (N + 1) A / (1/tau + sqrt((N + 2) A)).

The round part is tr Theta / d (the heat stays in the fluid, `bath` false), or a given heat (`bath` true).
With `newton` the fluid is Navier and Stokes' of the viscosity heat * tau, and Theta is not there.
*/
/*
What stands in the box holds the fluid at each place x at a rate r(x): the velocities there are taken over, r a unit of time, by
velocities of the mean v(x) that are spread evenly in all directions. So

    du/dt     gets  - r (u - v)
    dTheta/dt gets  - r (Theta - h 1) + r (u - v)(u - v)^T

and h is a given heat, or, where the heat is kept, what the motion and the heat there make together: then the energy still
closes, and what a wall at rest takes from the motion is heat. A wall is a high rate; so is a wind that is blown in.
*/
struct Law
{
    int dimensions = 3, grid = 32, order = 2;
    double tau = 0.1, heat = 1, power = 0, reach = 2.5;     // power: given to the wave numbers up to reach
    double close = 1e-4;                                    // D[Theta] is taken to about this share of its size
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
    // [grid]..: rate; [dimensions][grid]..: velocity; [grid]..: heat, not a number where it is kept. rate null: nothing holds
    void hold(const double* rate, const double* velocity, const double* heat);
    void carry(const Flow& from);                           // begins with what is in another of the same grid; its heat becomes this one's
    void kick(const double* momentum);                      // [dimensions][grid]..: given at once; what of it would press the fluid together, the pressure takes
    void step(double dt, int count);
    double longest_step();                                  // that is still stable and follows tau
    Measure measure();
    int turns = 0;                                          // of the last act(): how many times A was taken
    const Law law;
    const Ladder ladder;
    const int pairs, wide;                                  // of Theta; wide: the wave numbers that are kept along a line

private:
    struct Parts;
    using Columns = std::function<void(int thread, int column, double* const* in, double* const* out)>;
    // gives a plane of the first wave number k of a field; room: two planes, for what it makes itself
    using Load = std::function<void(int field, int k, double* room, const double*& re, const double*& im)>;
    void columns(const Load& load, int loaded, int made, const Columns& act);       // act: LANES lines along the first axis
    Load of(const double* state) const;                                             // u_i, d_j u_i, Theta
    double rate(double a) const;                                                    // of D where A is a
    // to += f(A) from, both states, for each part of the last cumulant that is kept, with the A of the Theta that lay_heat() or rates() left
    void act(const std::function<double(double)>& f, const double* from, double* to, double close);
    void lay_heat(const double* state);                                             // Theta in the places, for A
    void cut(double* state, double time);                                           // what D alone does to a state in a time
    void rates(const double* state, double* out, bool cuts);                        // all but the relaxation; cuts: D too
    void relax(double* state, double time);                                         // the relaxation, exactly
    std::unique_ptr<Parts> own;
};

} // namespace flowfield
#endif // FLOWFIELD_FLOW_H
