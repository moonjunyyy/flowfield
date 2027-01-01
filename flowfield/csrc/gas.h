#ifndef FLOWFIELD_GAS_H
#define FLOWFIELD_GAS_H

#include "state.h"

#include <string>

namespace flowfield {

/*
The fluid of flow.h when its density rho moves too. What every place keeps is an amount, and nothing else has to press:

    d rho/dt          + div(rho u)                                = 0
    d(rho u)/dt       + div(rho (u u + Theta))                    = 0
    d(rho (u u + Theta))/dt + div(rho (u u u + 3 (u Theta) sym))  = - rho (Theta - its round part) / tau - rho D[Theta]

(3 (u Theta) sym: u_i Theta_jk + u_j Theta_ik + u_k Theta_ij). The pressure is rho Theta; it is not solved for, and it runs as
sound. D is as in flow.h, of A = - (1/rho) div(rho Theta grad), which takes nothing from a mean by weight.

A molecule can hold heat that is no motion of its middle (it turns): `inner` directions of it, of the heat w each, which goes
with u, is made even with Theta in tau, and is spread by D as what has no direction is: A / (1/tau + sqrt(2 A)). In the limit
of a short tau the sound then runs at sqrt((1 + 2 / (dimensions + inner)) heat): 1.4 for air is dimensions + inner = 5.

With `newton` it is the gas of Navier, Stokes and Fourier: what the equations above become when tau is short, to the first order in
tau (viscosity heat * tau of each place's heat).

With `order` 3 or 4 the third and fourth cumulants of the velocities are followed too (ladder.h): what is carried are then the moments
rho m_I up to that order, the flux of each along n is rho m_(I n), and D stands at the last cumulant kept. A place whose third or
fourth cumulant is so large that such a gas would have no speeds of its own (measure: held_back) keeps only a part of it.

`power` is the energy given in a unit of time to the widest motions (wave numbers up to `reach`), and no momentum with it.

The box is cut into cells. What goes over a face goes out of one and into the other, so mass, momentum and energy are kept to the
last digit; the values between are parabolas that make no new extreme, so a shock stays a step.
*/
struct GasMeasure : Measure
{
    double least_density = 1e300, most_density = 0, mach = 0, held_back = 0;       // held_back: a share of the places; mach: the farthest speed against that of sound there
};

class GasCard;

class Gas
{
public:
    Gas(const Law& law, int inner, int threads, const std::string& device = "cpu", bool single = false);     // device: "opencl", "cuda": the steps are done on a card (gas_card.h)
    ~Gas();
    void set(const double* density, const double* u, const double* theta);     // density null: 1; theta null: the law's heat
    void get(double* density, double* u, double* gradient, double* theta);
    // as Flow's; density: not a number where it is kept, else what comes in there is so dense
    void hold(const double* rate, const double* velocity, const double* heat, const double* density);
    void carry(const Gas& from);
    void kick(const double* momentum);                      // [dimensions][grid]..: given at once to a unit of the box, the heat as it was
    void step(double dt, int count);
    double longest_step();
    GasMeasure measure();
    void push(double* out);                                 // what the fluid has given to what holds it since the last time, [dimensions]; not to where the density is given
    int turns = 0;
    const State state;
    const Law& law;
    const Ladder& ladder;
    const Moments& moments;
    const int inner, pairs, values;                         // values: rho, u, Theta and the cumulants after it (newton: one heat), the inner heat

private:
    struct Parts;
    void rates(const double* now, double* out);             // of what is kept, from what is kept
    void relax(double time);
    void held(double time);
    void drive(double time);
    double farthest() const;
    double carried_step();
    void cut(double time);
    void home(bool changes);
    GasCard* card();                                        // with what is kept on it; null: the steps are done here
    std::unique_ptr<Parts> own;
};

} // namespace flowfield
#endif // FLOWFIELD_GAS_H
