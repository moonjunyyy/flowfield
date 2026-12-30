#ifndef FLOWFIELD_STATE_H
#define FLOWFIELD_STATE_H

#include "flow.h"

#include <algorithm>
#include <cmath>

namespace flowfield {

constexpr int MOST_VALUES = 36;

constexpr int at(int d, int i, int j) { return i == j ? i : d == 2 ? 2 : i + j + 2; }       // as in lanes.cpp

/* The least of the determinants that a variance has above 0; t: 00, 11, (22), 01, (02, 12). */
inline double least_of(int d, const double* t)
{
    double least = std::min(t[0], t[0] * t[1] - t[d] * t[d]);
    if (d == 3) least = std::min(least, t[0] * (t[1] * t[2] - t[5] * t[5]) - t[3] * (t[3] * t[2] - t[5] * t[4]) + t[4] * (t[3] * t[5] - t[1] * t[4]));
    return least;
}

/* What a gas is at a place: rho, u, Theta (`newton`: one heat) and the cumulants after it, the inner heat; and what is kept of it: the amount,
the momentum, the energy .. of a unit of the box, or, where rho is an amount and no density, of that amount. */
struct State
{
    const Law law;
    const Ladder ladder;
    const Moments moments;
    const int d, inner, pairs, values;

    State(const Law& law, int inner);
    void raise(const double* is, double* m) const;                                              // the moments m[field] of the cumulants in is[1 + field]
    void mix(double* is, double share, const double* v, double heat) const;                     // beside so many (a share of both) spread evenly about v with the heat
    void keep(const double* is, double* to, long step) const;                                   // what is kept, each value `step` after the last
    void read(const double* kept, double* is) const;                                            // and back
    void part_of(const double* is, double part[2]) const;                                       // how many times its third and fourth cumulants it could keep (below 1: only a part)
    void relax(double* is, double time) const;                                                  // it becomes round, in half a step of the length 2 time
    // velocities are taken out at `rate` and others put in, of the mean v and the heat (not a number: what there is) and the density (not a number: kept)
    // gives the momentum that went out of a unit of rho
    void held(double* is, double time, double rate, const double* v, double heat, double density, double* gave) const;
    double farthest() const;                                                                    // speed that carries, in roots of the heat
};

} // namespace flowfield
#endif // FLOWFIELD_STATE_H
