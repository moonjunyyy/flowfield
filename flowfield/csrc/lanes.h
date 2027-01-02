#ifndef FLOWFIELD_LANES_H
#define FLOWFIELD_LANES_H

#include "ladder.h"

#include <vector>

namespace flowfield {

constexpr int LANES = 8;                        // lines transformed side by side, one number of each in a row
constexpr int MOST_FIELDS = 172;                // more than the 34 cumulants of three dimensions with their 102 slopes, and what comes of them

/* One pass of a transform: `radix` numbers become `radix` others, and are turned by the powers in `turn`. */
struct Pass
{
    int radix, length, stride;                  // what is still to be transformed, and how many times it stands side by side
    std::vector<double> turn;                   // [length / radix][radix - 1][cosine, sine]
};

struct Transform
{
    int length = 0;
    std::vector<Pass> passes;
    explicit Transform(int length);             // 2^a 3^b 5^c
};

/* Edges side by side: the normal, how fast the edge goes along it; of the cell on each side what it is in its middle, in order as `faces` has it, and how much that changes to the edge. */
struct Edges
{
    static constexpr int SOME = 64, MOST = 36;
    alignas(64) double n[3][SOME], w[SOME], is[2][MOST][SOME], by[2][MOST][SOME], out[MOST][SOME], mean[MOST][SOME];
};

struct Kernels
{
    // sum over j of x_j exp(-2 pi i j k / length), [length][LANES] each; the result is in re, im, and work is lost.
    // The same with +i: give im for re and re for im.
    void (*transform)(const Transform& plan, double* re, double* im, double* work_re, double* work_im);
    // the products the equations need, of `count` places: see flow.cpp for the order of the fields
    void (*products)(int dimensions, bool heat, const double* const* in, double* const* out, int count);
    // flux: sum over j of Theta_ij d_j v, for each v: theta 00, 11, (22), 01, (02, 12), [count] each; in, out: [v][direction]
    // the products of a ladder, in: every field, then every slope; and what brings the velocities to a round spread: a collision
    // (often: a unit of time; heat below 0: the one there is) and what holds the fluid (hold as below, or null)
    void (*climb)(const Ladder& ladder, const double* const* in, double* const* out, double often, double heat, const double* hold, int count);
    // the pull of what holds the fluid (flow.h): hold is rate, velocity .., heat, kept, [count] each. pull -> pull[i];
    // what Theta loses to it is added to loss (null for a fluid without Theta)
    void (*hold)(int dimensions, const double* hold, const double* const* u, const double* const* theta, double* const* pull, double* const* loss, int count);
    void (*flux)(int dimensions, int fields, const double* theta, const double* const* in, double* const* out, int count);
    // what a gas (gas.h) carries over `count` faces across the direction `n`: at[0 .. 3][value] are the places two and one before the
    // face and one and two behind it. `round`: only one heat, of `freedom` directions; else Theta, and with `inner` the heat within
    void (*faces)(int dimensions, int n, bool round, bool inner, double freedom, const double* const* const* at, double* const* flux, int count);
    // the same of a gas that is followed beyond Theta: the values are rho, the cumulants, the inner heat. far: the farthest speed that
    // carries, in roots of the heat along n
    void (*stairs)(const Ladder& ladder, const Moments& moments, int n, bool inner, double far, const double* const* const* at, double* const* flux, int count);
    // what goes over `count` edges between two cells (across.inl), and what the two have there in the mean
    void (*over)(const Ladder& ladder, const Moments& moments, bool inner, double far, double calm, Edges& e, int count);
};

const Kernels& kernels();                       // the best this processor can do
Kernels plain();
#ifdef LIBM00NNY_X86
Kernels avx2();
Kernels avx512();
#endif

} // namespace flowfield
#endif // FLOWFIELD_LANES_H
