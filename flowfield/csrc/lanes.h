#ifndef FLOWFIELD_LANES_H
#define FLOWFIELD_LANES_H

#include <vector>

namespace flowfield {

constexpr int LANES = 8;                        // lines transformed side by side, one number of each in a row
constexpr int MOST_FIELDS = 32;                 // more than the 30 products of three dimensions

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

struct Kernels
{
    // sum over j of x_j exp(-2 pi i j k / length), [length][LANES] each; the result is in re, im, and work is lost.
    // The same with +i: give im for re and re for im.
    void (*transform)(const Transform& plan, double* re, double* im, double* work_re, double* work_im);
    // the products the equations need, of `count` places: see flow.cpp for the order of the fields
    void (*products)(int dimensions, bool heat, const double* const* in, double* const* out, int count);
    // sum over j of Theta_ij d_j v, for each v: theta 00, 11, (22), 01, (02, 12), [count] each; in, out: [v][direction]
    void (*flux)(int dimensions, int fields, const double* theta, const double* const* in, double* const* out, int count);
};

Kernels plain();
#ifdef LIBM00NNY_X86
Kernels avx2();
Kernels avx512();
#endif

} // namespace flowfield
#endif // FLOWFIELD_LANES_H
