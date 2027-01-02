#ifndef FLOWFIELD_LADDER_H
#define FLOWFIELD_LADDER_H

#include <vector>

namespace flowfield {

/*
The cumulants of the velocities at a place, up to an order: the mean u, the variance Theta, the third (the flow of heat) and
the fourth. Free flight ties them (the density being the same everywhere): for the directions I of a cumulant

    d/dt k_I = - sum_l d_l k_(I l) - sum over the ways to part I into A and B, B not empty, of sum_l k_(A l) d_l k_B .

A cumulant beyond the last one kept is not there; D stands for it (flow.h). What brings the velocities to a given spread G at a
rate r (a collision, a wall) does to them, with E = G's cumulants less those there are,

    d/dt k_I = r sum over the ways to part I into any number of parts of the product of E of each part .
*/
struct Ladder
{
    struct Term { int to, a, b; double share; };                        // to += share a b
    struct Parting { int to; std::vector<int> parts; };                 // to += the product of E of these fields

    int dimensions, order, fields = 0;
    std::vector<int> first;                                             // field of each order's first cumulant: first[1] = 0
    std::vector<std::vector<int>> directions;                           // of each field
    std::vector<std::vector<int>> above;                                // of each field: the field k_(I l) for each l, -1 beyond the last
    std::vector<Term> terms;                                            // of the second sum; a field is a, its slope along l is fields + a * dimensions + l
    std::vector<Parting> partings, pairs, halves;                       // all of them; of the fourth cumulant into two pairs; into two, each way once

    Ladder(int dimensions, int order);
    int field(std::vector<int> which) const;                            // of these directions, in any order
};

/*
The moments m_I = the mean of the product of the velocities along I, from the cumulants: for any direction n,

    m_(n R) = sum over the parts B of R of k_(n B) m_(R less B),        m of nothing = 1 .

They are what a gas carries (gas.h): the flux of m_I along n is m_(I n), where the cumulant beyond the last kept is not there.
*/
struct Moments
{
    struct Term { int to, cumulant, moment; double share; };            // to += share k m; moment -1: 1
    std::vector<Term> up;                                               // m_f = k_f + these, in this order; so k_f = m_f - these
    std::vector<Term> over[3];                                          // of m_(f n)
    explicit Moments(const Ladder& ladder);
};

} // namespace flowfield
#endif // FLOWFIELD_LADDER_H
