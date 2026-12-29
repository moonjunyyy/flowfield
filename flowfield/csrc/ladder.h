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
    std::vector<Parting> partings, pairs;                               // all of them; of the fourth cumulant into two pairs

    Ladder(int dimensions, int order);
    int field(std::vector<int> which) const;                            // of these directions, in any order
};

} // namespace flowfield
#endif // FLOWFIELD_LADDER_H
