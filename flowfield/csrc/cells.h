#ifndef FLOWFIELD_CELLS_H
#define FLOWFIELD_CELLS_H

#include "state.h"

namespace flowfield {

/*
The gas of gas.h without a grid. The fluid is a number of Gaussian cells that stays the same. A cell is a Gaussian of the place and of the
velocity: an amount m, its middle x and width s, the mean velocity u and how it changes with the place, the spread Theta (and what is after it).

A place belongs to the cells in the measure in which each explains it,

    share_i(x) = G(x - x_i, s_i) / sum of all G ,

and what the fluid is there is what they say, by their shares. With a share as the weight, what a cell keeps changes by what goes over to each other,

    d/dt (m, m u, m (u u + Theta))_i = - sum_j flux_ij . A_ij ,        A_ij = - A_ji = the integral of (share_i grad share_j - share_j grad share_i) :

A_ij is what two Gaussians that lie over each other have of a face. A cell goes with its velocity, so of the amount nothing goes over: each keeps its own,
and presses on the others with rho Theta, rho being m over the room it has among them. That is all the pressure there is.

After every step the cells are laid anew, their number the same: each goes a little to where they explain the fluid best (evenly about each other), and
its width follows the room that it has. What is explained by another cell afterwards goes over to it, and out of the first: nothing is lost.

What stands in the box is filled with cells too, which move with it and hold no fluid. They let nothing through, and take what presses and rubs on them.

The numbers of a lattice (`law.grid` places a side) are only how it begins and how it is looked at.
*/
struct CellsMeasure : Measure
{
    double least_density = 1e300, most_density = 0, mach = 0, held_back = 0;
    double kept[4] = {};                                    // the means over the box of the amount and the momentum
    double passed = 0;                                      // the part of the amount that laying the cells anew has passed on, in a unit of time
};

class Cells
{
public:
    Cells(const Law& law, int inner, int threads);
    ~Cells();
    // solid: [grid * fine]..: 1 where it is, or null. Lays the cells; what they held is gone
    void arrange(const double* solid, int fine);
    void set(const double* density, const double* u, const double* theta);
    void get(double* density, double* u, double* gradient, double* theta);
    void hold(const double* rate, const double* velocity, const double* heat, const double* density);       // as of a Gas, of what lets the fluid through
    void bodies(const double* velocity, const double* spin, const double* heat);    // of the cells of what is solid: [each][dimensions], [each][3], [each]
    void carry(const Cells& from);
    void kick(const double* momentum);
    void step(double dt, int count);
    double longest_step();
    CellsMeasure measure();
    void push(double* out);
    long fluid() const, solid() const;                      // how many cells
    void places(double* fluid, double* width, double* solid) const;     // [each][dimensions], [each], [each][dimensions]
    int turns = 0;
    const State state;
    const Law& law;
    const int inner, pairs, values;

private:
    struct Parts;
    void near();                                            // who is near whom
    void shares();                                          // rooms, slopes and faces
    void slopes();
    void rates();
    void held(double time);
    void cut(double time);
    void drive(double time);
    void carried(double time);
    void widths();
    std::unique_ptr<Parts> own;
};

} // namespace flowfield
#endif // FLOWFIELD_CELLS_H
