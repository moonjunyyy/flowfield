#ifndef FLOWFIELD_CELLS_H
#define FLOWFIELD_CELLS_H

#include "state.h"

namespace flowfield {

/*
The gas without a grid, and without a pressure. It is a number of cells, and every cell is the same amount m of it: a Gaussian of the place and of the velocity,

    middle x, u        variance  | S   C     |      S: how wide it lies;  C / S: how its velocity changes across it;
                                 | C^T Theta |      Theta: how its velocities are spread. That is its heat, and nothing else is.

What the fluid is at a place is the sum of the Gaussians there: the density, the mean of the velocities, and their variance.

A step is two things.

  They fly. Every velocity goes straight on: x + t u, S + t (C + C^T) + t^2 Theta, C + t Theta, exactly. A cell that is warm gets wide.

  They are fitted anew. What there is then is told again by as many cells of the same amount: each piece w_q of it goes to the cells that explain it,

      w_qk = a_q b_k G_k(x_q),     sum over k = w_q,     sum over q = m ,

  so nothing is lost and every cell has its amount, no more and no less: b_k is what that takes. A cell then is the mean and the variance of what it has got,

      u_k = mean of v,    Theta_k = mean of (v - u_k)(v - u_k)^T + Theta of the pieces .

  Pieces of unlike velocities in one cell are heat. Cells that lie close and fly apart hand on their velocity to those that have the room: that every one
  has to keep its amount is what presses. There is no term for it.

What is fitted at rest and has not changed must not change by it, so what a fit alone does to the cells before they fly is taken off again, but for a small
share (`FIRM`) of it, by which they stay near what they should be.

A cell before a wall is there behind it too, as the wall shows it: what the image gets of a piece is the cell's own, at the mirrored place and with the
velocity turned round about the wall's. So a cell at a wall is asked for its amount from both sides, as any other. What a wall takes by the turning is the
force on it.

An open side draws what comes near it to what is outside: its velocity, its heat, and its density, for which whole cells come and go. A cell that goes out there is gone.

The numbers of a lattice (`law.grid` places a side) are only how it begins and how it is looked at.
*/
struct CellsMeasure : Measure
{
    double least_density = 1e300, most_density = 0, mach = 0, held_back = 0;
    double kept[4] = {};                                    // the means over the box of the amount and the momentum
    double uneven = 0;                                      // the most that a cell's amount was off in the last fit, before the next takes it up
};

class Cells
{
public:
    Cells(const Law& law, int inner, int threads);
    ~Cells();
    // solid: [bodies][grid * fine]..: 1 where each is, or null; the places of a body are those at its pose at the beginning
    void walls(const double* solid, int bodies, int fine);
    // where each body is now, against that: the middle about which it turned and where that is now [d] each, the angle; and v [d], turning, how its
    // surface slides besides [d], heat (not a number: none)
    void bodies(const double* poses);
    void set(const double* density, const double* u, const double* theta);
    void get(double* density, double* u, double* gradient, double* theta);
    void hold(const double* rate, const double* velocity, const double* heat, const double* density);     // of what the fluid passes; density: where it is open
    // in the plane, what is open of the sides of the box, 10 numbers each: axis, whether it is the high side, where that is, from where to where along it,
    // v [2], heat and density outside, whether as much comes in as goes out instead of what that density sends
    void sides(const double* what, int count);
    void ends(int axes);                                    // bit a: what goes out of the box on that axis is gone
    void carry(const Cells& from);
    void kick(const double* momentum);
    void step(double dt, int count);
    double longest_step();
    CellsMeasure measure();
    void push(double* out);
    long many() const;
    int standing() const;                                   // how many bodies
    void places(double* middle, double* variance) const;    // [each][d], [each][pairs]
    void parts(std::vector<double>& edges, std::vector<double>& rooms);     // lines round the parts, x0 y0 x1 y1 each (in the plane); how large they are
    int turns = 0;
    const State state;
    const Law& law;
    const int inner, pairs;

private:
    struct Parts;
    void cut(double time);
    void held(double time);
    void exchange(double time);
    void drive(double time);
    std::unique_ptr<Parts> own;
};

} // namespace flowfield
#endif // FLOWFIELD_CELLS_H
