#ifndef FLOWFIELD_CELLS_H
#define FLOWFIELD_CELLS_H

#include "state.h"

namespace flowfield {

/*
The gas without a grid, and without a pressure. It is a number of cells, and every cell is the same amount m of it: a Gaussian of the place and of the velocity,

    middle x, u        variance  | S   C     |      S: how it lies;  C / S: how its velocity changes across it;
                                 | C^T Theta |      Theta: how its velocities are spread. That is its heat, and nothing else is.

A step is three things.

  They fly. What a cell has lies in its part of the room, an even polygon or body with flat faces (plane.inl, space.inl), and goes straight on with each of a few velocities that
  have its mean and its variance: polygons stay polygons.

  A wall throws back what has flown into it, the way that it came: as much of each velocity goes in as the opposite one has left, so what is still stays still. What a wall takes by
  the turning is the force on it. An open side lets out what flies out, and lets in what flies in from outside, where the same goes on without end.

  What there is then is dealt out anew in parts of the same amount m, and of all ways to do that it is the one that loses the least of where it is and of how fast it is
  (common.inl). A cell then is the mean and the variance of what it has got:

      u_k = mean of v,    Theta_k = mean of (v - u_k)(v - u_k)^T .

  Pieces of unlike velocities in one cell are heat. That every one has to have its amount, no more and no less, is what presses. There is no term for it.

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
    Cells(const Law& law, int inner, int threads, const std::string& device = "cpu", bool single = false);      // device: "opencl", "cuda": the gas is dealt out on a card (cells_card.h)
    ~Cells();
    // solid: [bodies][grid * fine]..: 1 where each is, or null; the places of a body are those at its pose at the beginning
    void walls(const double* solid, int bodies, int fine);
    // where each body is now, against that: the middle about which it turned and where that is now [d] each, the angle; and v [d], turning, how its
    // surface slides besides [d], heat (not a number: none)
    void bodies(const double* poses);
    void set(const double* density, const double* u, const double* theta);
    void get(double* density, double* u, double* gradient, double* theta);
    void hold(const double* rate, const double* velocity, const double* heat, const double* density);     // of what the fluid passes; density: where it is open
    // what is open of the sides of the box, 11 numbers each: axis, whether it is the high side, where that is, from where to where along the first other axis,
    // v [3], heat and density outside, whether as much comes in as goes out instead of what that density sends
    void sides(const double* what, int count);
    void lean(bool how);                                    // whether they are dealt out by the velocity as well as by the place
    void carry(const Cells& from);
    void kick(const double* momentum);
    void step(double dt, int count);
    double longest_step();
    CellsMeasure measure();
    void push(double* out);
    long many() const;
    int standing() const;                                   // how many bodies
    void places(double* middle, double* variance) const;    // [each][d], [each][pairs]
    void parts(std::vector<double>& edges, std::vector<double>& rooms);     // lines round the parts, x0 y0 x1 y1 each (in space: where the plane in the middle cuts them); how large they are
    int turns = 0;
    const State state;
    const Law& law;
    const int inner, pairs;

private:
    struct Parts;
    void cut(double time);
    void held(double time);
    void drive(double time);
    std::unique_ptr<Parts> own;
};

} // namespace flowfield
#endif // FLOWFIELD_CELLS_H
