#ifndef FLOWFIELD_CELLS_H
#define FLOWFIELD_CELLS_H

#include "state.h"

namespace flowfield {

/*
The gas without a grid, and without a pressure. It is a number of cells, and every cell is the same amount m of it: a Gaussian of the place and of the velocity,

    middle x, u        variance  | S   C     |      S: how it lies;  C / S: how its velocity changes across it;
                                 | C^T Theta |      Theta: how its velocities are spread. That is its heat, and nothing else is.

They lie beside each other over edges, in space over faces: a net. A step is on that net (across.inl). The parts go with the fluid, and of all ways for the edges between them to go it is the one by which
as much comes into every cell as goes out: one equation on the net. What of the velocities of two cells goes over the edge between them all the same, either way, they give each other, of each moment

    rho < (v.n - w) v_I > ,        w: how fast the edge goes along its normal n,

so what is kept is kept by itself. Of the momentum that is rho Theta.n: it is what presses, and there is no term for it. A wall turns round what runs into it, the way that it came, so what is still stays still;
what it takes by that is the force on it. An open side lets out what goes out, and lets in what comes from outside, where the same goes on without end.

With `order` 3 or 4 a cell has the cumulants after the variance too, and more moments go over the edges.

`dealt`: the way before that, of order 2. The cells fly, each as a few polygons or bodies that stay such, a wall throws back what has flown into it, and what there is then is cut up and dealt out anew in parts of
the same amount: of all ways to do that by the one that loses the least of where it is and of how fast it is (common.inl, plane.inl, space.inl). That is done too in a step in which a wall comes over a cell.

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
    Cells(const Law& law, int inner, int threads, const std::string& device = "cpu", bool single = false, bool dealt = false);      // device: "opencl", "cuda": on a card, what of it is for every cell and edge by itself (net_card.h; dealt: cells_card.h)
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
