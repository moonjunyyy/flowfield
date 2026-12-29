#ifndef FLOWFIELD_GRAINS_H
#define FLOWFIELD_GRAINS_H

/* What grains and the fields of a periodic box have to tell each other. A place is d numbers, 0 .. side; a field is [grid]^d numbers, the
   last axis next to each other. Both ways a place reaches the three grid places nearest to it along each axis, by the quadratic spline. */
namespace flowfield {

/* fields [count][grid]^d at the places [many][d] -> out [count][many] */
void gather(const double* fields, int count, int dimensions, int grid, double side, const double* places, long many, double* out);

/* values [count][many] of the places, added to out [count][grid]^d: the sum over the grid is the sum of the values */
void spread(const double* values, int count, int dimensions, int grid, double side, const double* places, long many, double* out);

/* Beads that overlap are pushed apart by half of it each. beads [many][d], of which each grain has some in a row: owner[i], and radius[i]; share[i]:
   how far a grain gives way against the others. move [many][d]: what each bead is to be moved by, the mean of its pushes.
   Beads of one grain do not touch. Returns how many pairs overlapped. */
long apart(const double* beads, const int* owner, const double* radius, const double* share, long many, int dimensions, double side, double* move);

} // namespace flowfield
#endif // FLOWFIELD_GRAINS_H
