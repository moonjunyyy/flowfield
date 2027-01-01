#ifndef FLOWFIELD_CELLS_CARD_H
#define FLOWFIELD_CELLS_CARD_H

#include "device/on_card.h"

#include <array>
#include <vector>

namespace flowfield {

using m00nny::device::OnCard;

extern const char* const CELLS_KERNELS;

/*
What takes the cells the most time, on a card (cells_card.cpp): whose part of the box is where (divide), and what every part gets of the gas under way (deal). On the processor
every piece of the gas looks for the parts that it lies in, here every part for the pieces, so that no two threads write to the same place.

A place is told by the bin that it is in and where in that, so that 32 bits are enough for what lies between two of them.
*/
struct CellsCard : OnCard
{
    static constexpr int SLOTS = 48, FLAT = 15, SOLID = 34;         // those beside a part; the numbers of a piece in the plane, in space
    using Vector = std::array<double, 3>;

    /* A piece of the gas: its middle, how far it goes from that, and what is told of it about its middle (FLAT, SOLID: see the kernels). */
    struct Piece { Vector middle; double far = 0; double tells[SOLID]; int from = 0, count = 0, round = 0, faces = 0; bool there = false; };

    const int d, got;
    long cells = 0, pieces = 0;
    int along = 0;
    double side, tolerance;                     // the box; what 32 bits cannot tell from nothing, as a share of it
    std::array<bool, 3> ends = {false, false, false};
    std::vector<std::int32_t> who, few;
    std::vector<double> plane, areas, fars;

    CellsCard(const std::string& device, bool single, int dimensions, int got, double side);
    void sites(const std::vector<Vector>& site, const std::vector<int>& order, const std::vector<long>& bins, int along, const std::array<bool, 3>& ends);
    // corners: of all of them; round: of the faces of bodies (solid.h's Pool)
    void gas(const std::vector<Piece>& all, const std::vector<double>& corners, const std::vector<short>& round);
    // low, high: of the box, on the axes where it ends
    void divide(const std::vector<double>& lift, const std::vector<Vector>& leans, const std::array<double, 9>& metric, double reach, double wide, const double* low, const double* high);
    void deal(std::vector<double>& out, std::vector<double>& edge);

private:
    std::vector<std::int32_t> bin_in(const std::vector<Vector>& at, std::vector<double>& rest) const;
    double farthest = 0;
};

} // namespace flowfield
#endif // FLOWFIELD_CELLS_CARD_H
