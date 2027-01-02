#ifndef FLOWFIELD_NET_CARD_H
#define FLOWFIELD_NET_CARD_H

#include "device/on_card.h"
#include "state.h"

#include <array>
#include <vector>

namespace flowfield {

extern const char* const NET_KERNELS;

/*
What a step over the net of the cells (across.inl) does for every cell and every edge by itself, on a card (net_card.cpp): which part of the box is whose, how the fluid changes across every part,
what goes over every edge, and what of that is each cell's. What ties all of them together, the one equation on the net, and the cells beside what is solid stay on the processor.
*/
struct NetCard : m00nny::device::OnCard
{
    static constexpr int SLOTS = 48, TELLS = 14, WHOLE = 11, LINE = 16, WALL = 7;
    using Vector = std::array<double, 3>;

    const int d, values;
    const double side, tolerance;               // the box; what its numbers cannot tell from nothing, as a share of it
    std::vector<std::int32_t> few, who;
    std::vector<double> tells, whole;           // of every edge: the plane [3], where it is, how large, its middle [3], its variance [6]; of every part: how large, its middle [3], its variance [6], how far it goes

    NetCard(const State& state, const std::string& device, bool single, double side);
    void sites(const std::vector<Vector>& site, const std::vector<int>& order, const std::vector<long>& bins, int along, const std::array<bool, 3>& ends);
    void divide(const std::vector<double>& lift, const std::vector<Vector>& leans, const std::array<double, 9>& metric, double reach, double wide, const double* low, const double* high);

    // the net as it is: the edges [LINE] with the cell on each side; of every cell where its own begin, who is beyond each and which it is (+1, below 0 from the other side), how much of the
    // difference is a slope [d]; the roots of its variance [d][3]; where its walls begin
    void net(const std::vector<std::int32_t>& ends, const std::vector<double>& lines, const std::vector<std::int32_t>& from, const std::vector<std::int32_t>& beyond, const std::vector<std::int32_t>& line,
             const std::vector<double>& by, const std::vector<double>& roots, const std::vector<std::int32_t>& walls);
    void read(std::vector<double>& prime, std::vector<double>& slopes, const std::vector<double>& walls, bool plain, bool back);        // walls: [WALL] each: how much of it is a slope [3], v [3], heat
    void give(double time, double amount, double calm, const std::vector<double>& way, const std::vector<double>& turns, std::vector<double>& mass, std::vector<double>& mean);     // of the amount alone
    void gather(const std::vector<double>* more, std::vector<double>& out);     // more: so much farther every edge goes than `way`

private:
    long cells = 0, edges = 0;
    int along = 0;
    std::array<bool, 3> open = {false, false, false};
};

} // namespace flowfield
#endif // FLOWFIELD_NET_CARD_H
