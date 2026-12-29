#include "grains.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace flowfield {

namespace {

/* act(where on the grid, weight) for the places round one */
template <typename F>
void round_place(const double* place, int dimensions, int grid, double side, F&& act)
{
    long at[3][3] = {{0}, {0}, {0}};
    double weight[3][3];
    int reach[3] = {1, 1, 1};
    for (int k = 0; k < dimensions; k++)
    {
        const double x = place[k] / side * grid;
        const double middle = std::floor(x + 0.5), off = x - middle;
        const double w[3] = {0.5 * (0.5 - off) * (0.5 - off), 0.75 - off * off, 0.5 * (0.5 + off) * (0.5 + off)};
        for (int i = 0; i < 3; i++)
        {
            const long j = static_cast<long>(middle) + i - 1;
            at[k][i] = ((j % grid) + grid) % grid;
            weight[k][i] = w[i];
        }
        reach[k] = 3;
    }
    for (int i = 0; i < reach[0]; i++)
        for (int j = 0; j < reach[1]; j++)
        {
            const double w = weight[0][i] * (dimensions > 1 ? weight[1][j] : 1);
            const long row = dimensions > 1 ? at[0][i] * grid + at[1][j] : at[0][i];
            if (dimensions < 3) { act(row, w); continue; }
            for (int k = 0; k < 3; k++) act(row * grid + at[2][k], w * weight[2][k]);
        }
}

long cells(int dimensions, int grid)
{
    long all = 1;
    for (int k = 0; k < dimensions; k++) all *= grid;
    return all;
}

} // namespace

void gather(const double* fields, int count, int dimensions, int grid, double side, const double* places, long many, double* out)
{
    const long all = cells(dimensions, grid);
    std::fill(out, out + count * many, 0.0);
    for (long n = 0; n < many; n++)
        round_place(places + n * dimensions, dimensions, grid, side, [&](long at, double w) { for (int c = 0; c < count; c++) out[c * many + n] += w * fields[c * all + at]; });
}

void spread(const double* values, int count, int dimensions, int grid, double side, const double* places, long many, double* out)
{
    const long all = cells(dimensions, grid);
    for (long n = 0; n < many; n++)
        round_place(places + n * dimensions, dimensions, grid, side, [&](long at, double w) { for (int c = 0; c < count; c++) out[c * all + at] += w * values[c * many + n]; });
}

long apart(const double* beads, const int* owner, const double* radius, const double* share, long many, int dimensions, double side, double* move)
{
    std::fill(move, move + many * dimensions, 0.0);
    if (many < 2) return 0;
    const double widest = *std::max_element(radius, radius + many);
    const int boxes = std::clamp(static_cast<int>(side / (2.000001 * widest)), 1, dimensions == 3 ? 128 : 1024);
    const auto box_of = [&](const double* p, int* b) { for (int k = 0; k < 3; k++) b[k] = k < dimensions ? std::clamp(static_cast<int>(p[k] / side * boxes), 0, boxes - 1) : 0; };
    const int deep = dimensions == 3 ? boxes : 1;
    std::vector<int> first(static_cast<std::size_t>(boxes) * boxes * deep, -1), next(many, -1), pushes(many, 0);
    const auto number = [&](int i, int j, int k) { return (static_cast<std::size_t>(i) * boxes + j) * deep + k; };
    for (long n = 0; n < many; n++)
    {
        int b[3];
        box_of(beads + n * dimensions, b);
        int& head = first[number(b[0], b[1], b[2])];
        next[n] = head;
        head = static_cast<int>(n);
    }
    long pairs = 0;
    const int near = boxes < 3 ? 0 : 1;         // with so few boxes all of them are gone through once
    const auto meet = [&](long a, long c)
    {
        if (owner[a] == owner[c]) return;
        double d[3] = {0, 0, 0}, far = 0;
        for (int k = 0; k < dimensions; k++)
        {
            d[k] = beads[a * dimensions + k] - beads[c * dimensions + k];
            d[k] -= side * std::round(d[k] / side);
            far += d[k] * d[k];
        }
        const double touch = radius[a] + radius[c];
        if (far >= touch * touch) return;
        far = std::sqrt(far);
        if (far < 1e-12) { d[0] = 1e-12; far = 1e-12; }
        const double much = (touch - far) / far, whole = share[a] + share[c];
        for (int k = 0; k < dimensions; k++)
        {
            move[a * dimensions + k] += much * d[k] * (whole > 0 ? share[a] / whole : 0.5);
            move[c * dimensions + k] -= much * d[k] * (whole > 0 ? share[c] / whole : 0.5);
        }
        pushes[a]++;
        pushes[c]++;
        pairs++;
    };
    for (long a = 0; a < many; a++)
    {
        int b[3];
        box_of(beads + a * dimensions, b);
        if (!near) { for (long c = a + 1; c < many; c++) meet(a, c); continue; }
        for (int i = -1; i <= 1; i++)
            for (int j = -1; j <= 1; j++)
                for (int k = deep > 1 ? -1 : 0; k <= (deep > 1 ? 1 : 0); k++)
                    for (int c = first[number((b[0] + i + boxes) % boxes, (b[1] + j + boxes) % boxes, (b[2] + k + deep) % deep)]; c >= 0; c = next[c])
                        if (c > a) meet(a, c);
    }
    for (long n = 0; n < many; n++)
        if (pushes[n] > 1) for (int k = 0; k < dimensions; k++) move[n * dimensions + k] /= pushes[n];
    return pairs;
}

} // namespace flowfield
