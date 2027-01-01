#ifndef FLOWFIELD_DIAGONALS_H
#define FLOWFIELD_DIAGONALS_H

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace flowfield {

/* The function `f` of a symmetric matrix of three diagonals, times the first unit vector (Jacobi's and QL's way). */
template <typename F>
std::vector<double> of_diagonals(std::vector<double> diagonal, std::vector<double> beside, F&& f)
{
    const int m = static_cast<int>(diagonal.size());
    std::vector<double> turn(static_cast<std::size_t>(m) * m, 0.0);
    for (int i = 0; i < m; i++) turn[i * m + i] = 1;
    beside.resize(m, 0.0), beside[m - 1] = 0;
    for (int l = 0; l < m; l++)
        for (int tries = 0; tries < 60; tries++)
        {
            int e = l;
            while (e < m - 1 && std::abs(beside[e]) > 1e-17 * (std::abs(diagonal[e]) + std::abs(diagonal[e + 1]))) e++;
            if (e == l) break;
            double g = (diagonal[l + 1] - diagonal[l]) / (2 * beside[l]), r = std::hypot(g, 1.0);
            g = diagonal[e] - diagonal[l] + beside[l] / (g + std::copysign(r, g));
            double s = 1, c = 1, moved = 0;
            int i = e - 1;
            for (; i >= l; i--)
            {
                double b = c * beside[i];
                const double x = s * beside[i];
                beside[i + 1] = r = std::hypot(x, g);
                if (r == 0) { diagonal[i + 1] -= moved, beside[e] = 0; break; }
                s = x / r, c = g / r, g = diagonal[i + 1] - moved;
                r = (diagonal[i] - g) * s + 2 * c * b, moved = s * r;
                diagonal[i + 1] = g + moved, g = c * r - b;
                for (int k = 0; k < m; k++)
                {
                    const double high = turn[k * m + i + 1], low = turn[k * m + i];
                    turn[k * m + i + 1] = s * low + c * high, turn[k * m + i] = c * low - s * high;
                }
            }
            if (r == 0 && i >= l) continue;
            diagonal[l] -= moved, beside[l] = g, beside[e] = 0;
        }
    std::vector<double> out(m, 0.0);
    for (int i = 0; i < m; i++)
        for (int k = 0; k < m; k++) out[k] += turn[k * m + i] * f(diagonal[i]) * turn[i];
    return out;
}

constexpr int MOST_DIRECTIONS = 150;

/* f(B) v for a symmetric B that is never below 0, by Lanczos' way: the weights of the directions it made, which are V: numbers here, or on a card.
direction(i): room for the i-th, the first is v, of the length 1; apply(in, out): B; product(a, b); lessen(next, now, along, before, back): next -= along now +
back before (null: none); grow(next, by); close: how near; turns: the most that were needed. */
template <typename V, typename Direction, typename Apply, typename Product, typename Lessen, typename Grow, typename F>
std::vector<double> through(Direction&& direction, Apply&& apply, Product&& product, Lessen&& lessen, Grow&& grow, F&& f, double close, int& turns)
{
    std::vector<double> diagonal, beside, weight;
    for (int j = 0;; j++)
    {
        if (j == MOST_DIRECTIONS) throw std::runtime_error("D could not be taken: Theta is no variance any more, or the grid is too fine for it");
        turns = std::max(turns, j + 1);
        const V next = direction(j + 1), now = direction(j), before = j ? direction(j - 1) : nullptr;
        apply(now, next);
        const double along = product(now, next);
        lessen(next, now, along, before, j ? beside.back() : 0);
        diagonal.push_back(along);
        const std::vector<double> better = of_diagonals(diagonal, beside, f);
        double change = 0;
        for (int i = 0; i <= j; i++) change += std::pow(better[i] - (i < static_cast<int>(weight.size()) ? weight[i] : 0), 2);
        weight = better;
        const double left = std::sqrt(product(next, next));
        if (change <= close * close || left <= 1e-13 * std::abs(along)) return weight;
        beside.push_back(left);
        grow(next, 1 / left);
    }
}

/* The same of numbers here; each(act): act(from, to) over runs of the places. */
template <typename Direction, typename Apply, typename Product, typename Each, typename F>
std::vector<double> through(Direction&& direction, Apply&& apply, Product&& product, Each&& each, F&& f, double close, int& turns)
{
    return through<double*>(direction, apply, product,
        [&](double* next, const double* now, double along, const double* before, double back)
        {
            each([&](long from, long to)
            {
#pragma GCC ivdep
                for (long q = from; q < to; q++) next[q] -= along * now[q] + (before ? back * before[q] : 0);
            });
        },
        [&](double* next, double by) { each([&](long from, long to) { for (long q = from; q < to; q++) next[q] *= by; }); }, f, close, turns);
}

} // namespace flowfield
#endif // FLOWFIELD_DIAGONALS_H
