#ifndef FLOWFIELD_DIAGONALS_H
#define FLOWFIELD_DIAGONALS_H

#include <cmath>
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

} // namespace flowfield
#endif // FLOWFIELD_DIAGONALS_H
