#include "cells.h"
#include "diagonals.h"
#include "polygon.h"

#include <array>
#include <numeric>
#include <stdexcept>

namespace flowfield {
namespace {

using m00nny::device::Crew;

constexpr double SIDE = 6.283185307179586476925;
constexpr double WIDTH = 0.55;                  // of the Gaussian by which a cell explains a place, in the side of the room it has
constexpr double REACH = 3.5;                   // widths, beyond which it says nothing
constexpr double FIRM = 0.15;                   // how much of what a fit does to what is at rest stays
constexpr double LAID = 2;                    // how fast their middles go to where they lie evenly, in the speed of the heat
constexpr double FLIGHT = 0.2;                  // of a cell, that its velocities take it in a step
constexpr double EXACT = 3e-4;                  // to what part of its amount a cell is fitted; what is left the next fit takes up
constexpr int DEEP = 6;                         // sides of a cell from the surface of a wall, as far as it is looked for

using Vector = std::array<double, 3>;
using Matrix = std::array<double, 9>;           // [a][b] at a * 3 + b

inline double nearest(double x) { return x - SIDE * std::nearbyint(x / SIDE); }
inline double wrapped(double x) { return x - SIDE * std::floor(x / SIDE); }

double determinant(int d, const Matrix& m)
{
    if (d == 2) return m[0] * m[4] - m[1] * m[3];
    return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
}

Matrix inverse(int d, const Matrix& m)          // of one that is symmetric
{
    const double one = 1 / determinant(d, m);
    if (d == 2) return {m[4] * one, -m[1] * one, 0, -m[1] * one, m[0] * one, 0, 0, 0, 0};
    const double a = (m[4] * m[8] - m[5] * m[5]) * one, b = (m[2] * m[5] - m[1] * m[8]) * one, c = (m[1] * m[5] - m[2] * m[4]) * one, e = (m[1] * m[2] - m[0] * m[5]) * one;
    return {a, b, c, b, (m[0] * m[8] - m[2] * m[2]) * one, e, c, e, (m[0] * m[4] - m[1] * m[1]) * one};
}

bool above(int d, const Matrix& m, double least)        // whether it is a variance, and none of its directions is below so much of their mean
{
    double mean = 0;
    for (int a = 0; a < d; a++) mean += m[a * 4] / d;
    if (!(mean > 0)) return false;
    Matrix less = m;
    for (int a = 0; a < d; a++) less[a * 4] -= least * mean;
    return less[0] > 0 && less[0] * less[4] - less[1] * less[3] > 0 && (d == 2 || determinant(3, less) > 0);
}

Matrix root(int d, const Matrix& m)             // L of L L^T
{
    Matrix l{};
    for (int a = 0; a < d; a++)
        for (int b = 0; b <= a; b++)
        {
            double sum = m[a * 3 + b];
            for (int c = 0; c < b; c++) sum -= l[a * 3 + c] * l[b * 3 + c];
            l[a * 3 + b] = a == b ? std::sqrt(std::max(sum, 1e-300)) : sum / l[b * 3 + b];
        }
    return l;
}

struct Piece { Vector at; double weight; };     // where the pieces of a Gaussian of the variance 1 are: they have its moments up to the fifth

std::vector<Piece> pieces_of(int d)
{
    std::vector<Piece> all;
    if (d == 2)
        for (int a = -1; a <= 1; a++)
            for (int b = -1; b <= 1; b++) all.push_back({{std::sqrt(3.0) * a, std::sqrt(3.0) * b, 0}, (a ? 1.0 / 6 : 2.0 / 3) * (b ? 1.0 / 6 : 2.0 / 3)});
    else
    {
        all.push_back({{0, 0, 0}, 0.375});
        for (int a = 0; a < 3; a++)
            for (const double s : {-2.0, 2.0}) { Piece one{{0, 0, 0}, 1.0 / 16}; one.at[a] = s; all.push_back(one); }
        for (int c = 0; c < 8; c++) all.push_back({{c & 1 ? M_SQRT2 : -M_SQRT2, c & 2 ? M_SQRT2 : -M_SQRT2, c & 4 ? M_SQRT2 : -M_SQRT2}, 1.0 / 32});
    }
    return all;
}

} // namespace

struct Cells::Parts
{
    struct Cell
    {
        Vector x, u;
        Matrix S, C, T;                         // T: Theta about the slope of the velocity, so Theta = T + C^T S^-1 C
        double within;                          // the heat of what turns in a molecule
    };
    struct Told                                 // of a cell, about a middle that is given: the means of the way from it, of v, and of their products
    {
        Vector way, v;
        Matrix ways, across, vs;
        double within;
    };
    struct Body
    {
        std::vector<float> depth;               // sides of a cell; below 0 outside
        Vector about{}, now{}, v{}, slides{};
        double angle = 0, spin = 0, heat = std::nan("");
    };

    const State& state;
    const int n, d, inner;
    const double even;                          // the side of a cell where all have the same room
    const std::vector<Piece> pieces;
    Crew crew;
    long N = 0;
    double amount = 0;                          // of every cell
    std::vector<Cell> cells;
    std::vector<double> room, share;            // share: log b of the last fit
    std::vector<Body> bodies;
    int fine = 1;
    std::vector<int> bin, order;
    std::vector<long> bins;
    int along = 0;
    std::array<std::vector<double>, 3> line_x;  // the places in the order of the bins, and 1 / width^2
    std::vector<double> line_w;
    std::vector<Vector> pushed;
    std::vector<double> pull, velocity, given, dense;       // of hold(), on the lattice
    bool holds = false, open = false;
    std::array<bool, 3> ends = {false, false, false};       // the axes on which the box does not go on at the other side
    std::vector<char> over;                     // [cells]: whether it has gone out there
    double owed = 0;                            // cells, that are to come or, below 0, to go
    double uneven = 0;
    std::vector<std::vector<double>> directions;
    // the pieces of a fit, cells after each other, and to whom they may go
    std::vector<Vector> piece_x, piece_v;
    std::vector<Matrix> piece_t;
    std::vector<double> piece_w, scale;
    std::vector<Vector> image_x, image_v;       // of each piece, as the wall shows it
    std::vector<int> wall_of;                   // [cells]: which body, -1 none
    std::vector<long> begin;
    std::vector<std::vector<int>> whom;
    std::vector<std::vector<double>> much;
    std::vector<std::vector<double>> sums;

    Parts(const State& state, int threads)
        : state(state), n(state.law.grid), d(state.d), inner(state.law.newton ? 0 : state.inner), even(SIDE / n), pieces(pieces_of(d)), crew(threads), pushed(crew.size, {0, 0, 0}),
          whom(crew.size), much(crew.size), sums(crew.size)
    {
    }

    template <typename F>
    void runs(long count, F&& act)
    {
        const std::function<void(int)> part = [&](int thread)
        {
            const long from = count * thread / crew.size, to = count * (thread + 1) / crew.size;
            if constexpr (std::is_invocable_v<F, long, long, int>) act(from, to, thread);
            else act(from, to);
        };
        crew.run(part);
    }
    template <typename F>
    void each(long count, F&& act)
    {
        runs(count, [&](long from, long to, int thread)
        {
            for (long i = from; i < to; i++)
                if constexpr (std::is_invocable_v<F, long, int>) act(i, thread);
                else act(i);
        });
    }
    long lattice() const { return d == 2 ? static_cast<long>(n) * n : static_cast<long>(n) * n * n; }

    /* The numbers of a lattice of `places` a side about a place, a line between them: act(index, weight). */
    template <typename F>
    void about(const Vector& at, int places, F&& act) const
    {
        int from[3];
        double part[3];
        for (int a = 0; a < d; a++) { const double t = wrapped(at[a]) / SIDE * places; from[a] = static_cast<int>(t), part[a] = t - from[a]; }
        for (int corner = 0; corner < 1 << d; corner++)
        {
            long q = 0;
            double w = 1;
            for (int a = 0; a < d; a++) { const int up = corner >> a & 1; q = q * places + (from[a] + up) % places, w *= up ? part[a] : 1 - part[a]; }
            act(q, w);
        }
    }
    double line(const double* field, const Vector& at) const { double sum = 0; about(at, n, [&](long q, double w) { sum += w * field[q]; }); return sum; }
    double cubic(const double* field, const Vector& at) const
    {
        int from[3] = {0, 0, 0};
        double w[3][4] = {{1}, {1}, {1}};
        for (int a = 0; a < d; a++)
        {
            const double p = wrapped(at[a]) / even, t = p - std::floor(p);
            from[a] = static_cast<int>(std::floor(p)) - 1;
            w[a][0] = -t * (t - 1) * (t - 2) / 6, w[a][1] = (t + 1) * (t - 1) * (t - 2) / 2, w[a][2] = -(t + 1) * t * (t - 2) / 2, w[a][3] = (t + 1) * t * (t - 1) / 6;
        }
        const auto round = [&](int k) { return static_cast<long>((k % n + n) % n); };
        double sum = 0;
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 4; b++)
            {
                const long two = round(from[0] + a) * n + round(from[1] + b);
                if (d == 2) sum += w[0][a] * w[1][b] * field[two];
                else for (int c = 0; c < 4; c++) sum += w[0][a] * w[1][b] * w[2][c] * field[two * n + round(from[2] + c)];
            }
        return sum;
    }

    // ── who is near ──

    int bin_of(const Vector& at) const
    {
        int b = 0;
        for (int a = 0; a < d; a++) b = b * along + std::min(static_cast<int>(wrapped(at[a]) / SIDE * along), along - 1);
        return b;
    }
    void sort(const std::vector<Vector>& at, double reach)
    {
        for (const Vector& one : at) if (!std::isfinite(one[0] + one[1] + one[2])) throw std::runtime_error("the fluid has no finite velocity any more");
        const long all = static_cast<long>(at.size());
        along = std::max(1, std::min(static_cast<int>(SIDE / reach), d == 2 ? 1024 : 128));
        long count = along;
        for (int a = 1; a < d; a++) count *= along;
        bin.resize(all), order.resize(all), bins.assign(count + 1, 0);
        each(all, [&](long i) { bin[i] = bin_of(at[i]); });
        for (long i = 0; i < all; i++) bins[bin[i] + 1]++;
        for (long b = 0; b < count; b++) bins[b + 1] += bins[b];
        std::vector<long> next(bins.begin(), bins.end() - 1);
        for (long i = 0; i < all; i++) order[next[bin[i]]++] = static_cast<int>(i);
    }
    template <typename F>
    void round_about(const Vector& at, F&& act) const
    {
        int c[3] = {0, 0, 0};
        for (int a = 0; a < d; a++) c[a] = std::min(static_cast<int>(wrapped(at[a]) / SIDE * along), along - 1);
        const int from = along >= 3 ? -1 : 0, to = along >= 3 ? 1 : along - 1;
        const auto round = [&](int k) { return (k + along) % along; };
        for (int a = from; a <= to; a++)
            for (int b = from; b <= to; b++)
                for (int e = d == 3 ? from : 0; e <= (d == 3 ? to : 0); e++)
                {
                    long k = static_cast<long>(along >= 3 ? round(c[0] + a) : a) * along + (along >= 3 ? round(c[1] + b) : b);
                    if (d == 3) k = k * along + (along >= 3 ? round(c[2] + e) : e);
                    for (long s = bins[k]; s < bins[k + 1]; s++) act(order[s]);
                }
    }
    /* The same, of the places of sort() and widths beside them, all at once: those within REACH widths, and how well each explains it. */
    int explained(const Vector& at, std::vector<int>& k_of, std::vector<double>& g_of) const
    {
        constexpr int FINE = 2048;
        constexpr double END = REACH * REACH;
        static const std::vector<double> table = [] { std::vector<double> all(FINE + 2, 0.0); for (int k = 0; k < FINE; k++) all[k] = explains(END * k / FINE, 1); return all; }();
        int c[3] = {0, 0, 0}, found = 0;
        double x[3] = {0, 0, 0}, q[64];
        for (int a = 0; a < d; a++) x[a] = wrapped(at[a]), c[a] = std::min(static_cast<int>(x[a] / SIDE * along), along - 1);
        const auto look = [&](long from, long to, const double* shift)
        {
            for (; from < to; from += 64)
            {
                const int many = static_cast<int>(std::min(to - from, 64L));
                const double *const X = line_x[0].data() + from, *const Y = line_x[1].data() + from, *const Z = line_x[2].data() + from, *const W = line_w.data() + from;
                const double x0 = x[0] - shift[0], x1 = x[1] - shift[1], x2 = x[2] - shift[2];
                if (d == 2) for (int s = 0; s < many; s++) q[s] = ((X[s] - x0) * (X[s] - x0) + (Y[s] - x1) * (Y[s] - x1)) * W[s];
                else for (int s = 0; s < many; s++) q[s] = ((X[s] - x0) * (X[s] - x0) + (Y[s] - x1) * (Y[s] - x1) + (Z[s] - x2) * (Z[s] - x2)) * W[s];
                for (int s = 0; s < many; s++)
                {
                    if (!(q[s] < END)) continue;
                    const double t = q[s] * (FINE / END);
                    const int k = static_cast<int>(t);
                    const double g = table[k] + (t - k) * (table[k + 1] - table[k]);
                    if (g > 0) k_of.push_back(order[from + s]), g_of.push_back(g), found++;
                }
            }
        };
        if (along >= 3)
        {
            int k[3][3] = {};
            double shift[3][3] = {};
            for (int a = 0; a < d; a++) for (int e = 0; e < 3; e++) { const int one = c[a] + e - 1; k[a][e] = (one + along) % along, shift[a][e] = one < 0 ? -SIDE : one >= along ? SIDE : 0; }
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    for (int e = 0; e < (d == 3 ? 3 : 1); e++)
                    {
                        const long bin = d == 3 ? (static_cast<long>(k[0][a]) * along + k[1][b]) * along + k[2][e] : static_cast<long>(k[0][a]) * along + k[1][b];
                        const double by[3] = {shift[0][a], shift[1][b], d == 3 ? shift[2][e] : 0};
                        look(bins[bin], bins[bin + 1], by);
                    }
        }
        else                                    // a box of a few cells: each is seen where it is nearest
            for (std::size_t s = 0; s < order.size(); s++)
            {
                double by[3] = {0, 0, 0};
                for (int a = 0; a < d; a++) by[a] = SIDE * std::nearbyint((x[a] - line_x[a][s]) / SIDE);
                look(static_cast<long>(s), static_cast<long>(s) + 1, by);
            }
        return found;
    }
    void in_line(const std::vector<Vector>& at, const std::vector<double>& wide)
    {
        const long all = static_cast<long>(order.size());
        for (auto& one : line_x) one.assign(all, 0.0);
        line_w.resize(all);
        each(all, [&](long s) { const int i = order[s]; for (int a = 0; a < d; a++) line_x[a][s] = wrapped(at[i][a]); line_w[s] = 1 / (wide[i] * wide[i]); });
    }
    /* How well a cell of a width explains what is so far from its middle; to nothing at REACH, itself and its slope. */
    static double explains(double square, double w)
    {
        static const double end = std::exp(-0.5 * REACH * REACH);
        const double q = square / (w * w);
        return q < REACH * REACH ? std::exp(-0.5 * q) - end * (1 + 0.5 * (REACH * REACH - q)) : 0;
    }

    // ── walls ──

    double deep(const Body& b, const Vector& at, Vector* up = nullptr) const
    {
        Vector here = {0, 0, 0};
        const double c = std::cos(b.angle), s = std::sin(b.angle);
        for (int a = 0; a < d; a++) here[a] = nearest(at[a] - b.now[a]);
        const double x = here[0], y = here[1];
        here[0] = b.about[0] + c * x + s * y, here[1] = b.about[1] + c * y - s * x;
        if (d == 3) here[2] += b.about[2];
        else for (int a = 0; a < 2; a++) if (ends[a]) here[a] = std::min(wrapped(here[a]), SIDE - even / fine);
        double sum = 0;
        about(here, n * fine, [&](long q, double w) { sum += w * b.depth[q]; });
        if (up)
        {
            const double step = 0.5 * even / fine + 0.15 * even;
            double g[3] = {0, 0, 0}, square = 0;
            for (int a = 0; a < d; a++)
                for (const double sign : {-1.0, 1.0})
                {
                    Vector there = here;
                    there[a] += sign * step;
                    about(there, n * fine, [&](long q, double w) { g[a] += sign * w * b.depth[q]; });
                }
            *up = {c * g[0] - s * g[1], s * g[0] + c * g[1], g[2]};
            for (int a = 0; a < d; a++) square += (*up)[a] * (*up)[a];
            for (int a = 0; a < d; a++) (*up)[a] /= std::sqrt(std::max(square, 1e-30));
        }
        return sum;
    }
    double deepest(const Vector& at) const
    {
        double most = -1e9;
        for (const Body& b : bodies) most = std::max(most, deep(b, at));
        return most;
    }
    Vector surface(const Body& b, const Vector& at) const       // the velocity that it has there
    {
        const double x = nearest(at[0] - b.now[0]), y = nearest(at[1] - b.now[1]);
        return {b.v[0] + b.slides[0] - b.spin * y, b.v[1] + b.slides[1] + b.spin * x, b.v[2] + b.slides[2]};
    }
    /* A place, of a cell whose middle is `from`, as it is seen in the wall that the cell stands before: before it what is behind, and behind it what is
    before. Which body: -1 none is near. */
    int seen(const Vector& from, const Vector& x, Vector& to) const
    {
        int which = -1;
        double lies = -3.0;
        for (int k = 0; k < static_cast<int>(bodies.size()); k++)
        {
            const double one = deep(bodies[k], from);
            if (one > lies) lies = one, which = k;
        }
        if (which < 0) return which;
        Vector up, there;
        deep(bodies[which], from, &up);
        double in = deep(bodies[which], x, &there), along_ = 0, past = lies * even;
        for (int a = 0; a < d; a++) along_ += up[a] * there[a], past += (x[a] - from[a]) * up[a];
        if (along_ < 0.3 || std::abs(past - in * even) > even) in = past / even, there = up;     // it is behind something thin: as the face before the cell has it
        for (int a = 0; a < 3; a++) to[a] = x[a] - (a < d ? 2 * in * even * there[a] : 0);
        return which;
    }
    /* Whether nothing solid stands between two middles. */
    bool open_(const Vector& one, const Vector& two) const
    {
        for (const double part : {0.3, 0.5, 0.7})
        {
            Vector middle = one;
            for (int a = 0; a < d; a++) middle[a] += part * nearest(two[a] - one[a]);
            if (deepest(middle) > 0.1) return false;
        }
        return true;
    }
    /* No nearer to a wall than so many sides. */
    void out(Vector& x, double sides) const
    {
        for (int turn = 0; turn < 2; turn++)
            for (const Body& b : bodies)
            {
                Vector up;
                if (deep(b, x) <= -sides) continue;
                const double in = deep(b, x, &up);
                for (int a = 0; a < d; a++) x[a] -= (in + sides) * even * up[a];
            }
    }
    /* As it is seen in a wall that is near; false: none is. */
    bool mirrored(const Vector& x, Vector& to, Vector* surface_ = nullptr) const
    {
        for (const Body& b : bodies)
        {
            if (deep(b, x) < -2.2) continue;
            Vector up;
            const double in = deep(b, x, &up);
            for (int a = 0; a < 3; a++) to[a] = x[a] - (a < d ? 2 * in * even * up[a] : 0);
            if (surface_) *surface_ = surface(b, x);
            return true;
        }
        return false;
    }
    struct Pose { Vector now, v; double angle; };
    std::vector<Pose> poses() const { std::vector<Pose> all; for (const Body& b : bodies) all.push_back({b.now, b.v, b.angle}); return all; }
    void turn(double time)                      // the bodies go on
    {
        for (Body& b : bodies)
        {
            if (std::abs(b.spin) * time > 1e-14)
            {
                const double w = b.spin, s = std::sin(w * time) / w, c = (1 - std::cos(w * time)) / w;
                b.now[0] += s * b.v[0] - c * b.v[1], b.now[1] += s * b.v[1] + c * b.v[0];
                const double x = b.v[0], y = b.v[1];
                b.v[0] = std::cos(w * time) * x - std::sin(w * time) * y, b.v[1] = std::sin(w * time) * x + std::cos(w * time) * y;
                b.angle += w * time;
            }
            else for (int a = 0; a < 2; a++) b.now[a] += time * b.v[a];
            b.now[2] += time * b.v[2];
        }
    }

    // ── the room that each has, and where it would lie evenly ──

    /* Of the middles `at`; away: the way to where the others are not, in sides of a cell, or null. */
    void rooms(const std::vector<Vector>& at, std::vector<Vector>* away)
    {
        double widest = 0;
        for (const double r : room) widest = std::max(widest, WIDTH * std::pow(r, 1.0 / d));
        std::vector<Vector> all(at);
        std::vector<double> wide(N);
        each(N, [&](long i) { wide[i] = room[i]; });
        for (long i = 0; i < N && !bodies.empty(); i++)
        {
            Vector there;
            if (mirrored(at[i], there)) all.push_back(there), wide.push_back(room[i]);
        }
        sort(all, 1.2 * REACH * widest);
        static const double whole[2] = {integral(2), integral(3)};
        std::vector<double> next(N);
        each(N, [&](long i)
        {
            const double side = std::pow(room[i], 1.0 / d), w = 1.2 * WIDTH * side, one = 1 / (whole[d - 2] * (d == 2 ? w * w : w * w * w));
            double sum = 0;
            Vector to = {0, 0, 0};
            round_about(at[i], [&](int j)
            {
                double r[3], square = 0;
                for (int a = 0; a < d; a++) r[a] = nearest(at[i][a] - all[j][a]), square += r[a] * r[a];
                const double g = one * explains(square, w);
                if (!(g > 0)) return;
                sum += g;
                for (int a = 0; a < d; a++) to[a] += wide[j] * g * r[a] / (w * w) * side;
            });
            next[i] = 1 / sum;
            if (away) (*away)[i] = to;
        });
        each(N, [&](long i) { room[i] = std::clamp(next[i], 0.5 * room[i], 2 * room[i]); });
    }
    static double integral(int d)
    {
        constexpr int many = 4000;
        double sum = 0;
        for (int k = 0; k < many; k++) { const double q = (k + 0.5) * REACH / many; sum += (d == 2 ? SIDE * q : 2 * SIDE * q * q) * explains(q * q, 1) * REACH / many; }
        return sum;
    }

    // ── the fit ──

    /* What `cells` are is told again by cells about the middles `y`, each of the amount. took: what walls got of it. was: `cells` as they
    are; then told is what they are changed by it, and no more of that between two of them than either can bear: taken off from what they are after they flew, `flown`, it leaves
    none of them colder than `coldest`, which a fit without `was` finds: the least heat of what each got. */
    void fit(const std::vector<Vector>& y, std::vector<Told>& told, Vector& took, std::vector<double>* coldest, const std::vector<Told>* was = nullptr,
             const std::vector<Told>* flown = nullptr)
    {
        const int many = static_cast<int>(pieces.size());
        const long all = N * many;
        piece_x.resize(all), piece_v.resize(all), piece_t.resize(N), piece_w.resize(all), scale.resize(all), image_x.resize(all), image_v.resize(all), wall_of.assign(N, -1);
        each(N, [&](long i)
        {
            const Cell& c = cells[i];
            const Matrix L = root(d, c.S), one = inverse(d, c.S);
            Matrix K{};                         // v = u + way K
            for (int a = 0; a < d; a++)
                for (int b = 0; b < d; b++)
                    for (int e = 0; e < d; e++) K[a * 3 + b] += one[a * 3 + e] * c.C[e * 3 + b];
            piece_t[i] = c.T;
            const bool wall = !bodies.empty() && deepest(c.x) > -DEEP + 1.0;
            for (int q = 0; q < many; q++)
            {
                const long to = i * many + q;
                Vector way = {0, 0, 0}, x = c.x, v = c.u;
                for (int a = 0; a < d; a++)
                    for (int b = 0; b <= a; b++) way[a] += L[a * 3 + b] * pieces[q].at[b];
                for (int a = 0; a < d; a++)
                {
                    x[a] += way[a];
                    for (int b = 0; b < d; b++) v[b] += way[a] * K[a * 3 + b];
                }
                piece_w[to] = pieces[q].weight;
                if (wall)
                {
                    const int hit = seen(c.x, x, image_x[to]);
                    wall_of[i] = hit;
                    if (hit >= 0)
                    {
                        const Vector w = surface(bodies[hit], x);
                        for (int a = 0; a < 3; a++) image_v[to][a] = 2 * w[a] - v[a];
                    }
                }
                piece_x[to] = x, piece_v[to] = v;
            }
        });
        // to whom each may go
        std::vector<double> wide(N), near(N, -1e9);
        double widest = 0;
        for (long k = 0; k < N; k++) wide[k] = WIDTH * std::pow(room[k], 1.0 / d), widest = std::max(widest, wide[k]);
        if (!bodies.empty()) each(N, [&](long k) { near[k] = deepest(y[k]); });
        sort(y, REACH * widest), in_line(y, wide);
        std::vector<long> counts(all);
        runs(N, [&](long from, long to, int thread)
        {
            std::vector<int>& k_of = whom[thread];
            std::vector<double>& g_of = much[thread];
            k_of.clear(), g_of.clear();
            std::vector<int> open_to;
            std::vector<char> is_open;
            for (long q = from * many; q < to * many; q++)
            {
                const std::size_t before = k_of.size();
                const long i = q / many;
                const bool wall = wall_of[i] >= 0;
                if (q % many == 0) open_to.clear(), is_open.clear();
                const auto before_it = [&](int k)       // of the same side of the wall as the cell it comes from
                {
                    if (near[k] < -3.5) return true;
                    for (std::size_t s = 0; s < open_to.size(); s++) if (open_to[s] == k) return static_cast<bool>(is_open[s]);
                    open_to.push_back(k), is_open.push_back(open_(cells[i].x, y[k]));
                    return static_cast<bool>(is_open.back());
                };
                for (int image = 0; image < (wall ? 2 : 1); image++)
                {
                    const Vector& x = image ? image_x[q] : piece_x[q];
                    const std::size_t first = k_of.size();
                    explained(x, k_of, g_of);
                    if (!wall) continue;
                    std::size_t left = first;
                    for (std::size_t e = first; e < k_of.size(); e++) if (before_it(k_of[e])) k_of[left] = image ? -1 - k_of[e] : k_of[e], g_of[left++] = g_of[e];
                    k_of.resize(left), g_of.resize(left);
                }
                if (k_of.size() == before) k_of.push_back(static_cast<int>(i)), g_of.push_back(1e-6);
                counts[q] = static_cast<long>(k_of.size() - before);
            }
        });
        // every piece goes whole, and every cell gets its amount
        std::vector<double> b(N), had(N);
        each(N, [&](long k) { b[k] = std::exp(share[k]); });
        const auto collect = [&](auto&& give, int values, double* out)       // out[k][values] += what give(q, k, part, room) makes, thread beside thread
        {
            runs(N, [&](long from, long to, int thread)
            {
                std::vector<double>& mine = sums[thread];
                mine.assign(N * values, 0.0);
                std::size_t s = 0;
                for (long q = from * many; q < to * many; q++)
                    for (long e = 0; e < counts[q]; e++, s++)
                    {
                        const int to_ = whom[thread][s], k = to_ < 0 ? -1 - to_ : to_;
                        give(q, k, to_ < 0, scale[q] * much[thread][s] * b[k], mine.data() + static_cast<long>(k) * values);
                    }
            });
            runs(N * values, [&](long from, long to)
            {
                std::fill(out + from, out + to, 0.0);
                for (int t = 0; t < crew.size; t++) for (long v = from; v < to; v++) out[v] += sums[t][v];
            });
        };
        const auto whole = [&]
        {
            runs(N, [&](long from, long to, int thread)
            {
                std::size_t s = 0;
                for (long q = from * many; q < to * many; q++)
                {
                    double sum = 0;
                    for (long e = 0; e < counts[q]; e++, s++) { const int k = whom[thread][s]; sum += much[thread][s] * b[k < 0 ? -1 - k : k]; }
                    scale[q] = piece_w[q] / sum;
                }
            });
        };
        double before = 1e300, best = 1e300;
        int stood = 0;
        for (int round = 0; round < 500; round++)
        {
            runs(N, [&](long from, long to, int thread)     // whole() and what each cell has of it, in one go
            {
                std::vector<double>& mine = sums[thread];
                mine.assign(N, 0.0);
                const int* k_of = whom[thread].data();
                const double* g_of = much[thread].data();
                double part[512];
                for (long q = from * many; q < to * many; q++)
                {
                    const long few = counts[q];
                    double sum = 0;
                    if (few <= 512)
                    {
                        for (long e = 0; e < few; e++) { const int k = k_of[e]; part[e] = g_of[e] * b[k < 0 ? -1 - k : k], sum += part[e]; }
                        const double by = piece_w[q] / sum;
                        for (long e = 0; e < few; e++) { const int k = k_of[e]; mine[k < 0 ? -1 - k : k] += by * part[e]; }
                    }
                    else
                    {
                        for (long e = 0; e < few; e++) { const int k = k_of[e]; sum += g_of[e] * b[k < 0 ? -1 - k : k]; }
                        for (long e = 0; e < few; e++) { const int k = k_of[e] < 0 ? -1 - k_of[e] : k_of[e]; mine[k] += piece_w[q] / sum * g_of[e] * b[k]; }
                    }
                    k_of += few, g_of += few;
                }
            });
            runs(N, [&](long from, long to)
            {
                std::fill(had.begin() + from, had.begin() + to, 0.0);
                for (int t = 0; t < crew.size; t++) for (long k = from; k < to; k++) had[k] += sums[t][k];
            });
            double off = 0;
            for (long k = 0; k < N; k++) off = std::max(off, std::abs(had[k] - 1));
            uneven = off;
            if (!(off > EXACT)) break;
            const double push = round > 3 && off < before ? 1.6 : 1.0;       // a little beyond, where that goes well
            before = off;
            if (off < 0.95 * best) best = off, stood = 0;
            else if (++stood == 60) break;      // some of it is shut in where it cannot be shared evenly
            each(N, [&](long k) { b[k] = std::clamp(b[k] * std::pow(std::max(had[k], 1e-3), -push), 1e-9, 1e9); });
        }
        whole();                                // whatever is left of it, every piece goes whole
        if (std::isnan(uneven)) throw std::runtime_error("the fluid has no finite velocity any more");
        double mean = 0;
        for (long k = 0; k < N; k++) mean += std::log(b[k]) / N;
        each(N, [&](long k) { share[k] = std::log(b[k]) - mean; });
        // the mean and the variance of what each got
        const int sizes = d + d + 3 * d * d + 1 + d;
        std::vector<double> out(N * sizes);
        collect([&](long q, int k, bool image, double part, double* to)
        {
            const Vector &v = image ? image_v[q] : piece_v[q], &x = image ? image_x[q] : piece_x[q];
            const Matrix& T = piece_t[q / many];
            double r[3];
            for (int a = 0; a < d; a++) r[a] = nearest(x[a] - y[k][a]);
            double heat = 0;
            const int body = wall_of[q / many];
            const bool warm = image && !std::isnan(bodies[body].heat);
            if (warm) heat = bodies[body].heat;
            for (int a = 0; a < d; a++)
            {
                *to++ += part * r[a], *to++ += part * v[a];
                for (int e = 0; e < d; e++) *to++ += part * r[a] * r[e], *to++ += part * r[a] * v[e], *to++ += part * (v[a] * v[e] + (warm ? (a == e) * heat : T[a * 3 + e]));
            }
            *to++ += part * (warm ? heat : cells[q / many].within);
            if (image) for (int a = 0; a < d; a++) to[a] += part * (piece_v[q][a] - v[a]);      // what the wall took
        }, sizes, out.data());
        took = {0, 0, 0};
        for (long k = 0; k < N; k++) for (int a = 0; a < d; a++) took[a] += amount * out[(k + 1) * sizes - d + a];
        told.resize(N);
        each(N, [&](long k)
        {
            const double* from = out.data() + k * sizes;
            Told& t = told[k];
            t = Told{};
            for (int a = 0; a < d; a++)
            {
                t.way[a] = *from++, t.v[a] = *from++;
                for (int e = 0; e < d; e++) t.ways[a * 3 + e] = *from++, t.across[a * 3 + e] = *from++, t.vs[a * 3 + e] = *from++;
            }
            t.within = *from;
        });
        const auto warmth = [&](const Matrix& m) { double sum = 0; for (int e = 0; e < d; e++) sum += m[e * 4] / d; return sum; };
        if (!was)
        {
            std::vector<double> least(static_cast<std::size_t>(N) * crew.size, 1e300);
            runs(N, [&](long from, long to, int thread)
            {
                double* const mine = least.data() + static_cast<long>(thread) * N;
                std::size_t s = 0;
                for (long q = from * many; q < to * many; q++)
                {
                    const double heat = warmth(piece_t[q / many]);
                    for (long e = 0; e < counts[q]; e++, s++)
                    {
                        const int whose = whom[thread][s], k = whose < 0 ? -1 - whose : whose;
                        if (scale[q] * much[thread][s] * b[k] < 1e-4) continue;
                        const double wall = whose < 0 ? bodies[wall_of[q / many]].heat : heat;
                        mine[k] = std::min(mine[k], std::isnan(wall) ? heat : std::min(heat, wall));
                    }
                }
            });
            coldest->resize(N);
            each(N, [&](long k) { double all_ = 1e300; for (int t = 0; t < crew.size; t++) all_ = std::min(all_, least[static_cast<long>(t) * N + k]); (*coldest)[k] = all_; });
            return;
        }
        // by a wall that goes fast, or where there is hardly room, a fit at rest may be nothing like what was there
        std::vector<double> bears(N);
        std::vector<char> less(crew.size, 0);
        each(N, [&](long k, int thread)
        {
            const Told &a = told[k], &b = (*was)[k];
            double slip = 0, heat = 0, old = 0;
            for (int e = 0; e < d; e++) slip += std::pow(a.v[e] - b.v[e], 2), heat += (a.vs[e * 4] - a.v[e] * a.v[e]) / d, old += (b.vs[e * 4] - b.v[e] * b.v[e]) / d;
            bears[k] = std::clamp(2 - std::max(slip / (0.1 * old), std::abs(heat - old) / (0.3 * old)), 0.0, 1.0);
            const Told& f = (*flown)[k];        // heat left after so much of it: has - by part - square part^2
            double has = -(*coldest)[k], by = 0, square = 0;
            for (int e = 0; e < d; e++)
            {
                const double turn = (1 - FIRM) * (a.v[e] - b.v[e]);
                has += (f.vs[e * 4] - f.v[e] * f.v[e]) / d, by += ((1 - FIRM) * (a.vs[e * 4] - b.vs[e * 4]) - 2 * f.v[e] * turn) / d, square += turn * turn / d;
            }
            if (has <= 0) { if (by + square > 1e-9 * old) bears[k] = 0; }
            else if (by + square > has) bears[k] = std::min(bears[k], 2 * has / (by + std::sqrt(by * by + 4 * square * has)));
            if (!(bears[k] >= 1)) less[thread] = 1;
        });
        const bool all_of_it = std::find(less.begin(), less.end(), 1) == less.end();
        const auto part_of = [](auto& to, const auto& of, double part) { for (std::size_t e = 0; e < to.size(); e++) to[e] = part * (to[e] - of[e]); };
        each(N, [&](long k)
        {
            Told& t = told[k];
            const Told& b = (*was)[k];
            const double part = bears[k];
            part_of(t.way, b.way, part), part_of(t.v, b.v, part), part_of(t.ways, b.ways, part), part_of(t.across, b.across, part), part_of(t.vs, b.vs, part), t.within = part * (t.within - b.within);
        });
        if (all_of_it) return;
        const int kept = d + d * d + 1 + d;     // what goes from one to another is what the other gets: v, v v and the heat within, and to the wall
        std::vector<double> gone(N * kept);
        runs(N, [&](long from, long to, int thread)
        {
            std::vector<double>& mine = sums[thread];
            mine.assign(N * kept, 0.0);
            std::size_t s = 0;
            for (long q = from * many; q < to * many; q++)
                for (long e = 0; e < counts[q]; e++, s++)
                {
                    const long i = q / many;
                    const int whose = whom[thread][s], k = whose < 0 ? -1 - whose : whose;
                    const bool image = whose < 0;
                    if (k == i && !image) continue;
                    const double part = scale[q] * much[thread][s] * b[k] * std::min(bears[i], bears[k]);
                    if (part == 0) continue;
                    const Vector &v = piece_v[q], &w = image ? image_v[q] : v;
                    const Matrix& T = piece_t[i];
                    const bool warm = image && !std::isnan(bodies[wall_of[i]].heat);
                    const double heat = warm ? bodies[wall_of[i]].heat : 0;
                    double *less_ = mine.data() + i * kept, *more = mine.data() + static_cast<long>(k) * kept;
                    for (int a = 0; a < d; a++) *less_++ -= part * v[a], *more++ += part * w[a];
                    for (int a = 0; a < d; a++) for (int f = 0; f < d; f++) *less_++ -= part * (v[a] * v[f] + T[a * 3 + f]), *more++ += part * (w[a] * w[f] + (warm ? (a == f) * heat : T[a * 3 + f]));
                    *less_ -= part * cells[i].within, *more++ += part * (warm ? heat : cells[i].within);
                    if (image) for (int a = 0; a < d; a++) more[a] += part * (v[a] - w[a]);
                }
        });
        runs(N * kept, [&](long from, long to)
        {
            std::fill(gone.begin() + from, gone.begin() + to, 0.0);
            for (int t = 0; t < crew.size; t++) for (long v = from; v < to; v++) gone[v] += sums[t][v];
        });
        took = {0, 0, 0};
        for (long k = 0; k < N; k++)
        {
            const double* from = gone.data() + k * kept;
            for (int a = 0; a < d; a++) told[k].v[a] = *from++;
            for (int a = 0; a < d; a++) for (int f = 0; f < d; f++) told[k].vs[a * 3 + f] = *from++;
            told[k].within = *from++;
            for (int a = 0; a < d; a++) took[a] += amount * from[a];
        }
    }
    Told tell(const Cell& c) const              // about its own middle
    {
        Told t{};
        t.v = c.u, t.ways = c.S, t.across = c.C, t.within = c.within;
        const Matrix one = inverse(d, c.S);
        for (int a = 0; a < d; a++)
            for (int b = 0; b < d; b++)
            {
                double sum = c.T[a * 3 + b] + c.u[a] * c.u[b];
                for (int e = 0; e < d; e++)
                    for (int f = 0; f < d; f++) sum += c.C[e * 3 + a] * one[e * 3 + f] * c.C[f * 3 + b];
                t.vs[a * 3 + b] = sum;
            }
        return t;
    }
    void hear(Cell& c, const Told& t, const Vector& y, double wide) const
    {
        Matrix Theta{};
        c.u = t.v, c.within = t.within;
        for (int a = 0; a < d; a++)
        {
            c.x[a] = y[a] + t.way[a];
            for (int b = 0; b < d; b++)
            {
                c.S[a * 3 + b] = t.ways[a * 3 + b] - t.way[a] * t.way[b], c.C[a * 3 + b] = t.across[a * 3 + b] - t.way[a] * t.v[b];
                Theta[a * 3 + b] = t.vs[a * 3 + b] - t.v[a] * t.v[b];
            }
        }
        // where it lies and how its velocity changes there is a matter of telling, and may be cut; the variance of its velocities is what is kept
        double size = 0;
        for (int a = 0; a < d; a++) size += c.S[a * 4] / d;
        const bool good = above(d, c.S, 0.15);
        for (int a = 0; a < d; a++)
            for (int b = 0; b < d; b++) if (!good) c.S[a * 3 + b] = (a == b) * std::max(size, 0.25 * wide * wide);
        size = 0;
        for (int a = 0; a < d; a++) size += c.S[a * 4] / d;
        const double fits = std::clamp(size, 0.3 * wide * wide, 3.0 * wide * wide) / size;
        for (double& one : c.S) one *= fits;
        if (!above(d, Theta, 1e-3))             // the same heat, rounder
        {
            double heat = 0;
            for (int a = 0; a < d; a++) heat += Theta[a * 4] / d;
            heat = std::max(heat, 1e-3 * state.law.heat);
            for (int a = 0; a < d; a++)
                for (int b = 0; b < d; b++) Theta[a * 3 + b] = 0.5 * (Theta[a * 3 + b] + (a == b) * heat);
            if (!above(d, Theta, 1e-3)) for (int a = 0; a < d; a++) for (int b = 0; b < d; b++) Theta[a * 3 + b] = (a == b) * heat;
        }
        const Matrix one = inverse(d, c.S);
        for (int turn = 0;; turn++)
        {
            double heat = 0, left = 0;
            for (int a = 0; a < d; a++)
                for (int b = 0; b < d; b++)
                {
                    double sum = Theta[a * 3 + b];
                    for (int e = 0; e < d; e++)
                        for (int f = 0; f < d; f++) sum -= c.C[e * 3 + a] * one[e * 3 + f] * c.C[f * 3 + b];
                    c.T[a * 3 + b] = sum;
                }
            for (int a = 0; a < d; a++) heat += Theta[a * 4], left += c.T[a * 4];
            if ((left > 0.3 * heat && above(d, c.T, 0.02)) || turn == 12) break;
            for (double& e : c.C) e *= turn == 11 ? 0 : 0.7;
        }
    }
    void fly(Cell& c, double time) const
    {
        Matrix Theta = c.T;
        const Matrix one = inverse(d, c.S);
        for (int a = 0; a < d; a++)
            for (int b = 0; b < d; b++)
                for (int e = 0; e < d; e++)
                    for (int f = 0; f < d; f++) Theta[a * 3 + b] += c.C[e * 3 + a] * one[e * 3 + f] * c.C[f * 3 + b];
        for (int a = 0; a < d; a++)
        {
            c.x[a] += time * c.u[a];
            for (int b = 0; b < d; b++) c.S[a * 3 + b] += time * time * Theta[a * 3 + b];
        }
        for (int a = 0; a < d; a++)
            for (int b = a; b < d; b++)
            {
                const double both = time * (c.C[a * 3 + b] + c.C[b * 3 + a]);
                c.S[a * 3 + b] += both;
                if (a != b) c.S[b * 3 + a] += both;
            }
        for (int a = 0; a < d; a++)
            for (int b = 0; b < d; b++) c.C[a * 3 + b] += time * Theta[a * 3 + b];
        const Matrix now = inverse(d, c.S);
        for (int a = 0; a < d; a++)
            for (int b = 0; b < d; b++)
            {
                double sum = Theta[a * 3 + b];
                for (int e = 0; e < d; e++)
                    for (int f = 0; f < d; f++) sum -= c.C[e * 3 + a] * now[e * 3 + f] * c.C[f * 3 + b];
                c.T[a * 3 + b] = sum;
            }
    }
    double hottest() const
    {
        double most = 0;
        for (const Cell& c : cells)
        {
            double heat = 0;
            for (int a = 0; a < d; a++) heat = std::max(heat, c.T[a * 4]);
            most = heat > most || std::isnan(heat) ? heat : most;
        }
        return most;
    }
    void go(double time)
    {
        if (d == 2) return go_plane(time);
        over.resize(N, 0);
        std::vector<Vector> y0(N), y1(N), away(N);
        Vector took0, took1;
        std::vector<Told> told0, told1, was(N);
        each(N, [&](long i) { y0[i] = cells[i].x, was[i] = tell(cells[i]); });
        rooms(y0, &away);
        const std::vector<Cell> rest = cells;
        const std::vector<double> had = room;
        const std::vector<Pose> stood = poses();
        std::vector<double> coldest;
        each(N, [&](long i)
        {
            Cell& c = cells[i];
            double heat = 0, size = 0;
            for (int a = 0; a < d; a++) heat += c.T[a * 4] / d, size += away[i][a] * away[i][a];
            const double fast = LAID * std::sqrt(3 * std::max(heat, 0.0)) * time * std::min(1.0, 1 / std::sqrt(std::max(size, 1e-300)));
            fly(c, time);
            for (int a = 0; a < 3; a++) y1[i][a] = c.x[a] + fast * away[i][a];
        });
        turn(time);
        if (!bodies.empty()) each(N, [&](long i) { out(y1[i], 0.3); });
        rooms(y1, nullptr);
        fit(y1, told1, took1, &coldest);
        // and what that alone does to what has not flown
        const std::vector<Pose> stand = poses();
        std::vector<double> has = room;
        cells = rest, room = had;
        for (std::size_t k = 0; k < bodies.size(); k++) bodies[k].now = stood[k].now, bodies[k].v = stood[k].v, bodies[k].angle = stood[k].angle;
        fit(y0, told0, took0, &coldest, &was, &told1);
        room = has;
        for (std::size_t k = 0; k < bodies.size(); k++) bodies[k].now = stand[k].now, bodies[k].v = stand[k].v, bodies[k].angle = stand[k].angle;
        each(N, [&](long i)
        {
            Told t = told1[i];
            const Told& a = told0[i];
            const auto off = [](auto& to, const auto& one) { for (std::size_t k = 0; k < to.size(); k++) to[k] -= (1 - FIRM) * one[k]; };
            off(t.way, a.way), off(t.v, a.v), off(t.ways, a.ways), off(t.across, a.across), off(t.vs, a.vs);
            t.within -= (1 - FIRM) * a.within;
            hear(cells[i], t, y1[i], WIDTH * std::pow(room[i], 1.0 / d));
            for (int e = 0; e < d; e++)
            {
                const double x = cells[i].x[e];
                cells[i].x[e] = wrapped(x);
                if (ends[e] && (x < 0 || x >= SIDE)) over[i] = 1;
            }
        });
        if (!bodies.empty()) each(N, [&](long i) { out(cells[i].x, 0.2); });
        for (int a = 0; a < d; a++) pushed[0][a] += took1[a] - (1 - FIRM) * took0[a];
    }
#include "plane.inl"

    /* change(rho, u, T .. as State has them, cell) of every cell, of what its velocities are about their slope. */
    template <typename F>
    void all(F&& change)
    {
        each(N, [&](long i)
        {
            Cell& c = cells[i];
            double is[MOST_VALUES] = {};
            is[0] = amount / room[i];
            for (int a = 0; a < d; a++)
            {
                is[1 + a] = c.u[a];
                for (int b = a; b < d; b++) is[1 + d + at(d, a, b)] = c.T[a * 3 + b];
            }
            if (inner) is[state.values - 1] = c.within;
            change(is, i);
            for (int a = 0; a < d; a++)
            {
                c.u[a] = is[1 + a];
                for (int b = 0; b < d; b++) c.T[a * 3 + b] = is[1 + d + at(d, std::min(a, b), std::max(a, b))];
            }
            if (inner) c.within = is[state.values - 1];
        });
    }
};

Cells::Cells(const Law& law, int inner, int threads)
    : state(law, inner), law(state.law), inner(inner), pairs(state.pairs)
{
    if (law.dimensions != 2 && law.dimensions != 3) throw std::invalid_argument("a gas has 2 or 3 dimensions");
    if (law.newton || law.order != 2) throw std::invalid_argument("a cell is a Gaussian: its velocities have a mean and a variance, and nothing after them");
    if (law.grid < 8) throw std::invalid_argument("there are too few cells");
    if (!(law.tau > 0) || !(law.heat > 0) || inner < 0 || !(law.power >= 0)) throw std::invalid_argument("tau and heat are above 0, and power not below");
    own = std::make_unique<Parts>(state, threads);
    set(nullptr, nullptr, nullptr);
}

Cells::~Cells() = default;

long Cells::many() const { return own->N; }
int Cells::standing() const { return static_cast<int>(own->bodies.size()); }

void Cells::places(double* middle, double* variance) const
{
    const Parts& p = *own;
    for (long i = 0; i < p.N; i++)
        for (int a = 0; a < p.d; a++)
        {
            middle[i * p.d + a] = p.ends[a] ? p.cells[i].x[a] : wrapped(p.cells[i].x[a]);
            for (int b = a; b < p.d; b++) variance[i * pairs + at(p.d, a, b)] = p.cells[i].S[a * 3 + b];
        }
}

void Cells::parts(std::vector<double>& edges, std::vector<double>& rooms)
{
    Parts& p = *own;
    edges.clear(), rooms.assign(p.room.begin(), p.room.end());
    if (p.d != 2) return;
    if (p.stale) p.divide(true), p.stale = false, rooms.assign(p.room.begin(), p.room.end());
    for (long k = 0; k < p.N; k++)
    {
        const auto round = [&](const Polygon& q)
        {
            for (int i = 0; i < q.count; i++)
            {
                const int j = i + 1 < q.count ? i + 1 : 0;
                if (q.of[i] >= 0 && p.beside[k * Parts::MOST_BESIDE + q.of[i]].which < k) continue;      // the other one has it
                for (const int e : {i, j}) edges.push_back(p.site[k][0] + q.x[e]), edges.push_back(p.site[k][1] + q.y[e]);
            }
        };
        round(p.part[k]);
        for (const Polygon& q : p.more[k]) round(q);
    }
}

void Cells::walls(const double* solid, int bodies, int fine)
{
    Parts& p = *own;
    const int d = p.d, m = p.n * fine, look = DEEP * fine;
    const long size = static_cast<long>(m) * m * (d == 2 ? 1 : m), plane = d == 2 ? 1 : static_cast<long>(m) * m;
    const double most = look * static_cast<double>(look);
    p.fine = fine, p.bodies.assign(solid ? bodies : 0, {});
    for (int k = 0; k < static_cast<int>(p.bodies.size()); k++)
    {
        const double* const in = solid + k * size;
        std::vector<float>& depth = p.bodies[k].depth;
        depth.assign(size, 0.0f);
        for (const bool which : {false, true})  // how far it is to the nearest place that is not, or, outside, that is
        {
            std::vector<double> square(size), next(size);
            p.each(size, [&](long q) { square[q] = (in[q] > 0.5) == which ? 0 : 2 * most; });
            for (int a = 0; a < d; a++)
            {
                const long step = a == d - 1 ? 1 : a == d - 2 ? m : plane;
                p.each(size, [&](long q)
                {
                    const long at = q / step % m, first = q - at * step;
                    double least = square[q];
                    for (int e = 1; e <= look && e * e < least; e++)
                        {
                        const bool ends_ = d == 2 && p.ends[a];     // where the box ends, what is beyond is no way out
                        if (!ends_ || at + e < m) least = std::min(least, e * e + square[first + (at + e) % m * step]);
                        if (!ends_ || at - e >= 0) least = std::min(least, e * e + square[first + (at - e + m) % m * step]);
                    }
                    next[q] = least;
                });
                square.swap(next);
            }
            p.each(size, [&](long q) { if ((in[q] > 0.5) != which) depth[q] = static_cast<float>((which ? -1 : 1) * (std::sqrt(std::min(square[q], most)) - 0.5) / fine); });
        }
    }
    if (d == 2) p.lay_ground();
}

void Cells::bodies(const double* poses)
{
    Parts& p = *own;
    const int d = p.d;
    for (Parts::Body& b : p.bodies)
    {
        for (int a = 0; a < d; a++) b.about[a] = *poses++;
        for (int a = 0; a < d; a++) b.now[a] = *poses++;
        b.angle = *poses++;
        for (int a = 0; a < d; a++) b.v[a] = *poses++;
        b.spin = *poses++;
        for (int a = 0; a < d; a++) b.slides[a] = *poses++;
        b.heat = *poses++;
    }
}

/* As many cells as there is room for, each of the same amount: rows of places that are even, bent to where the density is. */
void Cells::set(const double* density, const double* u, const double* theta)
{
    Parts& p = *own;
    const int d = p.d, n = p.n;
    const long size = p.lattice();
    std::vector<double> rho(size);
    for (long q = 0; q < size; q++)
    {
        rho[q] = density ? density[q] : 1;
        if (!(rho[q] > 0)) throw std::invalid_argument("a density is above 0 everywhere");
    }
    double wet = size;
    if (!p.bodies.empty())
    {
        wet = 0;
        std::vector<double> share(size);
        p.each(size, [&](long q)
        {
            Vector here = {0, 0, 0};
            long rest = q;
            for (int a = d - 1; a >= 0; a--) here[a] = (rest % n) * p.even, rest /= n;
            share[q] = std::clamp(0.5 - p.deepest(here), 0.0, 1.0);
        });
        for (long q = 0; q < size; q++) wet += share[q], rho[q] *= share[q];
        if (!(wet > 8)) throw std::invalid_argument("there is no room for the fluid");
    }
    std::vector<Vector> at;
    const double wanted = std::pow(wet, 1.0 / d);
    if (d == 2)
    {
        const double step = std::sqrt(2 / std::sqrt(3.0));
        const int rows = std::max(2, 2 * static_cast<int>(std::nearbyint(wanted / (step * std::sqrt(3.0))))), each = std::max(2, static_cast<int>(std::nearbyint(wet / rows)));
        for (int b = 0; b < rows; b++)
            for (int a = 0; a < each; a++) at.push_back({(a + 0.25 + 0.5 * (b % 2)) / each, (b + 0.5) / rows, 0});
    }
    else
    {
        const int each = std::max(2, static_cast<int>(std::nearbyint(wanted / std::cbrt(2.0))));
        for (int a = 0; a < each; a++)
            for (int b = 0; b < each; b++)
                for (int c = 0; c < each; c++)
                    for (int half = 0; half < 2; half++) at.push_back({(a + 0.25 + 0.5 * half) / each, (b + 0.25 + 0.5 * half) / each, (c + 0.25 + 0.5 * half) / each});
    }
    const double total = std::accumulate(rho.begin(), rho.end(), 0.0);
    p.N = static_cast<long>(at.size()), p.amount = total * std::pow(p.even, d) / p.N;
    p.owed = 0, p.cells.assign(p.N, {}), p.share.assign(p.N, 0.0), p.room.assign(p.N, std::pow(p.even, d));
    // along each axis after the other so far that as much of the fluid is behind it: of the places that have the same axes before
    double least = 1e300, most = 0;
    for (const double r : rho) least = std::min(least, r), most = std::max(most, r);
    p.each(p.N, [&](long i)
    {
        Vector x = {0, 0, 0};
        if (most - least < 1e-12 * most) { for (int a = 0; a < d; a++) p.cells[i].x[a] = SIDE * at[i][a]; return; }
        for (int a = 0; a < d; a++)
        {
            std::vector<double> line(n + 1, 0.0);
            long after = 1;
            for (int b = a + 1; b < d; b++) after *= n;
            for (int k = 0; k < n; k++)         // the density at k on this axis, where the axes before are what they are, over all the axes after
            {
                const auto over = [&](long q) { double s = 0; for (long e = 0; e < after; e++) s += rho[q * after + e]; return s; };
                if (a == 0) line[k] = over(k);
                else
                {
                    double sum = 0;
                    for (int corner = 0; corner < 1 << a; corner++)
                    {
                        long q = 0;
                        double w = 1;
                        for (int b = 0; b < a; b++)
                        {
                            const double t = wrapped(x[b]) / p.even;
                            const int f = static_cast<int>(t), up = corner >> b & 1;
                            q = q * n + (f + up) % n, w *= up ? t - f : 1 - t + f;
                        }
                        sum += w * over(q * n + k);
                    }
                    line[k] = sum;
                }
            }
            line[n] = line[0];
            double all = 0;
            for (int k = 0; k < n; k++) all += 0.5 * (line[k] + line[k + 1]);
            double left = at[i][a] * all;
            int k = 0;
            for (; k < n - 1 && left > 0.5 * (line[k] + line[k + 1]); k++) left -= 0.5 * (line[k] + line[k + 1]);
            const double r = line[k], g = line[k + 1] - line[k], t = 2 * left / (r + std::sqrt(std::max(r * r + 2 * g * left, 1e-300)));
            x[a] = (k + std::clamp(t, 0.0, 1.0)) * p.even;
        }
        p.cells[i].x = x;
    });
    if (d == 2)
    {
        p.each(p.N, [&](long i) { if (!p.bodies.empty()) p.out(p.cells[i].x, 0.3); });
        if (density) p.lay_plane(std::vector<double>(density, density + size));
        else p.lay_plane(std::vector<double>(size, 1.0));
    }
    std::vector<Vector> y(p.N), away(p.N);
    p.each(p.N, [&](long i) { if (d == 3 && !p.bodies.empty()) p.out(p.cells[i].x, 0.45); y[i] = p.cells[i].x; });
    for (int turn = 0; turn < 12 && d == 3; turn++) p.rooms(y, nullptr);
    if (!p.bodies.empty() && d == 3)                      // and then as they push each other, each no nearer than its half to a wall
        for (int turn = 0; turn < 120; turn++)
        {
            p.rooms(y, &away);
            p.each(p.N, [&](long i)
            {
                for (int a = 0; a < d; a++) y[i][a] += std::clamp(0.35 * away[i][a], -0.25, 0.25) * std::pow(p.room[i], 1.0 / d);
                p.out(y[i], 0.45);
            });
        }
    p.each(p.N, [&](long i)
    {
        Parts::Cell& c = p.cells[i];
        const double wide = WIDTH * std::pow(p.room[i], 1.0 / d);
        for (int a = 0; a < d; a++) c.x[a] = wrapped(y[i][a]);
        c.S = c.C = c.T = Matrix{};
        double heat = 0, t[6] = {};
        const auto of = [&](const double* field) { return p.cubic(field, c.x); };
        for (int s = 0; s < pairs; s++) t[s] = theta ? of(theta + s * size) : s < d ? law.heat : 0;
        if (theta && !(least_of(d, t) > 0)) for (int s = 0; s < pairs; s++) t[s] = p.line(theta + s * size, c.x);
        for (int a = 0; a < d; a++)
        {
            c.S[a * 4] = wide * wide, c.u[a] = u ? of(u + a * size) : 0, heat += t[a] / d;
            for (int b = 0; b < d; b++) c.T[a * 3 + b] = t[flowfield::at(d, std::min(a, b), std::max(a, b))];
        }
        for (int a = 0; a < d && u; a++)        // how the velocity changes across it
        {
            Vector one = c.x, two = c.x;
            one[a] += 0.5 * p.even, two[a] -= 0.5 * p.even;
            for (int b = 0; b < d; b++) c.C[a * 3 + b] = c.S[a * 4] * (p.cubic(u + b * size, one) - p.cubic(u + b * size, two)) / p.even;
        }
        c.within = heat;
        if (d == 2)                             // it lies as its part does
        {
            Integrals m;
            m.add(p.part[i]);
            for (const Polygon& q : p.more[i]) m.add(q);
            if (!(m.one > 0)) return;
            const double mx = m.x / m.one, my = m.y / m.one;
            m.xx -= mx * m.x, m.xy -= mx * m.y, m.yy -= my * m.y;
            const Matrix was = c.C;
            const double size_ = c.S[0];
            c.S = {m.xx / m.one, m.xy / m.one, 0, m.xy / m.one, m.yy / m.one, 0, 0, 0, 0};
            for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) c.C[a * 3 + b] = (c.S[a * 3] * was[b] + c.S[a * 3 + 1] * was[3 + b]) / size_;
            return;
        }
        p.hear(c, p.tell(c), c.x, wide);
    });
}

void Cells::carry(const Cells& from)
{
    if (from.law.grid != law.grid || from.law.dimensions != law.dimensions) throw std::invalid_argument("the lattices are not the same");
    Parts& p = *own;
    const Parts& o = *from.own;
    p.N = o.N, p.amount = o.amount, p.owed = o.owed, p.cells = o.cells, p.room = o.room, p.share = o.share;
    p.site = o.site, p.lift = o.lift, p.turned = o.turned, p.stale = true;
    p.bodies = o.bodies, p.fine = o.fine, p.ground = o.ground;
    if (inner && !o.inner)
        for (Parts::Cell& c : p.cells) { c.within = 0; for (int a = 0; a < p.d; a++) c.within += c.T[a * 4] / p.d; }
}

void Cells::hold(const double* rate, const double* velocity, const double* heat, const double* density)
{
    Parts& p = *own;
    const long size = p.lattice();
    p.holds = rate != nullptr;
    if (rate) p.pull.assign(rate, rate + size), p.velocity.assign(velocity, velocity + size * p.d), p.given.assign(heat, heat + size), p.dense.assign(density, density + size);
    p.open = rate && std::any_of(p.dense.begin(), p.dense.end(), [](double one) { return !std::isnan(one); });
}

void Cells::held(double time)
{
    Parts& p = *own;
    if (!p.holds) return;
    const int d = p.d;
    const long size = p.lattice();
    p.all([&](double* is, long i)
    {
        double rate = 0, v[3] = {0, 0, 0}, heat = 0, warms = 0, gave[3];
        p.about(p.cells[i].x, p.n, [&](long q, double w)
        {
            const double r = w * p.pull[q];
            if (!(r > 0)) return;
            rate += r;
            for (int a = 0; a < d; a++) v[a] += r * p.velocity[a * size + q];
            if (!std::isnan(p.given[q])) heat += r * p.given[q], warms += r;
        });
        if (!(rate > 1e-9)) return;
        for (int a = 0; a < d; a++) v[a] /= rate;
        state.held(is, time, rate, v, warms > 0.5 * rate ? heat / warms : std::nan(""), std::nan(""), gave);
        // the slope of its velocity is held too; the heat of it is of what holds
        const double left = std::exp(-time * rate);
        for (double& one : p.cells[i].C) one *= left;
    });
    if (p.open && d == 3) exchange(time);
}

/* Where the box is open there is a density outside too. An amount comes and goes only as whole cells: what the places of the cells are short of it is
added up from each to the next, and where that makes one, one comes there, at rest with what is outside; where there is one too many, it goes. */
void Cells::exchange(double time)
{
    Parts& p = *own;
    p.over.resize(p.N, 0);
    const int d = p.d;
    const long size = p.lattice();
    std::vector<double> part(p.N);
    std::vector<Vector> at(p.N);
    p.each(p.N, [&](long i)
    {
        double rate = 0, rho = 0;
        at[i] = p.cells[i].x;
        p.about(at[i], p.n, [&](long q, double w) { const double r = w * p.pull[q]; if (r > 0 && !std::isnan(p.dense[q])) rate += r, rho += r * p.dense[q]; });
        part[i] = rate > 1e-9 ? -std::expm1(-time * rate) * (rho / rate * p.room[i] / p.amount - 1) : 0;
    });
    double widest = 0;
    for (const double r : p.room) widest = std::max(widest, std::pow(r, 1.0 / d));
    p.sort(at, 2 * widest);
    std::vector<char> goes = p.over;            // what has gone out is gone, and does not come in at the other side
    std::vector<Parts::Cell> come;
    std::vector<double> has;
    for (const int i : p.order)
    {
        if (part[i] == 0 || goes[i]) continue;
        p.owed += part[i];
        if (p.owed < -1 && part[i] < 0) { goes[i] = 1, p.owed += 1; continue; }
        if (!(p.owed > 1 && part[i] > 0)) continue;
        // beside it, where the others are farthest
        const double side = std::pow(p.room[i], 1.0 / d);
        double best = 0;
        Vector to = at[i];
        for (int k = 0; k < (d == 2 ? 12 : 26); k++)
        {
            Vector one = at[i];
            if (d == 2) one[0] += 0.7 * side * std::cos(SIDE * k / 12), one[1] += 0.7 * side * std::sin(SIDE * k / 12);
            else
            {
                const int c = k < 13 ? k : k + 1, way[3] = {c / 9 - 1, c / 3 % 3 - 1, c % 3 - 1};
                const double far = std::sqrt(static_cast<double>(way[0] * way[0] + way[1] * way[1] + way[2] * way[2]));
                for (int a = 0; a < 3; a++) one[a] += 0.7 * side * way[a] / far;
            }
            if (!p.bodies.empty() && p.deepest(one) > -0.4) continue;
            double least = 1e300;
            const auto far = [&](const Vector& two) { double s = 0; for (int a = 0; a < d; a++) s += std::pow(nearest(one[a] - two[a]), 2); least = std::min(least, s); };
            p.round_about(one, [&](int j) { far(at[j]); });
            for (const Parts::Cell& c : come) far(c.x);
            if (least > best) best = least, to = one;
        }
        if (!(best > 0.1 * side * side)) continue;
        Parts::Cell c{};
        double rate = 0, heat = 0, warms = 0;
        p.about(to, p.n, [&](long q, double w)
        {
            const double r = w * p.pull[q];
            if (!(r > 0)) return;
            rate += r;
            for (int a = 0; a < d; a++) c.u[a] += r * p.velocity[a * size + q];
            if (!std::isnan(p.given[q])) heat += r * p.given[q], warms += r;
        });
        if (!(rate > 1e-9)) continue;
        heat = warms > 0 ? heat / warms : law.heat;
        for (int a = 0; a < d; a++) c.x[a] = wrapped(to[a]), c.u[a] /= rate, c.S[a * 4] = std::pow(WIDTH * side, 2), c.T[a * 4] = heat;
        c.within = heat;
        come.push_back(c), has.push_back(0.6 * p.room[i]), p.owed -= 1;
    }
    p.owed = std::clamp(p.owed, -2.0, 2.0);
    if (come.empty() && std::find(goes.begin(), goes.end(), 1) == goes.end()) return;
    long k = 0;
    for (long i = 0; i < p.N && d == 2; i++) if (!goes[i]) p.site[k] = p.site[i], p.lift[k] = p.lift[i], k++;
    k = 0;
    for (long i = 0; i < p.N; i++) if (!goes[i]) p.cells[k] = p.cells[i], p.room[k] = p.room[i], p.share[k] = p.share[i], k++;
    p.cells.resize(k), p.room.resize(k), p.share.resize(k, 0.0);
    p.cells.insert(p.cells.end(), come.begin(), come.end()), p.room.insert(p.room.end(), has.begin(), has.end()), p.share.resize(p.cells.size(), 0.0);
    p.N = static_cast<long>(p.cells.size()), p.over.assign(p.N, 0);
    if (d == 2)
    {
        double mean = 0;
        for (long i = 0; i < k; i++) mean += p.lift[i] / k;
        p.site.resize(k), p.lift.resize(k);
        for (const Parts::Cell& c : come) p.site.push_back(c.x), p.lift.push_back(mean);
        p.divide(true);
    }
}

void Cells::sides(const double* what, int count)
{
    Parts& p = *own;
    p.sides = {};
    for (int i = 0; i < count; i++, what += 10)
    {
        Parts::Side& s = p.sides[what[0] > 0][what[1] > 0];
        s.open = true, s.at = what[2];
        s.doors.push_back({what[3], what[4], {what[5], what[6]}, what[7], what[8], what[9] > 0});
    }
    for (int a = 0; a < 2; a++) p.ends[a] = p.sides[a][0].open || p.sides[a][1].open;
    p.stale = true;
}

void Cells::ends(int axes)
{
    for (int a = 0; a < 3; a++) own->ends[a] = axes >> a & 1;
}

/* D of flow.h, of the variances of the cells: A = - (1/m) sum_j k_ij (q_j - q_i), k_ij what rho Theta lets through between two that lie over each other. */
void Cells::cut(double time)
{
    Parts& p = *own;
    if (!law.cut) return;
    const int d = p.d;
    const long N = p.N;
    std::vector<Vector> at(N);
    p.each(N, [&](long i) { at[i] = p.cells[i].x; });
    if (d == 3) p.rooms(at, nullptr);
    else if (p.stale) p.divide(true), p.stale = false;
    double widest = 0;
    for (const double r : p.room) widest = std::max(widest, WIDTH * std::pow(r, 1.0 / d));
    p.sort(at, 1.2 * REACH * widest);
    static const double whole[2] = {Parts::integral(2), Parts::integral(3)};
    std::vector<std::vector<std::pair<int, double>>> near(N);
    p.each(N, [&](long i)
    {
        double heat = 0;
        for (int a = 0; a < d; a++) heat += p.cells[i].T[a * 4] / d;
        if (d == 2)                             // over the edge between two parts
        {
            for (int s = 0; s < p.besides[i]; s++)
            {
                const Parts::Beside& b = p.beside[i * Parts::MOST_BESIDE + s];
                const Parts::Beside* o = p.beside.data() + static_cast<long>(b.which) * Parts::MOST_BESIDE;
                double over = 0;
                for (int e = 0; e < p.besides[b.which]; e++) if (o[e].which == i) over = std::min(b.long_, o[e].long_);
                if (!(over > 0)) continue;
                const double other = 0.5 * (p.cells[b.which].T[0] + p.cells[b.which].T[4]);
                near[i].emplace_back(b.which, 0.5 * (p.amount / p.room[i] * heat + p.amount / p.room[b.which] * other) * over / std::hypot(b.x, b.y));
            }
            return;
        }
        p.round_about(at[i], [&](int j)
        {
            if (j == i) return;
            double square = 0, other = 0;
            for (int a = 0; a < d; a++) square += std::pow(nearest(at[i][a] - at[j][a]), 2), other += p.cells[j].T[a * 4] / d;
            const double w = 1.2 * WIDTH * std::pow(0.5 * (p.room[i] + p.room[j]), 1.0 / d), g = Parts::explains(square, w) / (whole[d - 2] * (d == 2 ? w * w : w * w * w));
            if (g > 0) near[i].emplace_back(j, 0.5 * (p.amount / p.room[i] * heat + p.amount / p.room[j] * other) * 2 * p.room[i] * p.room[j] * g / (w * w));
        });
    });
    const double amount = p.amount;
    const auto apply = [&](const double* in, double* out)
    {
        p.each(N, [&](long i)
        {
            double sum = 0;
            for (const auto& [j, k] : near[i]) sum += k * (in[i] - in[j]);
            out[i] = 0.5 * sum / amount;
        });
    };
    const auto product = [&](const double* a, const double* b)
    {
        std::vector<double> sums(p.crew.size);
        p.runs(N, [&](long from, long to, int thread) { double s = 0; for (long i = from; i < to; i++) s += a[i] * b[i]; sums[thread] = s; });
        return std::accumulate(sums.begin(), sums.end(), 0.0);
    };
    p.directions.reserve(MOST_DIRECTIONS + 2);
    const auto direction = [&](std::size_t i) -> double*
    {
        while (p.directions.size() <= i) p.directions.emplace_back();
        p.directions[i].resize(N);
        return p.directions[i].data();
    };
    turns = 0;
    double large = 0;
    for (int pass = 0; pass < 2; pass++)
        for (int s = 0; s < pairs + (inner > 0); s++)
        {
            const bool within = s == pairs;
            const auto value = [&](long i) -> double
            {
                if (within) return p.cells[i].within;
                for (int a = 0; a < d; a++) for (int b = a; b < d; b++) if (flowfield::at(d, a, b) == s) return p.cells[i].T[a * 3 + b];
                return 0;
            };
            double* const v = direction(0);
            p.each(N, [&](long i) { v[i] = value(i); });
            double mean = 0;
            for (long i = 0; i < N; i++) mean += v[i] / N;
            p.each(N, [&](long i) { v[i] -= mean; });
            const double norm = std::sqrt(product(v, v));
            if (!pass) { large = std::max(large, norm); continue; }
            if (norm <= 1e-14 * std::sqrt(static_cast<double>(N)) * law.heat || norm <= 1e-3 * law.close * large) continue;
            const auto f = [&](double a)
            {
                a = std::max(a, 0.0);
                return std::exp(-time * (within ? a / (1 / law.tau + std::sqrt(2 * a)) : 2 * a / (1 / law.tau + std::sqrt(3 * a))));
            };
            p.each(N, [&](long i) { v[i] /= norm; });
            const std::vector<double> weight = through(direction, apply, product, [&](auto&& act) { p.runs(N, act); }, f, std::min(1.0, law.close * large / norm), turns);
            p.each(N, [&](long i)
            {
                double sum = 0;
                for (std::size_t k = 0; k < weight.size(); k++) sum += weight[k] * p.directions[k][i];
                sum = norm * sum + mean;
                Parts::Cell& c = p.cells[i];
                if (within) { c.within = sum; return; }
                for (int a = 0; a < d; a++) for (int b = a; b < d; b++) if (flowfield::at(d, a, b) == s) c.T[a * 3 + b] = c.T[b * 3 + a] = sum;
            });
        }
}

/* As Gas::drive, of the widest motions that the cells make together. */
void Cells::drive(double time)
{
    Parts& p = *own;
    if (!(law.power > 0)) return;
    const int d = p.d, most = static_cast<int>(law.reach);
    std::vector<std::array<int, 3>> waves;
    for (int a = -most; a <= most; a++)
        for (int b = -most; b <= most; b++)
            for (int c = d == 3 ? -most : 0; c <= (d == 3 ? most : 0); c++)
                if (a * a + b * b + c * c <= law.reach * law.reach && (a > 0 || (a == 0 && (b > 0 || (b == 0 && c > 0))))) waves.push_back({a, b, c});
    std::vector<double> cosine(p.N), sine(p.N);
    std::vector<Vector> push(p.N, {0, 0, 0});
    for (const auto& k : waves)
    {
        double sums[6] = {};
        for (long i = 0; i < p.N; i++)
        {
            const double turn = k[0] * p.cells[i].x[0] + k[1] * p.cells[i].x[1] + k[2] * p.cells[i].x[2];
            cosine[i] = std::cos(turn), sine[i] = std::sin(turn);
            for (int a = 0; a < d; a++) sums[a * 2] += 2 * p.cells[i].u[a] * cosine[i] / p.N, sums[a * 2 + 1] += 2 * p.cells[i].u[a] * sine[i] / p.N;
        }
        p.each(p.N, [&](long i) { for (int a = 0; a < d; a++) push[i][a] += sums[a * 2] * cosine[i] + sums[a * 2 + 1] * sine[i]; });
    }
    double mean[3] = {}, along = 0, square = 0;
    const double part = p.amount / std::pow(SIDE, d);
    for (const Vector& one : push) for (int a = 0; a < d; a++) mean[a] += one[a] / p.N;
    for (long i = 0; i < p.N; i++)
        for (int a = 0; a < d; a++) push[i][a] -= mean[a], along += part * p.cells[i].u[a] * push[i][a], square += part * push[i][a] * push[i][a];
    if (!(square > 0)) return;
    const double by = (std::sqrt(along * along + 2 * square * law.power * time) - along) / square;
    p.each(p.N, [&](long i) { for (int a = 0; a < d; a++) p.cells[i].u[a] += by * push[i][a]; });
}

void Cells::step(double dt, int count)
{
    Parts& p = *own;
    const int d = p.d;
    const auto relax = [&](double time) { p.all([&](double* is, long) { state.relax(is, time); }); };
    cut(0.5 * dt);
    for (int i = 0; i < count; i++)
    {
        drive(dt);
        if (d == 3) relax(0.5 * dt);
        held(0.5 * dt);
        double left = dt;
        for (int part = 0; left > 1e-12 * dt; part++)
        {
            if (part == 1000) throw std::runtime_error("the fluid is too hot for its cells");
            const double most = 1.3 * longest_step(), now = left <= most ? left : std::min(most, 0.5 * left);
            p.go(now);
            if (d == 2) p.round_off(now);
            left -= now;
        }
        held(0.5 * dt);
        if (d == 3) relax(0.5 * dt);
        cut(i + 1 < count ? dt : 0.5 * dt);
    }
}

/* So long that no cell flies apart by more than a part of it. How fast it goes itself does not matter. */
double Cells::longest_step()
{
    Parts& p = *own;
    double most = 0;
    for (long i = 0; i < p.N; i++)
    {
        double heat = 0, slope = 0;
        const Matrix one = inverse(p.d, p.cells[i].S);
        for (int a = 0; a < p.d; a++)
        {
            heat += p.cells[i].T[a * 4] / p.d;
            for (int b = 0; b < p.d; b++) { double k = 0; for (int e = 0; e < p.d; e++) k += one[a * 3 + e] * p.cells[i].C[e * 3 + b]; slope += k * k; }
        }
        const double fast = std::sqrt(heat) / (FLIGHT * std::pow(p.room[i], 1.0 / p.d)) + 2 * std::sqrt(slope);
        most = fast > most || std::isnan(fast) ? fast : most;
    }
    double dt = 1 / most;
    for (const Parts::Body& b : p.bodies)       // nor does a wall go through one
        dt = std::min(dt, 0.25 * p.even / std::max(1e-9, std::sqrt(b.v[0] * b.v[0] + b.v[1] * b.v[1] + b.v[2] * b.v[2]) + std::abs(b.spin) * 0.25 * SIDE));
    return std::min(dt, p.d == 2 ? 16 * law.tau : law.tau);
}

void Cells::kick(const double* momentum)
{
    Parts& p = *own;
    const int d = p.d;
    const long size = p.lattice();
    double wanted[3] = {}, got[3] = {};
    std::vector<Vector> push(p.N, {0, 0, 0});
    p.each(p.N, [&](long i) { for (int a = 0; a < d; a++) push[i][a] = p.room[i] * p.line(momentum + a * size, p.cells[i].x) / p.amount; });
    for (int a = 0; a < d; a++)
    {
        for (long q = 0; q < size; q++) wanted[a] += momentum[a * size + q] * std::pow(p.even, d) / p.amount;
        for (const Vector& one : push) got[a] += one[a];
    }
    p.each(p.N, [&](long i) { for (int a = 0; a < d; a++) p.cells[i].u[a] += push[i][a] + (wanted[a] - got[a]) / p.N; });
}

void Cells::push(double* out)
{
    for (int i = 0; i < law.dimensions; i++)
    {
        out[i] = 0;
        for (Vector& one : own->pushed) out[i] += one[i], one[i] = 0;
    }
}

/* The sum of the Gaussians, and the mean and the variance of the velocities in it. A wall shows those before it, the other way round. */
void Cells::get(double* density, double* u, double* gradient, double* theta)
{
    Parts& p = *own;
    const int d = p.d, n = p.n;
    if (d == 2) return p.show_plane(density, u, gradient, theta);
    struct One { Vector x, u; Matrix S1, K, T; double most; };
    std::vector<One> all(p.N);
    double widest = 0;
    p.each(p.N, [&](long i)
    {
        const Parts::Cell& c = p.cells[i];
        One& o = all[i];
        o.x = c.x, o.u = c.u, o.S1 = inverse(d, c.S), o.T = c.T, o.K = Matrix{};
        for (int a = 0; a < d; a++) for (int b = 0; b < d; b++) for (int e = 0; e < d; e++) o.K[a * 3 + b] += o.S1[a * 3 + e] * c.C[e * 3 + b];
        o.most = p.amount / std::sqrt(std::pow(SIDE, d) * determinant(d, c.S));
    });
    for (const Parts::Cell& c : p.cells) for (int a = 0; a < d; a++) widest = std::max(widest, c.S[a * 4]);
    const double reach = 3.7 * std::sqrt(widest);
    std::vector<Vector> at(p.N);
    p.each(p.N, [&](long i) { at[i] = p.cells[i].x; });
    p.sort(at, reach);
    const long size = p.lattice();
    p.each(size, [&](long q)
    {
        Vector here = {0, 0, 0}, there, wall = {0, 0, 0};
        long rest = q;
        for (int a = d - 1; a >= 0; a--) here[a] = (rest % n) * p.even, rest /= n;
        double rho = 0, v[3] = {}, vv[9] = {}, L[9] = {};
        const auto look = [&](const Vector& from, bool turned)
        {
            p.round_about(from, [&](int j)
            {
                const One& o = all[j];
                double r[3] = {}, power = 0, w[3];
                for (int a = 0; a < d; a++) r[a] = nearest(from[a] - o.x[a]);
                for (int a = 0; a < d; a++) for (int b = 0; b < d; b++) power += r[a] * o.S1[a * 3 + b] * r[b];
                if (power > 16) return;
                const double g = o.most * std::exp(-0.5 * power);
                rho += g;
                for (int b = 0; b < d; b++)
                {
                    w[b] = o.u[b];
                    for (int a = 0; a < d; a++) w[b] += r[a] * o.K[a * 3 + b];
                    if (turned) w[b] = 2 * wall[b] - w[b];
                    v[b] += g * w[b];
                }
                for (int a = 0; a < d; a++) for (int b = 0; b < d; b++) vv[a * 3 + b] += g * (w[a] * w[b] + o.T[a * 3 + b]), L[a * 3 + b] += g * o.K[b * 3 + a];
            });
        };
        look(here, false);
        if (!p.bodies.empty() && p.mirrored(here, there, &wall)) look(there, true);
        const bool wet = rho > 1e-6;
        if (density) density[q] = wet ? rho : 1;
        for (int a = 0; a < d; a++) { v[a] = wet ? v[a] / rho : 0; if (u) u[a * size + q] = v[a]; }
        for (int a = 0; a < d; a++)
            for (int b = 0; b < d; b++)
            {
                if (gradient) gradient[(a * d + b) * size + q] = wet ? L[a * 3 + b] / rho : 0;
                if (theta && b >= a) theta[flowfield::at(d, a, b) * size + q] = wet ? vv[a * 3 + b] / rho - v[a] * v[b] : (a == b) * law.heat;
            }
    });
}

CellsMeasure Cells::measure()
{
    Parts& p = *own;
    const int d = p.d;
    const double part = p.amount / std::pow(SIDE, d), sound = 1 + 2.0 / (d + inner);
    double wet = 0;
    for (const double r : p.room) wet += r;
    CellsMeasure m;
    for (long i = 0; i < p.N; i++)
    {
        const Parts::Cell& c = p.cells[i];
        const Matrix one = inverse(d, c.S);
        double L[9] = {}, t[6], square = 0, heat = 0, slope = 0, exchange = 0, strain = 0, spin = 0;
        for (int a = 0; a < d; a++) for (int b = 0; b < d; b++) for (int e = 0; e < d; e++) L[b * 3 + a] += one[a * 3 + e] * c.C[e * 3 + b];
        for (int a = 0; a < d; a++)
        {
            square += c.u[a] * c.u[a], heat += c.T[a * 4];
            for (int b = 0; b < d; b++)
            {
                slope += c.C[b * 3 + a] * L[a * 3 + b], exchange -= c.T[a * 3 + b] * L[a * 3 + b];
                strain += std::pow(0.5 * (L[a * 3 + b] + L[b * 3 + a]), 2), spin += 0.5 * std::pow(L[a * 3 + b] - L[b * 3 + a], 2);
                if (b >= a) t[at(d, a, b)] = c.T[a * 3 + b];
            }
            m.kept[1 + a] += part * c.u[a];
        }
        const double least = least_of(d, t), whole = determinant(d, c.T), rho = p.amount / p.room[i], room = p.room[i] / wet, evenly = (heat + inner * c.within) / (d + inner);
        m.motion += 0.5 * part * (square + slope), m.warmth += 0.5 * part * (heat + inner * c.within);
        m.information += part * ((least > 0 ? 0.5 * std::log(whole) : 0) + (inner ? 0.5 * inner * std::log(c.within) : 0) - std::log(rho));
        m.exchange += part * exchange, m.strain += strain * room, m.spin += spin * room;
        m.least_heat = std::min(m.least_heat, heat / d), m.most_heat = std::max(m.most_heat, heat / d);
        m.most_speed = std::max(m.most_speed, std::sqrt(square)), m.most_strain = std::max(m.most_strain, std::sqrt(strain));
        m.broken += !(least > 0) * room;
        m.least_density = std::min(m.least_density, rho), m.most_density = std::max(m.most_density, rho);
        m.mach = std::max(m.mach, std::sqrt(square / (sound * evenly)));
        if (std::isnan(square + heat)) m.motion = std::nan("");
    }
    m.kept[0] = part * p.N, m.uneven = p.uneven;
    return m;
}

} // namespace flowfield
