#include "cells.h"
#include "cells_card.h"
#include "net_card.h"
#include "diagonals.h"
#include "lanes.h"
#include "polygon.h"
#include "solid.h"

#include <array>
#include <functional>
#include <utility>
#include <numeric>
#include <stdexcept>

namespace flowfield {
namespace {

using m00nny::device::Crew;

constexpr double SIDE = 6.283185307179586476925;
constexpr double FLIGHT = 0.2;                  // of a cell, that its velocities take it in a step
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

/* As std::hypot, which takes ten times as long to be right for numbers that are none here. */
inline double length_of(double x, double y, double z = 0) { return std::sqrt(x * x + y * y + z * z); }

} // namespace

struct Cells::Parts
{
    struct Cell
    {
        Vector x, u;
        Matrix S, C, T;                         // T: Theta about the slope of the velocity, so Theta = T + C^T S^-1 C
        double within;                          // the heat of what turns in a molecule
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
    Crew crew;
    long N = 0;
    double amount = 0;                          // of every cell
    std::vector<Cell> cells;
    std::vector<double> room;
    std::vector<Body> bodies;
    int fine = 1;
    std::vector<int> bin, order;
    std::vector<long> bins;
    int along = 0;
    std::vector<Vector> pushed;
    std::vector<double> pull, velocity, given, dense;       // of hold(), on the lattice
    bool holds = false;
    std::array<bool, 3> ends = {false, false, false};       // the axes on which the box does not go on at the other side
    double uneven = 0;
    std::vector<std::vector<double>> directions;
    std::vector<std::vector<double>> sums;
    std::unique_ptr<CellsCard> card;            // where the gas is dealt out, if not here
    std::unique_ptr<NetCard> over_card;         // where what goes over the edges is found, if not here

    Parts(const State& state, int threads)
        : state(state), n(state.law.grid), d(state.d), inner(state.law.newton ? 0 : state.inner), even(SIDE / n), crew(threads), pushed(crew.size, {0, 0, 0}), sums(crew.size)
    {
    }

    /* Many loops with little to do in each: for a few cells the threads would wait for each other longer than they work. */
    bool light = false;
    struct Lightly { bool &is, was; explicit Lightly(Parts& p) : is(p.light), was(std::exchange(p.light, true)) {} ~Lightly() { is = was; } };

    template <typename F>
    void runs(long count, F&& act)
    {
        if (light && count < 16384)
        {
            if constexpr (std::is_invocable_v<F, long, long, int>) act(0, count, 0);
            else act(0, count);
            return;
        }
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
    // ── walls ──

    double deep(const Body& b, const Vector& at, Vector* up = nullptr) const
    {
        Vector here = {0, 0, 0};
        const double c = std::cos(b.angle), s = std::sin(b.angle);
        for (int a = 0; a < d; a++) here[a] = nearest(at[a] - b.now[a]);
        const double x = here[0], y = here[1];
        here[0] = b.about[0] + c * x + s * y, here[1] = b.about[1] + c * y - s * x;
        if (d == 3) here[2] += b.about[2];
        for (int a = 0; a < d; a++) if (ends[a]) here[a] = std::min(wrapped(here[a]), SIDE - even / fine);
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

#include "common.inl"
#include "plane.inl"
#include "space.inl"
#include "across.inl"

    bool nets = true;                           // they give each other what goes over their edges (across.inl); else what has flown is dealt out anew
    void go(double time) { if (nets) go_across(time); else if (d == 2) go_plane(time); else go_space(time); }
    void divide_all() { if (bare) strung = false, stale = true; bare = false; if (d == 2) divide(true); else divide_space(true); stale = false; }

    /* change(rho, u, T .. as State has them, cell) of every cell, of what its velocities are about their slope. */
    template <typename F>
    void all(F&& change)
    {
        each(N, [&](long i)
        {
            Cell& c = cells[i];
            double is[MOST_VALUES] = {};
            is[0] = amount * loaded(i) / room[i];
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

Cells::Cells(const Law& law, int inner, int threads, const std::string& device, bool single, bool dealt)
    : state(law, inner), law(state.law), inner(inner), pairs(state.pairs)
{
    if (law.dimensions != 2 && law.dimensions != 3) throw std::invalid_argument("a gas has 2 or 3 dimensions");
    if (law.newton || (law.order != 2 && dealt)) throw std::invalid_argument("a cell is a Gaussian: its velocities have a mean and a variance, and nothing after them");
    if (law.grid < 8) throw std::invalid_argument("there are too few cells");
    if (!(law.tau > 0) || !(law.heat > 0) || inner < 0 || !(law.power >= 0)) throw std::invalid_argument("tau and heat are above 0, and power not below");
    own = std::make_unique<Parts>(state, threads), own->nets = !dealt;
    if (device != "cpu" && !dealt) own->over_card = std::make_unique<NetCard>(state, device, single, SIDE);
    else if (device != "cpu") own->card = std::make_unique<CellsCard>(device, single, law.dimensions, law.dimensions == 2 ? 16 : 29, SIDE);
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
    if (p.stale || p.bare) p.divide_all(), rooms.assign(p.room.begin(), p.room.end());
    if (p.d != 2) return p.lines_space(edges);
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
                        const bool ends_ = p.ends[a];     // where the box ends, what is beyond is no way out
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
    else p.lay_ground_space();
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
    p.cells.assign(p.N, {}), p.room.assign(p.N, std::pow(p.even, d));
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
    p.each(p.N, [&](long i) { if (!p.bodies.empty()) p.out(p.cells[i].x, 0.3); });
    const std::vector<double> laid = density ? std::vector<double>(density, density + size) : std::vector<double>(size, 1.0);
    p.strung = false, p.load.clear(), p.aimed.clear();
    p.beyond.assign(p.N * p.thirds(), 0.0);
    if (d == 2) p.lay_plane(laid);
    else p.lay_space(laid);
    p.each(p.N, [&](long i)
    {
        Parts::Cell& c = p.cells[i];
        const double wide = 0.3 * std::pow(p.room[i], 1.0 / d);
        for (int a = 0; a < d; a++) c.x[a] = p.ends[a] ? c.x[a] : wrapped(c.x[a]);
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
        Contents m;
        Solid body;
        for (long e = p.shapes_of[i]; e < p.shapes_of[i + 1]; e++) p.pools[p.shapes[e].pool].get(p.shapes[e], body), m.add(body);
        if (!(m.one() > 0)) return;
        const Matrix was = c.C;
        const double size_ = c.S[0];
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) c.S[a * 3 + b] = m.xx(a, b) / m.one() - m.x(a) * m.x(b) / (m.one() * m.one());
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) { c.C[a * 3 + b] = 0; for (int e = 0; e < 3; e++) c.C[a * 3 + b] += c.S[a * 3 + e] * was[e * 3 + b] / size_; }
    });
}

void Cells::carry(const Cells& from)
{
    if (from.law.grid != law.grid || from.law.dimensions != law.dimensions) throw std::invalid_argument("the lattices are not the same");
    Parts& p = *own;
    const Parts& o = *from.own;
    p.N = o.N, p.amount = o.amount, p.cells = o.cells, p.room = o.room, p.load = o.load, p.leaning = o.leaning;
    p.site = o.site, p.lift = o.lift, p.turned = o.turned, p.stale = true, p.metric = o.metric, p.leans = o.leans, p.ups = o.ups, p.extent = o.extent, p.reach = o.reach, p.trust = o.trust, p.longs = o.longs;
    p.bodies = o.bodies, p.fine = o.fine, p.ground = o.ground, p.strung = false;
    if (from.law.order == law.order) p.beyond = o.beyond;
    else p.beyond.assign(p.N * p.thirds(), 0.0);
    if (inner && !o.inner)
        for (Parts::Cell& c : p.cells) { c.within = 0; for (int a = 0; a < p.d; a++) c.within += c.T[a * 4] / p.d; }
}

void Cells::hold(const double* rate, const double* velocity, const double* heat, const double* density)
{
    Parts& p = *own;
    const long size = p.lattice();
    p.holds = rate != nullptr;
    if (rate) p.pull.assign(rate, rate + size), p.velocity.assign(velocity, velocity + size * p.d), p.given.assign(heat, heat + size), p.dense.assign(density, density + size);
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
}

void Cells::sides(const double* what, int count)
{
    Parts& p = *own;
    p.sides = {};
    for (int i = 0; i < count; i++, what += 11)
    {
        Parts::Side& s = p.sides[static_cast<int>(what[0])][what[1] > 0];
        s.open = true, s.at = what[2];
        s.doors.push_back({what[3], what[4], {what[5], what[6], what[7]}, what[8], what[9], what[10] > 0});
    }
    for (int a = 0; a < 3; a++) p.ends[a] = p.sides[a][0].open || p.sides[a][1].open;
    p.stale = true;
}

void Cells::lean(bool how) { own->leaning = how; }

/* D of flow.h, of the variances of the cells: A = - (1/m) sum_j k_ij (q_j - q_i), k_ij what rho Theta lets through between two that lie over each other. */
void Cells::cut(double time)
{
    Parts& p = *own;
    if (!law.cut) return;
    const int d = p.d;
    const long N = p.N;
    if (p.stale) p.divide_all();
    const Parts::Lightly alone(p);
    std::vector<std::vector<std::pair<int, double>>> near(N);
    const auto warm = [&](long i) { double heat = 0; for (int a = 0; a < d; a++) heat += p.cells[i].T[a * 4] / d; return p.amount * p.loaded(i) / p.room[i] * heat; };
    p.each(N, [&](long i)                       // over the edge or the face between two parts
    {
        for (int s = 0; s < p.besides[i]; s++)
        {
            const Parts::Beside& b = p.beside[i * Parts::MOST_BESIDE + s];
            const Parts::Beside* o = p.beside.data() + static_cast<long>(b.which) * Parts::MOST_BESIDE;
            double over = 0, way = 0;
            for (int e = 0; e < p.besides[b.which]; e++) if (o[e].which == i) over = std::min(b.long_, o[e].long_);
            if (!(over > 0)) continue;
            const double n[3] = {b.x, b.y, b.z};
            for (int a = 0; a < d; a++) way += p.apart(a, p.cells[b.which].x[a] - p.cells[i].x[a]) * n[a];
            near[i].emplace_back(b.which, 0.5 * (warm(i) + warm(b.which)) * over / std::max(0.25 * p.even, std::abs(way) / length_of(n[0], n[1], n[2])));
        }
    });
    const double amount = p.amount;
    const auto apply = [&](const double* in, double* out)
    {
        p.each(N, [&](long i)
        {
            double sum = 0;
            for (const auto& [j, k] : near[i]) sum += k * (in[i] - in[j]);
            out[i] = (p.nets ? 1 : 0.5) * sum / (amount * p.loaded(i));      // what is dealt out anew is mixed by that as much again
        });
    };
    const auto product = [&](const double* a, const double* b)
    {
        std::vector<double> sums(p.crew.size);
        p.runs(N, [&](long from, long to, int thread) { double s = 0; for (long i = from; i < to; i++) s += p.loaded(i) * a[i] * b[i]; sums[thread] = s; });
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
    // of the last cumulants that are followed
    const int more_ = p.thirds(), ends_ = more_ ? state.ladder.fields - state.ladder.first[law.order] : pairs;
    p.beyond.resize(N * more_);
    double large = 0;
    for (int pass = 0; pass < 2; pass++)
        for (int s = 0; s < ends_ + (inner > 0); s++)
        {
            const bool within = s == ends_;
            const auto value = [&](long i) -> double
            {
                if (within) return p.cells[i].within;
                if (more_) return p.beyond[i * more_ + more_ - ends_ + s];
                for (int a = 0; a < d; a++) for (int b = a; b < d; b++) if (flowfield::at(d, a, b) == s) return p.cells[i].T[a * 3 + b];
                return 0;
            };
            double* const v = direction(0);
            p.each(N, [&](long i) { v[i] = value(i); });
            double mean = 0, whole = 0;
            for (long i = 0; i < N; i++) mean += p.loaded(i) * v[i], whole += p.loaded(i);
            mean /= whole;
            p.each(N, [&](long i) { v[i] -= mean; });
            const double norm = std::sqrt(product(v, v));
            if (!pass) { large = std::max(large, norm); continue; }
            if (norm <= 1e-14 * std::sqrt(static_cast<double>(N)) * std::pow(law.heat, 0.5 * law.order) || norm <= 1e-3 * law.close * large) continue;
            const auto f = [&](double a)
            {
                a = std::max(a, 0.0);
                return std::exp(-time * (within ? a / (1 / law.tau + std::sqrt(2 * a)) : law.order * a / (1 / law.tau + std::sqrt((law.order + 1) * a))));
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
                if (more_) { p.beyond[i * more_ + more_ - ends_ + s] = sum; return; }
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
            for (int a = 0; a < d; a++) sums[a * 2] += 2 * p.loaded(i) * p.cells[i].u[a] * cosine[i] / p.N, sums[a * 2 + 1] += 2 * p.loaded(i) * p.cells[i].u[a] * sine[i] / p.N;
        }
        p.each(p.N, [&](long i) { for (int a = 0; a < d; a++) push[i][a] += sums[a * 2] * cosine[i] + sums[a * 2 + 1] * sine[i]; });
    }
    double mean[3] = {}, along = 0, square = 0;
    const double part = p.amount / std::pow(SIDE, d);
    double whole = 0;
    for (long i = 0; i < p.N; i++) whole += p.loaded(i);
    for (long i = 0; i < p.N; i++) for (int a = 0; a < d; a++) mean[a] += p.loaded(i) * push[i][a] / whole;
    for (long i = 0; i < p.N; i++)
        for (int a = 0; a < d; a++) push[i][a] -= mean[a], along += part * p.loaded(i) * p.cells[i].u[a] * push[i][a], square += part * p.loaded(i) * push[i][a] * push[i][a];
    if (!(square > 0)) return;
    const double by = (std::sqrt(along * along + 2 * square * law.power * time) - along) / square;
    p.each(p.N, [&](long i) { for (int a = 0; a < d; a++) p.cells[i].u[a] += by * push[i][a]; });
}

void Cells::step(double dt, int count)
{
    Parts& p = *own;
    const int d = p.d;
    cut(0.5 * dt);
    for (int i = 0; i < count; i++)
    {
        drive(dt);
        held(0.5 * dt);
        double left = dt;
        for (int part = 0; left > 1e-12 * dt; part++)
        {
            if (part == 1000) throw std::runtime_error("the fluid is too hot for its cells");
            const double most = 1.3 * longest_step(), now = left <= most ? left : std::min(most, 0.5 * left);
            p.go(now);
            p.round_off(now);
            left -= now;
        }
        held(0.5 * dt);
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
        double through = 0;
        if (p.nets && p.stands()) for (int a = 0; a < p.d; a++) through += p.cells[i].u[a] * p.cells[i].u[a];
        const double fast = (std::sqrt(heat) + std::sqrt(through / 3)) / (FLIGHT * std::pow(p.room[i], 1.0 / p.d)) + 2 * std::sqrt(slope);
        most = fast > most || std::isnan(fast) ? fast : most;
    }
    double dt = (p.nets ? 1.5 * std::min(1.0, 2.34 / state.farthest()) : 1) / most;      // the higher orders carry faster
    for (const Parts::Body& b : p.bodies)       // nor does a wall go through one
        dt = std::min(dt, 0.25 * p.even / std::max(1e-9, std::sqrt(b.v[0] * b.v[0] + b.v[1] * b.v[1] + b.v[2] * b.v[2]) + std::abs(b.spin) * 0.25 * SIDE));
    return std::min({dt, 16 * law.tau, p.beside_walls() / 1.3});
}

void Cells::kick(const double* momentum)
{
    Parts& p = *own;
    const int d = p.d;
    const long size = p.lattice();
    double wanted[3] = {}, got[3] = {};
    std::vector<Vector> push(p.N, {0, 0, 0});
    p.each(p.N, [&](long i) { for (int a = 0; a < d; a++) push[i][a] = p.room[i] * p.line(momentum + a * size, p.cells[i].x) / (p.amount * p.loaded(i)); });
    for (int a = 0; a < d; a++)
    {
        for (long q = 0; q < size; q++) wanted[a] += momentum[a * size + q] * std::pow(p.even, d) / p.amount;
        for (long i = 0; i < p.N; i++) got[a] += p.loaded(i) * push[i][a];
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

void Cells::get(double* density, double* u, double* gradient, double* theta) { own->show(density, u, gradient, theta); }

CellsMeasure Cells::measure()
{
    Parts& p = *own;
    const int d = p.d;
    const double sound = 1 + 2.0 / (d + inner);
    double wet = 0;
    for (const double r : p.room) wet += r;
    CellsMeasure m;
    for (long i = 0; i < p.N; i++)
    {
        const Parts::Cell& c = p.cells[i];
        const double part = p.amount * p.loaded(i) / std::pow(SIDE, d);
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
        m.kept[0] += part;
        const double least = least_of(d, t), whole = determinant(d, c.T), rho = p.amount * p.loaded(i) / p.room[i], room = p.room[i] / wet, evenly = (heat + inner * c.within) / (d + inner);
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
    m.uneven = p.uneven;
    return m;
}

} // namespace flowfield
