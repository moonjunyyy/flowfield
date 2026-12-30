#include "cells.h"
#include "diagonals.h"

#include <array>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace flowfield {
namespace {

using m00nny::device::Crew;

constexpr double SIDE = 6.283185307179586476925;
constexpr double WIDTHS[] = {0.7, 0.65};        // of a cell, in the side of the room it has: in two dimensions, in three
constexpr double REACHES[] = {3.5, 3.2};        // widths, beyond which a Gaussian is not looked at
constexpr double LAID = 0.3;                    // how fast the cells are laid anew, in the speed that carries
constexpr double CLOSED = 3e-5;                 // what the faces of a cell may be open, in the face of an even one
constexpr double DEEP = 4;                      // cells that lie one behind the other in what is solid
constexpr double SAFE = 0.7;                    // of the longest step

using Vector = std::array<double, 3>;

inline double nearest(double x) { return x - SIDE * std::nearbyint(x / SIDE); }
inline double wrapped(double x) { return x - SIDE * std::floor(x / SIDE); }

/* The inverse of a symmetric matrix [3][3]; false: it has none. */
bool inverse(int d, const double* m, double* out)
{
    if (d == 2)
    {
        const double whole = m[0] * m[4] - m[1] * m[1];
        if (!(whole > 1e-12 * (m[0] + m[4]) * (m[0] + m[4]))) return false;
        out[0] = m[4] / whole, out[4] = m[0] / whole, out[1] = out[3] = -m[1] / whole;
        return true;
    }
    const double a = m[4] * m[8] - m[5] * m[5], b = m[2] * m[5] - m[1] * m[8], c = m[1] * m[5] - m[2] * m[4], whole = m[0] * a + m[1] * b + m[2] * c, size = m[0] + m[4] + m[8];
    if (!(whole > 1e-14 * size * size * size)) return false;
    out[0] = a / whole, out[1] = out[3] = b / whole, out[2] = out[6] = c / whole;
    out[4] = (m[0] * m[8] - m[2] * m[2]) / whole, out[5] = out[7] = (m[1] * m[2] - m[0] * m[5]) / whole, out[8] = (m[0] * m[4] - m[1] * m[1]) / whole;
    return true;
}

} // namespace

struct Cells::Parts
{
    struct Face
    {
        int i, j;                               // i is of the fluid, or both are solid
        double r[3], to[3], back[3];            // from i to j; B_i r share_ij, and that of j
        double A[3];
        double near[2];                         // how near j is to i, and i to j: what the Gaussian of the first says there
    };

    const State& state;
    const int n, d, values;
    const double WIDTH, REACH;
    const double even;                          // the side of a cell where all have the same room
    Crew crew;
    long N = 0, M = 0;                          // of the fluid, and in what is solid, which come after them
    std::vector<Vector> x, first_x, goes, spin; // goes: the velocity of the cell
    std::vector<double> width, room, inverse_, heat;        // inverse_: [9] for each
    std::vector<double> kept, first, change;    // [N][values]
    std::vector<double> is;                     // [N][values]
    std::vector<double> slope;                  // [N][values][3]
    std::vector<Vector> laid;
    std::vector<double> often;                  // of each cell: 1 over the time in which it is passed
    std::vector<double> warmed, warmth;         // what a wall of a given heat does to a cell beside it
    std::vector<Face> faces;
    std::vector<double> over;                   // [faces][values]
    std::vector<long> begin;                    // of each cell's faces in `mine`
    std::vector<int> mine;                      // face, or -1 - face where the cell is its j
    std::vector<Vector> far;                    // how the faces of a cell are closed (see close)
    std::vector<int> bin, order;
    std::vector<long> bins;
    int along = 0;                              // bins a side
    double skin = 0, left = 0;                  // how far they may go until they are looked for again
    std::vector<std::array<double, 3>> pushed;
    std::vector<double> pull, velocity, given, density;     // of hold(), on the lattice
    bool holds = false;
    double end, whole = 0;
    double passed = 0, passing = 0;
    bool known = false;                         // the rooms and the faces are those of where the cells are now
    std::vector<std::vector<double>> directions;
    std::vector<double> through_;               // of each face, what D lets through
    std::vector<int> beside;                    // as `mine`: the other cell
    std::vector<double> tie;                    // and the g of close()

    Parts(const State& state, int threads)
        : state(state), n(state.law.grid), d(state.d), values(state.values), WIDTH(WIDTHS[d - 2]), REACH(REACHES[d - 2]), even(SIDE / n), crew(threads), pushed(crew.size, {0, 0, 0}), end(std::exp(-0.5 * REACH * REACH))
    {
        constexpr int many = 4000;              // the integral of what is left of a Gaussian of the width 1
        for (int k = 0; k < many; k++)
        {
            const double q = (k + 0.5) * REACH / many;
            whole += (d == 2 ? SIDE * q : 2 * SIDE * q * q) * (std::exp(-0.5 * q * q) - end * (1 + 0.5 * (REACH * REACH - q * q))) * REACH / many;
        }
    }

    /* act(from, to[, thread]) over runs of `count` things. */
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

    /* The numbers of the lattice about a place: 4 a side (a cubic through them), or 2 (a line). act(index, weight). */
    template <typename F>
    void about(const Vector& at, int wide, F&& act) const
    {
        int from[3] = {0, 0, 0};
        double w[3][4] = {{1}, {1}, {1}};
        for (int a = 0; a < d; a++)
        {
            const double p = wrapped(at[a]) / even, t = p - std::floor(p);
            from[a] = static_cast<int>(std::floor(p)) - (wide == 4);
            if (wide == 2) w[a][0] = 1 - t, w[a][1] = t;
            else w[a][0] = -t * (t - 1) * (t - 2) / 6, w[a][1] = (t + 1) * (t - 1) * (t - 2) / 2, w[a][2] = -(t + 1) * t * (t - 2) / 2, w[a][3] = (t + 1) * t * (t - 1) / 6;
        }
        const auto round = [&](int k) { return static_cast<long>((k % n + n) % n); };
        for (int a = 0; a < wide; a++)
            for (int b = 0; b < wide; b++)
            {
                const long two = round(from[0] + a) * n + round(from[1] + b);
                if (d == 2) act(two, w[0][a] * w[1][b]);
                else for (int c = 0; c < wide; c++) act(two * n + round(from[2] + c), w[0][a] * w[1][b] * w[2][c]);
            }
    }
    double sample(const double* field, const Vector& at, int wide) const
    {
        double sum = 0;
        about(at, wide, [&](long q, double w) { sum += w * field[q]; });
        return sum;
    }

    int bin_of(const Vector& at) const
    {
        int b = 0;
        for (int a = 0; a < d; a++) b = b * along + std::min(static_cast<int>(wrapped(at[a]) / SIDE * along), along - 1);
        return b;
    }
    void sort(double reach)
    {
        const long all = N + M;
        along = std::max(1, std::min(static_cast<int>(SIDE / reach), d == 2 ? 1024 : 128));
        long count = along;
        for (int a = 1; a < d; a++) count *= along;
        bin.resize(all), order.resize(all), bins.assign(count + 1, 0);
        each(all, [&](long i) { bin[i] = bin_of(x[i]); });
        for (long i = 0; i < all; i++) bins[bin[i] + 1]++;
        for (long b = 0; b < count; b++) bins[b + 1] += bins[b];
        std::vector<long> next(bins.begin(), bins.end() - 1);
        for (long i = 0; i < all; i++) order[next[bin[i]]++] = static_cast<int>(i);
    }
    /* act(j) for all in the bins round a place. */
    template <typename F>
    void round_about(const Vector& at, F&& act) const
    {
        int c[3] = {0, 0, 0};
        for (int a = 0; a < d; a++) c[a] = std::min(static_cast<int>(wrapped(at[a]) / SIDE * along), along - 1);
        const int from = along >= 3 ? -1 : 0, to = along >= 3 ? 1 : along - 1;
        for (int a = from; a <= to; a++)
            for (int b = from; b <= to; b++)
                for (int e = d == 3 ? from : 0; e <= (d == 3 ? to : 0); e++)
                {
                    const auto round = [&](int k) { return (k + along) % along; };
                    long k = static_cast<long>(round(c[0] + a)) * along + round(c[1] + b);
                    if (d == 3) k = k * along + round(c[2] + e);
                    for (long s = bins[k]; s < bins[k + 1]; s++) act(order[s]);
                }
    }
    /* A Gaussian of the integral 1 that goes to nothing at REACH, itself and its slope: without that a cell would feel each other one come and go. */
    double gauss(double square, double w) const
    {
        const double q = square / (w * w);
        return (std::exp(-0.5 * q) - end * (1 + 0.5 * (REACH * REACH - q))) / (d == 2 ? whole * w * w : whole * w * w * w);
    }
    /* change(what a cell is, cell) for every cell of the fluid. */
    template <typename F>
    void all(F&& change)
    {
        each(N, [&](long i)
        {
            double what[MOST_VALUES];
            state.read(kept.data() + i * values, what);
            const double amount = what[0];
            what[0] = amount / room[i];
            change(what, i);
            what[0] *= room[i];
            state.keep(what, kept.data() + i * values, 1);
        });
    }
    void close();
};

Cells::Cells(const Law& law, int inner, int threads)
    : state(law, inner), law(state.law), inner(inner), pairs(state.pairs), values(state.values)
{
    if (law.dimensions != 2 && law.dimensions != 3) throw std::invalid_argument("a gas has 2 or 3 dimensions");
    if (law.grid < 8) throw std::invalid_argument("there are too few cells");
    if (!(law.tau > 0) || !(law.heat > 0) || inner < 0 || !(law.power >= 0)) throw std::invalid_argument("tau and heat are above 0, and power not below");
    own = std::make_unique<Parts>(state, threads);
    arrange(nullptr, 1);
    set(nullptr, nullptr, nullptr);
}

Cells::~Cells() = default;

long Cells::fluid() const { return own->N; }
long Cells::solid() const { return own->M; }

void Cells::places(double* fluid, double* width, double* solid) const
{
    const Parts& p = *own;
    for (long i = 0; i < p.N + p.M; i++)
        for (int a = 0; a < p.d; a++) (i < p.N ? fluid + i * p.d : solid + (i - p.N) * p.d)[a] = wrapped(p.x[i][a]);
    std::copy(p.width.begin(), p.width.begin() + p.N, width);
}

/* ── how they are laid ── */

void Cells::arrange(const double* solid, int fine)
{
    Parts& p = *own;
    const int d = p.d, n = p.n;
    std::vector<Vector> at;
    if (d == 2)                                 // the closest way to lay round things: rows that are half a step beside each other
    {
        const double step = p.even * std::sqrt(2 / std::sqrt(3.0));
        const int rows = std::max(2, 2 * static_cast<int>(std::nearbyint(SIDE / (step * std::sqrt(3.0))))), each = std::max(2, static_cast<int>(std::nearbyint(static_cast<double>(n) * n / rows)));
        for (int b = 0; b < rows; b++)
            for (int a = 0; a < each; a++) at.push_back({(a + 0.25 + 0.5 * (b % 2)) * SIDE / each, (b + 0.5) * SIDE / rows, 0});
    }
    else                                        // cubes with one more in their middle
    {
        const int each = std::max(2, static_cast<int>(std::nearbyint(n / std::cbrt(2.0))));
        for (int a = 0; a < each; a++)
            for (int b = 0; b < each; b++)
                for (int c = 0; c < each; c++)
                    for (int half = 0; half < 2; half++) at.push_back({(a + 0.25 + 0.5 * half) * SIDE / each, (b + 0.25 + 0.5 * half) * SIDE / each, (c + 0.25 + 0.5 * half) * SIDE / each});
    }
    // how deep a place lies in what is solid, in sides of a cell: how far it is to the nearest place that is not, or, outside, that is
    const int m = n * fine;
    const long plane = d == 2 ? 1 : static_cast<long>(m) * m, size = static_cast<long>(m) * m * (d == 2 ? 1 : m);
    std::vector<double> depth;
    if (solid)
    {
        const int look = static_cast<int>(DEEP + 2) * fine;
        const double most = look * static_cast<double>(look);
        depth.assign(size, 0.0);
        for (const bool in : {false, true})
        {
            std::vector<double> square(size), next(size);
            p.each(size, [&](long q) { square[q] = (solid[q] > 0.5) == in ? 0 : 2 * most; });
            for (int a = 0; a < d; a++)
            {
                const long step = a == d - 1 ? 1 : a == d - 2 ? m : plane;
                p.each(size, [&](long q)
                {
                    const long at = q / step % m, first = q - at * step;
                    double least = square[q];
                    for (int k = 1; k <= look && k * k < least; k++)
                        least = std::min(least, k * k + std::min(square[first + (at + k) % m * step], square[first + (at - k + m) % m * step]));
                    next[q] = least;
                });
                square.swap(next);
            }
            p.each(size, [&](long q) { if ((solid[q] > 0.5) != in) depth[q] = (in ? -1 : 1) * (std::sqrt(std::min(square[q], most)) - 0.5) / fine; });
        }
    }
    const auto deep = [&](const Vector& here)
    {
        if (!solid) return -1e9;
        double sum = 0;
        int from[3];
        double part[3];
        for (int a = 0; a < d; a++) { const double t = wrapped(here[a]) / SIDE * m; from[a] = static_cast<int>(std::floor(t)), part[a] = t - from[a]; }
        for (int corner = 0; corner < 1 << d; corner++)
        {
            long q = 0;
            double w = 1;
            for (int a = 0; a < d; a++) { const int up = corner >> a & 1; q = q * m + (from[a] + up) % m, w *= up ? part[a] : 1 - part[a]; }
            sum += w * depth[q];
        }
        return sum;
    };
    std::vector<Vector> within;
    p.x.clear();
    for (const Vector& here : at)
    {
        const double lies = deep(here);
        if (lies <= 0) p.x.push_back(here);
        else if (lies < DEEP) within.push_back(here);
    }
    if (p.x.empty()) throw std::invalid_argument("there is no room for the fluid");
    if (solid)                                  // what is thinner than a cell is filled along its middle
    {
        std::vector<long> thin;
        for (long q = 0; q < size; q++) if (depth[q] > 0 && depth[q] < 1.2) thin.push_back(q);
        std::stable_sort(thin.begin(), thin.end(), [&](long a, long b) { return depth[a] > depth[b]; });
        const auto key = [&](const Vector& here, int i, int j, int k)
        {
            const int by[3] = {i, j, k};
            long q = 0;
            for (int a = 0; a < d; a++) q = q * n + ((static_cast<int>(wrapped(here[a]) / SIDE * n) + by[a]) % n + n) % n;
            return q;
        };
        std::vector<std::vector<int>> room(p.lattice());
        for (std::size_t i = 0; i < within.size(); i++) room[key(within[i], 0, 0, 0)].push_back(static_cast<int>(i));
        for (const long q : thin)
        {
            Vector here = {0, 0, 0};
            long rest = q;
            for (int a = d - 1; a >= 0; a--) here[a] = (rest % m) * SIDE / m, rest /= m;
            bool taken = false;
            for (int i = -1; i <= 1 && !taken; i++)
                for (int j = -1; j <= 1 && !taken; j++)
                    for (int k = d == 3 ? -1 : 0; k <= (d == 3 ? 1 : 0) && !taken; k++)
                        for (const int other : room[key(here, i, j, k)])
                        {
                            double square = 0;
                            for (int a = 0; a < d; a++) square += std::pow(nearest(here[a] - within[other][a]), 2);
                            if (square < 0.9 * 0.9 * p.even * p.even) { taken = true; break; }
                        }
            if (taken) continue;
            room[key(here, 0, 0, 0)].push_back(static_cast<int>(within.size())), within.push_back(here);
        }
    }
    p.N = static_cast<long>(p.x.size()), p.M = static_cast<long>(within.size());
    p.x.insert(p.x.end(), within.begin(), within.end());
    const long every = p.N + p.M;
    p.width.assign(every, p.WIDTH * p.even);
    if (p.M)                                    // they make room for each other, half a cell away from the surface on both sides
    {
        std::vector<Vector> by(every);
        const double w = p.WIDTH * p.even, volume = std::pow(p.even, d);
        for (int turn = 0; turn < 80; turn++)
        {
            p.sort(p.REACH * w);
            p.each(every, [&](long i)
            {
                Vector sum = {0, 0, 0};
                p.round_about(p.x[i], [&](int j)
                {
                    double r[3], square = 0;
                    for (int a = 0; a < d; a++) r[a] = nearest(p.x[i][a] - p.x[j][a]), square += r[a] * r[a];
                    if (j == i || square > p.REACH * p.REACH * w * w) return;
                    const double one = volume * p.gauss(square, w) / (w * w);
                    for (int a = 0; a < d; a++) sum[a] += one * r[a];
                });
                for (int a = 0; a < d; a++) by[i][a] = std::clamp(0.2 * p.even * p.even * sum[a], -0.2 * p.even, 0.2 * p.even);
            });
            p.each(every, [&](long i)
            {
                Vector& here = p.x[i];
                const bool fluid = i < p.N;
                const double before = deep(here);
                if (!fluid && before > DEEP - 1) return;        // those behind hold the others where they are
                for (int a = 0; a < d; a++) here[a] = wrapped(here[a] + by[i][a]);
                const double lies = deep(here), wanted = fluid ? -0.5 : 0.5;
                if (fluid ? lies <= wanted : lies >= wanted) return;
                Vector up = {0, 0, 0};
                double square = 0;
                for (int a = 0; a < d; a++)
                {
                    Vector one = here, two = here;
                    one[a] += 0.5 * p.even, two[a] -= 0.5 * p.even;
                    up[a] = deep(one) - deep(two), square += up[a] * up[a];
                }
                if (square < 0.05) return;                      // in the middle of something thin
                for (int a = 0; a < d; a++) here[a] = wrapped(here[a] + std::clamp(wanted - lies, -0.5, 0.5) * p.even * up[a] / std::sqrt(square));
            });
        }
    }
    p.goes.assign(every, {0, 0, 0}), p.spin.assign(every, {0, 0, 0}), p.laid.assign(p.N, {0, 0, 0});
    p.heat.assign(every, std::nan(""));
    p.room.assign(every, std::pow(p.even, d));
    p.kept.assign(p.N * values, 0.0), p.change.assign(p.N * values, 0.0), p.is.assign(p.N * values, 0.0), p.slope.assign(p.N * values * 3, 0.0), p.often.assign(p.N, 0.0);
    p.left = -1;
    double even[MOST_VALUES] = {};
    even[0] = 1;
    for (int i = 0; i < (law.newton ? 1 : d); i++) even[1 + d + i] = law.heat;
    if (inner && !law.newton) even[values - 1] = law.heat;
    near(), shares();
    p.each(p.N, [&](long i)
    {
        double one[MOST_VALUES];
        std::copy(even, even + values, one);
        one[0] = p.room[i];
        state.keep(one, p.kept.data() + i * values, 1);
    });
}

/* ── who is near whom, and what they have of the box ── */

void Cells::near()
{
    Parts& p = *own;
    const int d = p.d;
    const long every = p.N + p.M;
    double widest = 0;
    for (const double w : p.width) widest = std::max(widest, w);
    p.known = false;
    p.skin = 0.25 * p.even, p.left = 0.5 * p.skin;
    p.sort(p.REACH * widest + p.skin);
    // the cells of the fluid in the order of their places, so that who is near is near in the memory too
    std::vector<int> now;
    now.reserve(p.N);
    for (const int i : p.order) if (i < p.N) now.push_back(i);
    const auto moved = [&](auto& what, int each)
    {
        auto old = what;
        p.each(p.N, [&](long i) { std::copy(old.begin() + static_cast<long>(now[i]) * each, old.begin() + (static_cast<long>(now[i]) + 1) * each, what.begin() + i * each); });
    };
    moved(p.x, 1), moved(p.width, 1), moved(p.room, 1), moved(p.kept, values), moved(p.goes, 1), moved(p.laid, 1);
    if (static_cast<long>(p.far.size()) == p.N) moved(p.far, 1);
    p.sort(p.REACH * widest + p.skin);
    std::vector<std::vector<Parts::Face>> found(p.crew.size);
    p.runs(every, [&](long from, long to, int thread)
    {
        std::vector<Parts::Face>& mine = found[thread];
        for (long i = from; i < to; i++)
            p.round_about(p.x[i], [&](int j)
            {
                if (j <= i) return;
                double square = 0;
                for (int a = 0; a < d; a++) square += std::pow(nearest(p.x[j][a] - p.x[i][a]), 2);
                const double reach = p.REACH * std::max(p.width[i], p.width[j]) + p.skin;
                if (square < reach * reach) { Parts::Face one{}; one.i = static_cast<int>(i), one.j = j; mine.push_back(one); }
            });
    });
    std::vector<std::size_t> start(p.crew.size + 1, 0);
    for (int t = 0; t < p.crew.size; t++) start[t + 1] = start[t] + found[t].size();
    p.faces.resize(start.back());
    p.crew.run([&](int thread) { std::copy(found[thread].begin(), found[thread].end(), p.faces.begin() + static_cast<long>(start[thread])); });
    p.begin.assign(every + 1, 0);
    for (const Parts::Face& f : p.faces) p.begin[f.i + 1]++, p.begin[f.j + 1]++;
    for (long i = 0; i < every; i++) p.begin[i + 1] += p.begin[i];
    std::vector<long> next(p.begin.begin(), p.begin.end() - 1);
    p.mine.resize(2 * p.faces.size());
    for (std::size_t f = 0; f < p.faces.size(); f++) p.mine[next[p.faces[f].i]++] = static_cast<int>(f), p.mine[next[p.faces[f].j]++] = -1 - static_cast<int>(f);
    p.beside.resize(p.mine.size()), p.tie.resize(p.mine.size());
    p.each(static_cast<long>(p.mine.size()), [&](long s) { const int k = p.mine[s]; p.beside[s] = k < 0 ? p.faces[-1 - k].i : p.faces[k].j; });
}

void Cells::shares()
{
    Parts& p = *own;
    const int d = p.d;
    if (p.known) return;
    p.known = true;
    const long every = p.N + p.M, many = static_cast<long>(p.faces.size());
    p.inverse_.resize(every * 9);
    p.each(many, [&](long k)
    {
        Parts::Face& f = p.faces[k];
        double square = 0;
        for (int a = 0; a < d; a++) f.r[a] = nearest(p.x[f.j][a] - p.x[f.i][a]), square += f.r[a] * f.r[a];
        const auto said = [&](double w) { return square < p.REACH * p.REACH * w * w ? p.gauss(square, w) : 0.0; };
        f.near[0] = said(p.width[f.i]), f.near[1] = said(p.width[f.j]);
    });
    p.each(every, [&](long i)
    {
        double sum = p.gauss(0, p.width[i]), m[9] = {};
        for (long s = p.begin[i]; s < p.begin[i + 1]; s++)
        {
            const int k = p.mine[s];
            const Parts::Face& f = p.faces[k < 0 ? -1 - k : k];
            const double w = f.near[k < 0];
            sum += w;
            for (int a = 0; a < d; a++)
                for (int b = a; b < d; b++) m[a * 3 + b] += w * f.r[a] * f.r[b];
        }
        p.room[i] = 1 / sum;
        for (int a = 0; a < d; a++)
            for (int b = a; b < d; b++) m[b * 3 + a] = m[a * 3 + b] *= p.room[i];
        double* const out = p.inverse_.data() + i * 9;
        std::fill(out, out + 9, 0.0);
        if (!inverse(d, m, out))
            for (int a = 0; a < d; a++) out[a * 4] = 1 / (p.width[i] * p.width[i]);
    });
    p.each(many, [&](long k)
    {
        Parts::Face& f = p.faces[k];
        const double *const B = p.inverse_.data() + static_cast<long>(f.i) * 9, *const C = p.inverse_.data() + static_cast<long>(f.j) * 9;
        const double one = f.near[0] * p.room[f.i], two = f.near[1] * p.room[f.j];
        for (int a = 0; a < 3; a++) f.to[a] = f.back[a] = f.A[a] = 0;
        for (int a = 0; a < d; a++)
        {
            for (int b = 0; b < d; b++) f.to[a] += one * B[a * 3 + b] * f.r[b], f.back[a] += two * C[a * 3 + b] * f.r[b];
            f.A[a] = p.room[f.i] * f.to[a] + p.room[f.j] * f.back[a];
        }
    });
    p.close();
}

/* The faces of a cell have to close it, or what is even all about would push it. What is missing is given to the faces from each to the other, as little
as will do: A_ij += g_ij (y_j - y_i), g the size of the face over the way. */
void Cells::Parts::close()
{
    const long many = static_cast<long>(faces.size());
    std::vector<double> g(many);
    each(many, [&](long k)
    {
        const Face& f = faces[k];
        double A = 0, r = 0;
        for (int a = 0; a < d; a++) A += f.A[a] * f.A[a], r += f.r[a] * f.r[a];
        g[k] = f.i < N ? std::sqrt(A / r) : 0;
    });
    if (static_cast<long>(far.size()) != N) far.assign(N, {0, 0, 0});
    std::vector<Vector> left(N), next(N), out(N);
    std::vector<double> own(N);
    const auto apply = [&](const std::vector<Vector>& in, std::vector<Vector>& to)
    {
        each(N, [&](long i)
        {
            const Vector here = in[i];
            Vector sum = {0, 0, 0};
            for (long s = begin[i]; s < begin[i + 1]; s++)
            {
                const int j = beside[s];
                const double w = tie[s];
                if (j < N) for (int a = 0; a < 3; a++) sum[a] += w * (here[a] - in[j][a]);
                else for (int a = 0; a < 3; a++) sum[a] += w * here[a];
            }
            to[i] = sum;
        });
    };
    const auto product = [&](const std::vector<Vector>& a, const std::vector<Vector>& b, bool over_own)
    {
        std::vector<Vector> part(crew.size, {0, 0, 0});
        runs(N, [&](long from, long to, int thread)
        {
            Vector sum = {0, 0, 0};
            for (long i = from; i < to; i++)
                for (int k = 0; k < d; k++) sum[k] += a[i][k] * b[i][k] / (over_own ? own[i] : 1);
            part[thread] = sum;
        });
        for (int t = 1; t < crew.size; t++)
            for (int k = 0; k < 3; k++) part[0][k] += part[t][k];
        return part[0];
    };
    each(static_cast<long>(mine.size()), [&](long s) { const int k = mine[s]; tie[s] = g[k < 0 ? -1 - k : k]; });
    apply(far, out);
    each(N, [&](long i)
    {
        Vector sum = {0, 0, 0};
        double all = 1e-300;
        for (long s = begin[i]; s < begin[i + 1]; s++)
        {
            const int k = mine[s];
            const Face& f = faces[k < 0 ? -1 - k : k];
            for (int a = 0; a < d; a++) sum[a] += (k < 0 ? -1 : 1) * f.A[a];
            all += tie[s];
        }
        own[i] = all;
        for (int a = 0; a < d; a++) left[i][a] = sum[a] - out[i][a], next[i][a] = left[i][a] / all;
    });
    const double enough = N * std::pow(CLOSED * std::pow(even, d - 1), 2);
    Vector was = product(left, left, true);
    for (int turn = 0; turn < 200; turn++)
    {
        const Vector size = product(left, left, false);
        if (size[0] + size[1] + size[2] <= enough) break;
        apply(next, out);
        const Vector along_ = product(next, out, false);
        Vector by;
        for (int k = 0; k < 3; k++) by[k] = along_[k] > 0 ? was[k] / along_[k] : 0;
        each(N, [&](long i) { for (int k = 0; k < d; k++) far[i][k] += by[k] * next[i][k], left[i][k] -= by[k] * out[i][k]; });
        const Vector is_ = product(left, left, true);
        each(N, [&](long i) { for (int k = 0; k < d; k++) next[i][k] = left[i][k] / own[i] + (was[k] > 0 ? is_[k] / was[k] : 0) * next[i][k]; });
        was = is_;
    }
    each(many, [&](long k)
    {
        Face& f = faces[k];
        if (f.i >= N) return;
        for (int a = 0; a < d; a++) f.A[a] += g[k] * ((f.j < N ? far[f.j][a] : 0) - far[f.i][a]);
    });
}

/* What each cell is, how that changes with the place, and where it goes. */
void Cells::slopes()
{
    Parts& p = *own;
    const int d = p.d;
    p.each(p.N, [&](long i)
    {
        state.read(p.kept.data() + i * values, p.is.data() + i * values);
        p.is[i * values] /= p.room[i];
    });
    p.each(p.N, [&](long i)
    {
        double* const g = p.slope.data() + i * values * 3;
        const double* const here = p.is.data() + i * values;
        std::fill(g, g + values * 3, 0.0);
        Vector away = {0, 0, 0};
        for (long s = p.begin[i]; s < p.begin[i + 1]; s++)
        {
            const int k = p.mine[s];
            const Parts::Face& f = p.faces[k < 0 ? -1 - k : k];
            const int j = k < 0 ? f.i : f.j;
            const double near = p.room[j] * f.near[k < 0] / (p.width[i] * p.width[i]);
            if (!(near > 0)) continue;
            double to[3];
            for (int a = 0; a < d; a++) to[a] = k < 0 ? -f.back[a] : f.to[a];
            for (int a = 0; a < d; a++) away[a] -= (k < 0 ? -1 : 1) * near * f.r[a];
            if (j < p.N)
            {
                const double* const there = p.is.data() + static_cast<long>(j) * values;
                for (int v = 0; v < values; v++)
                    for (int a = 0; a < d; a++) g[v * 3 + a] += (there[v] - here[v]) * to[a];
            }
            else                                // at the surface between them the fluid goes with what is solid, so behind it as much the other way
                for (int v = 1; v <= d; v++)
                    for (int a = 0; a < d; a++) g[v * 3 + a] += 2 * (p.goes[j][v - 1] - here[v]) * to[a];
        }
        double heat = 0;
        for (int a = 0; a < (law.newton ? 1 : d); a++) heat += here[1 + d + a] / (law.newton ? 1 : d);
        const double fast = state.farthest() * std::sqrt(std::max(heat, 0.0));
        double size = 0;
        const double side = std::pow(p.room[i], 1.0 / d);
        for (int a = 0; a < d; a++) away[a] *= LAID * fast * side, size += away[a] * away[a];
        const double most = LAID * fast, part = size > most * most ? most / std::sqrt(size) : 1;
        for (int a = 0; a < d; a++) p.laid[i][a] = part * away[a], p.goes[i][a] = here[1 + a] + p.laid[i][a];
    });
}

/* ── what goes over ── */

void Cells::rates()
{
    Parts& p = *own;
    const int d = p.d, freedom = d + inner, F = state.ladder.fields;
    const long many = static_cast<long>(p.faces.size());
    p.over.resize(many * values);
    std::vector<double> gone(p.crew.size, 0.0);
    std::vector<double> quick(many);
    const bool climbs = state.ladder.order > 2;
    p.each(many, [&](long k, int thread)
    {
        const Parts::Face& f = p.faces[k];
        double* const out = p.over.data() + k * values;
        std::fill(out, out + values, 0.0);
        quick[k] = 0;
        if (f.i >= p.N) return;
        double area = 0;
        for (int a = 0; a < d; a++) area += f.A[a] * f.A[a];
        area = std::sqrt(area);
        if (!(area > 1e-14 * std::pow(p.even, d - 1))) return;
        double n[3] = {0, 0, 0};
        for (int a = 0; a < d; a++) n[a] = f.A[a] / area;
        const bool wall = f.j >= p.N;
        double side[2][MOST_VALUES];            // what they are at the middle between them
        const double *const one = p.is.data() + static_cast<long>(f.i) * values, *const two = wall ? nullptr : p.is.data() + static_cast<long>(f.j) * values;
        for (int s = 0; s < (wall ? 1 : 2); s++)
        {
            const double *const here = s ? two : one, *const there = s ? one : two, *const g = p.slope.data() + static_cast<long>(s ? f.j : f.i) * values * 3;
            for (int v = 0; v < values; v++)
            {
                double step = 0;
                for (int a = 0; a < d; a++) step += 0.5 * g[v * 3 + a] * f.r[a];
                double is = here[v] + (s ? -step : step);
                if (!wall)                      // held back where that would make a new extreme
                {
                    const double apart = there[v] - here[v], middle = here[v] + 0.5 * apart, more = 0.25 * std::abs(apart), past = 0.5 * std::abs(apart);
                    is = apart > 0 ? std::max(here[v] - past, std::min(middle + more, is)) : std::min(here[v] + past, std::max(middle - more, is));
                }
                side[s][v] = is;
            }
            if (!(side[s][0] > 0.1 * here[0])) side[s][0] = here[0];
            double* const t = side[s] + 1 + d;
            if (law.newton ? !(t[0] > 0.1 * here[1 + d]) : !(least_of(d, t) > 0)) std::copy(here + 1 + d, here + values, t);
        }
        double solid[3] = {0, 0, 0};            // the velocity of the surface
        if (wall)
        {
            const Vector &v = p.goes[f.j], &w = p.spin[f.j];
            const double back[3] = {-0.5 * f.r[0], -0.5 * f.r[1], -0.5 * f.r[2]};
            solid[0] = v[0] + w[1] * back[2] - w[2] * back[1], solid[1] = v[1] + w[2] * back[0] - w[0] * back[2], solid[2] = v[2] + w[0] * back[1] - w[1] * back[0];
        }
        if (climbs)
        {
            double face = 0;                    // how fast it goes itself
            for (int a = 0; a < d; a++) face += n[a] * (wall ? solid[a] : 0.5 * (p.goes[f.i][a] + p.goes[f.j][a]));
            if (wall)                           // the velocities thrown back
            {
                std::copy(side[0], side[0] + values, side[1]);
                for (int a = 0; a < d; a++) side[1][1 + a] = 2 * solid[a] - side[0][1 + a];
                for (int v = state.ladder.first[3]; v < (state.ladder.order > 3 ? state.ladder.first[4] : F); v++) side[1][1 + v] = -side[0][1 + v];
            }
            double have[2][MOST_VALUES], flux[2][MOST_VALUES], low = 0, high = 0;
            const double far = state.farthest();
            for (int s = 0; s < 2; s++)
            {
                const double* const is = side[s];
                double m[MOST_VALUES], u = -face, spread = 0;
                state.raise(is, m);
                for (int a = 0; a < d; a++)
                {
                    u += n[a] * is[1 + a];
                    for (int b = 0; b < d; b++) spread += n[a] * n[b] * is[1 + d + at(d, a, b)];
                }
                const double c = far * std::sqrt(spread);
                low = std::min(low, u - c), high = std::max(high, u + c);
                have[s][0] = is[0], flux[s][0] = is[0] * u;
                for (int v = 0; v < F; v++) have[s][1 + v] = is[0] * m[v], flux[s][1 + v] = -face * m[v];
                for (int a = 0; a < d; a++)
                    for (const Moments::Term& term : state.moments.over[a]) flux[s][1 + term.to] += n[a] * term.share * is[1 + term.cumulant] * (term.moment < 0 ? 1 : m[term.moment]);
                for (int v = 0; v < F; v++) flux[s][1 + v] *= is[0];
                if (inner) have[s][values - 1] = is[0] * is[values - 1], flux[s][values - 1] = u * have[s][values - 1];
            }
            for (int v = 0; v < values; v++) out[v] = area * (high * flux[0][v] - low * flux[1][v] + high * low * (have[1][v] - have[0][v])) / (high - low);
            gone[thread] += std::abs(out[0]);
            quick[k] = area * std::max(high, -low);
        }
        else
        {
            // two waves go out from where they meet: one that presses, one that rubs. Between them stands what both sides take: a velocity and a push
            double push[2][3], along[2], hard[2], rub[2];
            for (int s = 0; s < (wall ? 1 : 2); s++)
            {
                const double* const is = side[s];
                double across = 0;
                along[s] = 0;
                for (int a = 0; a < d; a++)
                {
                    push[s][a] = 0;
                    if (law.newton) push[s][a] = is[0] * is[1 + d] * n[a];
                    else for (int b = 0; b < d; b++) push[s][a] += is[0] * is[1 + d + at(d, a, b)] * n[b];
                    across += push[s][a] * n[a] / is[0], along[s] += is[1 + a] * n[a];
                }
                hard[s] = is[0] * std::sqrt((law.newton ? 1 + 2.0 / freedom : 3.0) * across), rub[s] = law.newton ? 0 : is[0] * std::sqrt(across);
                quick[k] = std::max(quick[k], area * hard[s] / is[0]);
            }
            double goes[3] = {0, 0, 0}, given[3] = {0, 0, 0};
            if (wall)
            {
                double w = 0;
                for (int a = 0; a < d; a++) w += solid[a] * n[a];
                for (int a = 0; a < d; a++)
                {
                    const double slip = side[0][1 + a] - solid[a] - (along[0] - w) * n[a];
                    goes[a] = solid[a], given[a] = push[0][a] + hard[0] * (along[0] - w) * n[a] + rub[0] * slip;
                }
            }
            else
            {
                const double p0 = push[0][0] * n[0] + push[0][1] * n[1] + (d == 3 ? push[0][2] * n[2] : 0), p1 = push[1][0] * n[0] + push[1][1] * n[1] + (d == 3 ? push[1][2] * n[2] : 0);
                const double both = 1 / (hard[0] + hard[1]), u = (hard[0] * along[0] + hard[1] * along[1] + p0 - p1) * both, press = (hard[1] * p0 + hard[0] * p1 + hard[0] * hard[1] * (along[0] - along[1])) * both;
                for (int a = 0; a < d; a++)
                {
                    const double ua = side[0][1 + a] - along[0] * n[a], ub = side[1][1 + a] - along[1] * n[a], pa = push[0][a] - p0 * n[a], pb = push[1][a] - p1 * n[a];
                    if (law.newton) goes[a] = u * n[a] + 0.5 * (ua + ub), given[a] = press * n[a];
                    else
                    {
                        const double all = 1 / (rub[0] + rub[1]);
                        goes[a] = u * n[a] + (rub[0] * ua + rub[1] * ub + pa - pb) * all, given[a] = press * n[a] + (rub[1] * pa + rub[0] * pb + rub[0] * rub[1] * (ua - ub)) * all;
                    }
                }
            }
            double conducts = 0;
            if (law.newton)                     // the friction and the conduction of a short tau
            {
                double L[3][3] = {}, square = 0, widens = 0, warm = 0;
                for (int a = 0; a < d; a++) square += f.r[a] * f.r[a];
                const double *const g = p.slope.data() + static_cast<long>(f.i) * values * 3, *const h = wall ? g : p.slope.data() + static_cast<long>(f.j) * values * 3;
                for (int v = 1; v <= d + 1; v++)
                {
                    double line[3], step = 0;
                    if (wall && v == d + 1) break;
                    const double apart = wall ? 2 * (p.goes[f.j][v - 1] - one[v]) : two[v] - one[v];
                    for (int a = 0; a < d; a++) line[a] = 0.5 * (g[v * 3 + a] + h[v * 3 + a]), step += line[a] * f.r[a];
                    for (int a = 0; a < d; a++) line[a] += (apart - step) * f.r[a] / square;
                    if (v <= d) for (int a = 0; a < d; a++) L[v - 1][a] = line[a];
                    else for (int a = 0; a < d; a++) warm += line[a] * n[a];
                }
                for (int a = 0; a < d; a++) widens += L[a][a];
                const double thick = law.tau * (wall ? one[0] * one[1 + d] : 0.5 * (one[0] * one[1 + d] + two[0] * two[1 + d]));
                for (int a = 0; a < d; a++)
                {
                    double drag = law.bath ? 0 : 2 * widens / freedom * n[a];
                    for (int b = 0; b < d; b++) drag -= (L[a][b] + L[b][a]) * n[b];
                    given[a] += thick * drag;
                }
                if (law.cut) conducts = -0.5 * (2 * d + inner) * thick * warm;
            }
            double through = 0;                 // what the laying anew passes on
            if (!wall)
            {
                for (int a = 0; a < d; a++) through -= 0.5 * (p.laid[f.i][a] + p.laid[f.j][a]) * n[a];
                double have[MOST_VALUES];
                state.keep(side[through < 0], have, 1);
                for (int v = 0; v < values; v++) out[v] = area * through * have[v];
                gone[thread] += std::abs(out[0]);
            }
            for (int a = 0; a < d; a++) out[1 + a] += area * given[a];
            if (law.newton)
            {
                double work = conducts;
                for (int a = 0; a < d; a++) work += goes[a] * given[a];
                out[1 + d] += area * work;
            }
            else
                for (int a = 0; a < d; a++)
                    for (int b = a; b < d; b++) out[1 + d + at(d, a, b)] += area * (goes[a] * given[b] + goes[b] * given[a]);
        }
    });
    p.warmed.assign(p.N, 0.0), p.warmth.assign(p.N, 0.0);
    p.each(p.N, [&](long i)
    {
        double* const to = p.change.data() + i * values;
        std::fill(to, to + values, 0.0);
        double fast = 0;
        for (long s = p.begin[i]; s < p.begin[i + 1]; s++)
        {
            const int k = p.mine[s];
            const long f = k < 0 ? -1 - k : k;
            const double* const from = p.over.data() + f * values;
            const double sign = k < 0 ? 1 : -1;
            for (int v = 0; v < values; v++) to[v] += sign * from[v];
            fast += quick[f];
            const int j = p.faces[f].j;
            if (k >= 0 && j >= p.N && !std::isnan(p.heat[j]))   // through half a cell of the fluid, and then as fast as they come
            {
                double area = 0, square = 0, heat = 0;
                for (int a = 0; a < d; a++) area += std::pow(p.faces[f].A[a], 2), square += std::pow(p.faces[f].r[a], 2);
                for (int a = 0; a < (law.newton ? 1 : d); a++) heat += p.is[i * values + 1 + d + a] / (law.newton ? 1 : d);
                const double rate = std::sqrt(area) / p.room[i] / (0.25 * std::sqrt(square) / (law.tau * heat) + 1.2533 / std::sqrt(heat));
                p.warmed[i] += rate, p.warmth[i] += rate * p.heat[j];
            }
        }
        p.often[i] = 0.5 * fast / p.room[i];
    });
    double all = 0;
    for (const double one : gone) all += one;
    p.passing = all;
}

/* ── in time ── */

void Cells::carried(double time)
{
    Parts& p = *own;
    const int d = p.d;
    const long every = p.N + p.M;
    double fast = 0;                            // to each other: none is faster than half of what there is between the slowest and the fastest along each axis
    for (int a = 0; a < d; a++)
    {
        double low = 1e300, high = -1e300;
        for (long i = 0; i < every; i++) low = std::min(low, p.goes[i][a]), high = std::max(high, p.goes[i][a]);
        fast += 0.25 * (high - low) * (high - low);
    }
    if (p.left < 1.5 * std::sqrt(fast) * time) near();
    p.left -= 1.5 * std::sqrt(fast) * time;
    const auto go = [&](double part)            // from where the step began
    {
        p.known = false;
        p.each(every, [&](long i)
        {
            Vector v = p.goes[i];
            if (i >= p.N)                       // round, where it turns
            {
                const Vector w = p.spin[i];
                const double turn = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]), t = part;
                if (turn * t > 1e-12)
                {
                    const double one = std::sin(turn * t) / (turn * t), two = (1 - std::cos(turn * t)) / (turn * turn * t);
                    const Vector c = {w[1] * v[2] - w[2] * v[1], w[2] * v[0] - w[0] * v[2], w[0] * v[1] - w[1] * v[0]};
                    double along = 0;
                    for (int a = 0; a < 3; a++) along += w[a] * v[a] / (turn * turn);
                    for (int a = 0; a < 3; a++) v[a] = one * (v[a] - along * w[a]) + two * c[a] + along * w[a];
                }
            }
            for (int a = 0; a < d; a++) p.x[i][a] = p.first_x[i][a] + part * v[a];
        });
    };
    shares(), slopes(), rates();
    p.first = p.kept, p.first_x = p.x;
    const auto add = [&](double part) { p.runs(p.N * values, [&](long from, long to) { for (long q = from; q < to; q++) p.kept[q] = p.first[q] + part * p.change[q]; }); };
    const std::vector<Vector> solid(p.goes.begin() + p.N, p.goes.end());
    go(0.5 * time), add(0.5 * time);
    if (p.M)                                    // what is solid goes round with its places
        p.each(p.M, [&](long b)
        {
            const Vector &v = solid[b], &w = p.spin[p.N + b];
            const double t = 0.5 * time;
            p.goes[p.N + b] = {v[0] + t * (w[1] * v[2] - w[2] * v[1]), v[1] + t * (w[2] * v[0] - w[0] * v[2]), v[2] + t * (w[0] * v[1] - w[1] * v[0])};
        });
    shares(), slopes(), rates();
    if (p.M) std::copy(solid.begin(), solid.end(), p.goes.begin() + p.N);
    go(time), add(time);
    if (p.M)
        p.each(p.M, [&](long b)
        {
            const Vector v = solid[b], w = p.spin[p.N + b];
            const double turn = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
            if (!(turn * time > 1e-12)) return;
            const double s = std::sin(turn * time) / turn, c = (1 - std::cos(turn * time)) / (turn * turn);
            const Vector one = {w[1] * v[2] - w[2] * v[1], w[2] * v[0] - w[0] * v[2], w[0] * v[1] - w[1] * v[0]}, two = {w[1] * one[2] - w[2] * one[1], w[2] * one[0] - w[0] * one[2], w[0] * one[1] - w[1] * one[0]};
            for (int a = 0; a < 3; a++) p.goes[p.N + b][a] = v[a] + s * one[a] + c * two[a];
        });
    p.passed = p.passing;
    p.each(static_cast<long>(p.faces.size()), [&](long k, int thread)
    {
        if (p.faces[k].i >= p.N || p.faces[k].j < p.N) return;
        for (int a = 0; a < d; a++) p.pushed[thread][a] += time * p.over[k * values + 1 + a];
    });
    widths();
}

/* A width follows the room its cell has, slowly: it is a matter of who explains what, and no motion. */
void Cells::widths()
{
    Parts& p = *own;
    p.known = false;
    p.each(p.N, [&](long i) { p.width[i] *= std::pow(p.WIDTH * std::pow(p.room[i], 1.0 / p.d) / p.width[i], 0.2); });
}

void Cells::held(double time)
{
    Parts& p = *own;
    bool warm = false;
    for (long i = p.N; i < p.N + p.M && !warm; i++) warm = !std::isnan(p.heat[i]);
    if (!p.holds && !warm) return;
    const int d = p.d;
    p.all([&](double* is, long i)
    {
        double gave[3];
        if (warm && p.warmed[i] > 0)
        {
            const double u[3] = {is[1], is[2], d == 3 ? is[3] : 0};
            state.held(is, time, p.warmed[i], u, p.warmth[i] / p.warmed[i], std::nan(""), gave);
        }
        if (!p.holds) return;
        double rate = 0, v[3] = {0, 0, 0}, heat = 0, density = 0, warms = 0, fills = 0;
        const long size = p.lattice();
        p.about(p.x[i], 2, [&](long q, double w)
        {
            const double r = w * p.pull[q];
            if (!(r > 0)) return;
            rate += r;
            for (int a = 0; a < d; a++) v[a] += r * p.velocity[a * size + q];
            if (!std::isnan(p.given[q])) heat += r * p.given[q], warms += r;
            if (!std::isnan(p.density[q])) density += r * p.density[q], fills += r;
        });
        if (!(rate > 1e-9)) return;
        for (int a = 0; a < d; a++) v[a] /= rate;
        state.held(is, time, rate, v, warms > 0.5 * rate ? heat / warms : std::nan(""), fills > 0.5 * rate ? density / fills : std::nan(""), gave);
    });
}

/* As Gas::cut: A = - (1/m) sum_j k_ij (q_j - q_i), k_ij = what the pressure lets through the face between two cells. */
void Cells::cut(double time)
{
    Parts& p = *own;
    if (!law.cut || law.newton) return;
    const int d = p.d;
    const long N = p.N, many = static_cast<long>(p.faces.size());
    shares(), slopes();
    p.through_.assign(many, 0.0);
    p.each(many, [&](long k)
    {
        const Parts::Face& f = p.faces[k];
        if (f.j >= N) return;
        double area = 0, square = 0, straight = 0;
        for (int a = 0; a < d; a++) area += f.A[a] * f.A[a], square += f.r[a] * f.r[a], straight += f.A[a] * f.r[a];
        if (!(area > 0) || !(straight > 0)) return;
        double through = 0;
        for (const int i : {f.i, f.j})
        {
            const double* const is = p.is.data() + static_cast<long>(i) * values;
            for (int a = 0; a < d; a++)
                for (int b = 0; b < d; b++) through += 0.5 * is[0] * is[1 + d + at(d, a, b)] * f.A[a] * f.A[b] / area;
        }
        p.through_[k] = through * straight / square;
    });
    std::vector<double> root(N);
    p.each(N, [&](long i) { root[i] = std::sqrt(p.kept[i * values]); });
    const auto apply = [&](const double* in, double* out)
    {
        p.each(N, [&](long i)
        {
            double sum = 0;
            const double here = in[i] / root[i];
            for (long s = p.begin[i]; s < p.begin[i + 1]; s++)
            {
                const int k = p.mine[s];
                const long f = k < 0 ? -1 - k : k;
                const int j = k < 0 ? p.faces[f].i : p.faces[f].j;
                if (j < N) sum += p.through_[f] * (here - in[j] / root[j]);
            }
            out[i] = sum / root[i];
        });
    };
    const auto product = [&](const double* a, const double* b)
    {
        std::vector<double> sums(p.crew.size);
        p.runs(N, [&](long from, long to, int thread) { double s = 0; for (long i = from; i < to; i++) s += a[i] * b[i]; sums[thread] = s; });
        return std::accumulate(sums.begin(), sums.end(), 0.0);
    };
    const auto direction = [&](std::size_t i) -> double*
    {
        while (p.directions.size() <= i) p.directions.emplace_back();
        p.directions[i].resize(N);
        return p.directions[i].data();
    };
    p.directions.reserve(MOST_DIRECTIONS + 2);
    const Ladder& ladder = state.ladder;
    const int last = ladder.first[ladder.order], parts = ladder.fields - last;
    turns = 0;
    double whole = 0;
    const double unit = std::sqrt(p.even * (d == 2 ? p.even : p.even * p.even));
    for (int pass = 0; pass < 2; pass++)
        for (int s = 0; s < parts + (inner > 0); s++)
        {
            const bool within = s == parts;
            const int value = 1 + last + s;
            double* const v = direction(0);
            p.each(N, [&](long i) { v[i] = root[i] * p.is[i * values + value]; });
            const double mean = product(v, root.data()) / product(root.data(), root.data());
            p.each(N, [&](long i) { v[i] -= mean * root[i]; });
            const double norm = std::sqrt(product(v, v));
            if (!pass) { whole = std::max(whole, norm); continue; }
            if (norm <= 1e-14 * unit * std::sqrt(static_cast<double>(N)) * std::pow(law.heat, 0.5 * ladder.order) || norm <= 1e-3 * law.close * whole) continue;
            const auto f = [&](double a)
            {
                a = std::max(a, 0.0);
                return std::exp(-time * (within ? a / (1 / law.tau + std::sqrt(2 * a)) : ladder.order * a / (1 / law.tau + std::sqrt((ladder.order + 1) * a))));
            };
            p.each(N, [&](long i) { v[i] /= norm; });
            const std::vector<double> weight = through(direction, apply, product, [&](auto&& act) { p.runs(N, act); }, f, std::min(1.0, law.close * whole / norm), turns);
            p.each(N, [&](long i)
            {
                double sum = 0;
                for (std::size_t k = 0; k < weight.size(); k++) sum += weight[k] * p.directions[k][i];
                p.kept[i * values + value] += root[i] * (norm * sum + root[i] * (mean - p.is[i * values + value]));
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
    const std::size_t each = waves.size() * 2 * d;
    std::vector<double> sums(each * p.crew.size, 0.0);
    std::vector<Vector> push(p.N, {0, 0, 0});
    const double box = std::pow(SIDE, d);
    p.each(p.N, [&](long i, int thread)
    {
        double* const sum = sums.data() + each * thread;
        const double* const has = p.kept.data() + i * values;
        for (std::size_t w = 0; w < waves.size(); w++)
        {
            const double turn = waves[w][0] * p.x[i][0] + waves[w][1] * p.x[i][1] + waves[w][2] * p.x[i][2], c = std::cos(turn), s = std::sin(turn);
            for (int a = 0; a < d; a++) sum[(w * d + a) * 2] += p.room[i] * has[1 + a] / has[0] * c, sum[(w * d + a) * 2 + 1] += p.room[i] * has[1 + a] / has[0] * s;
        }
    });
    for (int thread = 1; thread < p.crew.size; thread++)
        for (std::size_t s = 0; s < each; s++) sums[s] += sums[each * thread + s];
    p.each(p.N, [&](long i)
    {
        for (std::size_t w = 0; w < waves.size(); w++)
        {
            const double turn = waves[w][0] * p.x[i][0] + waves[w][1] * p.x[i][1] + waves[w][2] * p.x[i][2], c = std::cos(turn), s = std::sin(turn);
            for (int a = 0; a < d; a++) push[i][a] += 2 / box * (sums[(w * d + a) * 2] * c + sums[(w * d + a) * 2 + 1] * s);
        }
    });
    double all[4] = {0, 0, 0, 0}, along = 0, square = 0;
    for (long i = 0; i < p.N; i++)
    {
        for (int a = 0; a < d; a++) all[a] += p.kept[i * values] * push[i][a];
        all[3] += p.kept[i * values];
    }
    for (long i = 0; i < p.N; i++)
        for (int a = 0; a < d; a++)
        {
            push[i][a] -= all[a] / all[3];
            along += p.kept[i * values + 1 + a] * push[i][a] / box, square += p.kept[i * values] * push[i][a] * push[i][a] / box;
        }
    if (!(square > 0)) return;
    const double by = (std::sqrt(along * along + 2 * square * law.power * time) - along) / square;
    p.all([&](double* is, long i) { for (int a = 0; a < d; a++) is[1 + a] += by * push[i][a]; });
}

void Cells::step(double dt, int count)
{
    Parts& p = *own;
    const auto relax = [&](double time) { p.all([&](double* is, long) { state.relax(is, time); }); };
    cut(0.5 * dt);
    for (int i = 0; i < count; i++)
    {
        drive(dt);
        relax(0.5 * dt), held(0.5 * dt);
        double left = dt;
        for (int part = 0; left > 1e-12 * dt; part++)
        {
            if (part == 1000) throw std::runtime_error("the fluid is too fast for its cells");
            const double most = longest_step() / 0.8, now = left <= most ? left : std::min(most, 0.5 * left);
            carried(now);
            left -= now;
        }
        held(0.5 * dt), relax(0.5 * dt);
        cut(i + 1 < count ? dt : 0.5 * dt);
    }
}

double Cells::longest_step()
{
    Parts& p = *own;
    double fast = 0, hot = 0;
    for (const double one : p.often) fast = one > fast || std::isnan(one) ? one : fast;
    if (!(fast > 0)) { if (std::isnan(fast)) return fast; shares(), slopes(), rates(); for (const double one : p.often) fast = std::max(fast, one); }
    double dt = SAFE / fast;
    if (!law.newton) return std::min(dt, law.tau);
    for (long i = 0; i < p.N; i++) hot = std::max(hot, p.is[i * values + 1 + p.d] / std::pow(p.room[i], 2.0 / p.d));
    return std::min(dt, 0.2 / (p.d * law.tau * hot));
}

/* ── what comes in and what is looked at ── */

void Cells::set(const double* density, const double* u, const double* theta)
{
    Parts& p = *own;
    const int d = p.d;
    const long size = p.lattice();
    if (density)
        for (long q = 0; q < size; q++)
            if (!(density[q] > 0)) throw std::invalid_argument("a density is above 0 everywhere");
    near(), shares();
    p.each(p.N, [&](long i)
    {
        double is[MOST_VALUES] = {}, t[6] = {};
        const auto of = [&](const double* field, bool above) { const double fine = p.sample(field, p.x[i], 4); return above && !(fine > 0) ? p.sample(field, p.x[i], 2) : fine; };
        is[0] = (density ? of(density, true) : 1) * p.room[i];
        for (int a = 0; a < d; a++) is[1 + a] = u ? of(u + a * size, false) : 0;
        double heat = 0;
        for (int s = 0; s < pairs; s++) t[s] = theta ? of(theta + s * size, s < d) : s < d ? law.heat : 0;
        if (theta && !(least_of(d, t) > 0)) for (int s = 0; s < pairs; s++) t[s] = p.sample(theta + s * size, p.x[i], 2);
        for (int a = 0; a < d; a++) heat += t[a] / d;
        if (law.newton) is[1 + d] = heat;
        else
        {
            std::copy(t, t + pairs, is + 1 + d);
            if (inner) is[values - 1] = heat;
        }
        state.keep(is, p.kept.data() + i * values, 1);
    });
    p.often.assign(p.N, 0.0);
}

void Cells::carry(const Cells& from)
{
    if (from.law.grid != law.grid || from.law.dimensions != law.dimensions) throw std::invalid_argument("the lattices are not the same");
    Parts& p = *own;
    const Parts& o = *from.own;
    p.N = o.N, p.M = o.M, p.x = o.x, p.width = o.width, p.room = o.room, p.goes = o.goes, p.spin = o.spin, p.laid = o.laid, p.heat = o.heat, p.far = o.far;
    p.kept.assign(p.N * values, 0.0), p.change.assign(p.N * values, 0.0), p.is.assign(p.N * values, 0.0), p.slope.assign(p.N * values * 3, 0.0), p.often.assign(p.N, 0.0);
    const int d = p.d;
    for (long i = 0; i < p.N; i++)
    {
        double was[MOST_VALUES], is[MOST_VALUES] = {};
        from.state.read(o.kept.data() + i * from.values, was);
        std::copy(was, was + 1 + d, is);
        double heat = 0, all = 0;
        for (int a = 0; a < d; a++) heat += (from.law.newton ? was[1 + d] : was[1 + d + a]) / d;
        const double turns_ = from.law.newton || !from.inner ? heat : was[from.values - 1];
        all = (d * heat + inner * turns_) / (d + inner);
        if (law.newton) is[1 + d] = all;
        else
        {
            if (from.law.newton) for (int a = 0; a < d; a++) is[1 + d + a] = heat;
            else std::copy(was + 1 + d, was + 1 + std::min(from.state.ladder.fields, state.ladder.fields), is + 1 + d);
            if (inner) is[values - 1] = turns_;
        }
        state.keep(is, p.kept.data() + i * values, 1);
    }
    near(), shares();
}

void Cells::hold(const double* rate, const double* velocity, const double* heat, const double* density)
{
    Parts& p = *own;
    const long size = p.lattice();
    p.holds = rate != nullptr;
    if (!rate) return;
    p.pull.assign(rate, rate + size), p.velocity.assign(velocity, velocity + size * p.d), p.given.assign(heat, heat + size), p.density.assign(density, density + size);
}

void Cells::bodies(const double* velocity, const double* spin, const double* heat)
{
    Parts& p = *own;
    for (long b = 0; b < p.M; b++)
    {
        for (int a = 0; a < p.d; a++) p.goes[p.N + b][a] = velocity[b * p.d + a];
        for (int a = 0; a < 3; a++) p.spin[p.N + b][a] = spin[b * 3 + a];
        p.heat[p.N + b] = heat[b];
    }
}

void Cells::kick(const double* momentum)
{
    Parts& p = *own;
    const int d = p.d;
    const long size = p.lattice();
    double wanted[3] = {}, got[3] = {}, amount = 0;
    std::vector<Vector> push(p.N, {0, 0, 0});
    p.each(p.N, [&](long i) { for (int a = 0; a < d; a++) push[i][a] = p.room[i] * p.sample(momentum + a * size, p.x[i], 2); });
    for (int a = 0; a < d; a++)
        for (long q = 0; q < size; q++) wanted[a] += momentum[a * size + q] * std::pow(p.even, d);
    for (long i = 0; i < p.N; i++) { amount += p.kept[i * values]; for (int a = 0; a < d; a++) got[a] += push[i][a]; }
    p.all([&](double* is, long i) { for (int a = 0; a < d; a++) is[1 + a] += push[i][a] / (is[0] * p.room[i]) + (wanted[a] - got[a]) / amount; });
}

void Cells::push(double* out)
{
    for (int i = 0; i < law.dimensions; i++)
    {
        out[i] = 0;
        for (auto& one : own->pushed) out[i] += one[i], one[i] = 0;
    }
}

void Cells::get(double* density, double* u, double* gradient, double* theta)
{
    Parts& p = *own;
    const int d = p.d, n = p.n;
    near(), shares(), slopes();
    double widest = 0;
    for (const double w : p.width) widest = std::max(widest, w);
    p.sort(p.REACH * widest);
    const long size = p.lattice();
    p.each(size, [&](long q)
    {
        Vector here = {0, 0, 0};
        long rest = q;
        for (int a = d - 1; a >= 0; a--) here[a] = (rest % n) * p.even, rest /= n;
        double is[MOST_VALUES] = {}, L[9] = {}, fluid = 0, all = 0, v[3] = {0, 0, 0}, most = -1e300;
        static thread_local std::vector<std::array<double, 5>> found;       // how it lies in each: the power, the cell, the way to here
        found.clear();
        p.round_about(here, [&](int j)
        {
            double r[3] = {0, 0, 0}, square = 0;
            for (int a = 0; a < d; a++) r[a] = nearest(here[a] - p.x[j][a]), square += r[a] * r[a];
            const double w = p.width[j], power = -0.5 * square / (w * w) - d * std::log(w);
            most = std::max(most, power);
            found.push_back({power, static_cast<double>(j), r[0], r[1], r[2]});
        });
        for (const auto& one : found)
        {
            const double share = one[0] > most - 0.5 * p.REACH * p.REACH ? std::exp(one[0] - most) : 0;
            const long j = static_cast<long>(one[1]);
            if (!(share > 0)) continue;
            all += share;
            if (j >= p.N) { for (int a = 0; a < d; a++) v[a] += share * p.goes[j][a]; continue; }
            fluid += share;
            const double *const has = p.is.data() + j * values, *const g = p.slope.data() + j * values * 3;
            for (int s = 0; s < values; s++)
            {
                double step = 0;
                if (s <= d + (law.newton ? 1 : pairs)) for (int a = 0; a < d; a++) step += g[s * 3 + a] * one[2 + a];
                if (s == 0) step = std::max(step, -0.9 * has[0]);
                is[s] += share * (has[s] + step);
            }
            for (int a = 0; a < d; a++)
                for (int b = 0; b < d; b++) L[a * 3 + b] += share * g[(1 + a) * 3 + b];
        }
        const bool wet = fluid > 0;
        if (density) density[q] = wet ? is[0] / fluid : 1;
        for (int a = 0; a < d && u; a++) u[a * size + q] = all > 0 ? (is[1 + a] + v[a]) / all : 0;
        if (wet) for (double& one : L) one /= fluid;
        for (int a = 0; a < d && gradient; a++)
            for (int b = 0; b < d; b++) gradient[(a * d + b) * size + q] = L[a * 3 + b];
        if (!theta) return;
        double widens = 0;
        for (int a = 0; a < d; a++) widens += L[a * 4];
        for (int a = 0; a < d; a++)
            for (int b = a; b < d; b++)
            {
                double& to = theta[at(d, a, b) * size + q];
                if (!wet) to = a == b ? law.heat : 0;
                else if (!law.newton) to = is[1 + d + at(d, a, b)] / fluid;
                else to = is[1 + d] / fluid * ((a == b) - law.tau * (L[a * 3 + b] + L[b * 3 + a] - (a == b && !law.bath ? 2 * widens / (d + inner) : 0)));
            }
    });
    p.left = -1;
}

CellsMeasure Cells::measure()
{
    Parts& p = *own;
    const int d = p.d;
    if (p.left < 0) near();
    shares(), slopes();
    const double box = std::pow(SIDE, d), sound = 1 + 2.0 / (d + inner);
    double wet = 0;
    for (long i = 0; i < p.N; i++) wet += p.room[i];
    std::vector<CellsMeasure> each(p.crew.size);
    p.each(p.N, [&](long i, int thread)
    {
        CellsMeasure& m = each[thread];
        const double *const is = p.is.data() + i * values, *const g = p.slope.data() + i * values * 3;
        const double amount = p.kept[i * values] / box, part = p.room[i] / box;
        double t[6], square = 0, heat = 0, exchange = 0, strain = 0, spin = 0, widens = 0;
        const auto L = [&](int a, int b) { return g[(1 + a) * 3 + b]; };
        for (int a = 0; a < d; a++) widens += L(a, a);
        for (int a = 0; a < d; a++)
            for (int b = a; b < d; b++)
                t[at(d, a, b)] = law.newton ? is[1 + d] * ((a == b) - law.tau * (L(a, b) + L(b, a) - (a == b && !law.bath ? 2 * widens / (d + inner) : 0))) : is[1 + d + at(d, a, b)];
        for (int a = 0; a < d; a++)
        {
            square += is[1 + a] * is[1 + a], heat += t[a];
            for (int b = 0; b < d; b++) exchange -= t[at(d, a, b)] * L(a, b), strain += std::pow(0.5 * (L(a, b) + L(b, a)), 2), spin += 0.5 * std::pow(L(a, b) - L(b, a), 2);
        }
        const double within = law.newton ? is[1 + d] : inner ? is[values - 1] : 0, least = least_of(d, t);
        const double whole = d == 2 ? t[0] * t[1] - t[2] * t[2] : t[0] * (t[1] * t[2] - t[5] * t[5]) - t[3] * (t[3] * t[2] - t[5] * t[4]) + t[4] * (t[3] * t[5] - t[1] * t[4]);
        const double evenly = law.newton ? within : (heat + inner * within) / (d + inner);
        m.motion += 0.5 * amount * square;
        m.warmth += 0.5 * amount * (law.newton ? (d + inner) * within : heat + inner * within);
        m.information += amount * ((law.newton ? 0.5 * (d + inner) * std::log(within) : (least > 0 ? 0.5 * std::log(whole) : 0) + (inner ? 0.5 * inner * std::log(within) : 0)) - std::log(is[0]));
        m.exchange += amount * exchange, m.strain += strain * part, m.spin += spin * part;
        m.least_heat = std::min(m.least_heat, heat / d), m.most_heat = std::max(m.most_heat, heat / d);
        m.most_speed = std::max(m.most_speed, std::sqrt(square)), m.most_strain = std::max(m.most_strain, std::sqrt(strain));
        m.broken += (law.newton ? !(within > 0) : !(least > 0)) * p.room[i] / wet;
        if (state.ladder.order > 2)
        {
            double kept[2];
            state.part_of(is, kept);
            m.held_back += (kept[0] < 1 + 1e-9 || (state.ladder.order > 3 && kept[1] < 1 + 1e-9)) * p.room[i] / wet;
        }
        m.least_density = std::min(m.least_density, is[0]), m.most_density = std::max(m.most_density, is[0]);
        m.mach = std::max(m.mach, std::sqrt(square / (sound * evenly)));
        m.kept[0] += amount;
        for (int a = 0; a < d; a++) m.kept[1 + a] += amount * is[1 + a];
    });
    CellsMeasure all;
    for (const CellsMeasure& m : each)
    {
        all.motion += m.motion, all.warmth += m.warmth, all.information += m.information, all.exchange += m.exchange, all.strain += m.strain, all.spin += m.spin;
        all.broken += m.broken, all.held_back += m.held_back;
        all.least_heat = std::min(all.least_heat, m.least_heat), all.most_heat = std::max(all.most_heat, m.most_heat);
        all.most_speed = std::max(all.most_speed, m.most_speed), all.most_strain = std::max(all.most_strain, m.most_strain);
        all.least_density = std::min(all.least_density, m.least_density), all.most_density = std::max(all.most_density, m.most_density);
        all.mach = std::max(all.mach, m.mach);
        for (int k = 0; k < 4; k++) all.kept[k] += m.kept[k];
    }
    all.passed = p.passed / (all.kept[0] * box);
    return all;
}

} // namespace flowfield
