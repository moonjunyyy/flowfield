#include "gas.h"
#include "diagonals.h"
#include "gas_card.h"
#include "state.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace flowfield {
namespace {

using m00nny::device::Aligned;
using m00nny::device::Crew;

constexpr double SIDE = 6.283185307179586476925;
constexpr int GHOSTS = 2;

} // namespace

struct Gas::Parts
{
    int n, d, values;
    long rows, size, wide;                      // lines along the last axis; places; numbers of a line with what is beyond its ends
    double cell;
    Crew crew;
    Aligned<double> y, first, rate;             // [value][places]: what is kept
    Aligned<double> w;                          // [value][line][GHOSTS + n + GHOSTS]: rho, u, Theta or the heat, the inner heat
    Aligned<double> over[3];                    // [value][places]: over the face before each place
    Aligned<double> pull, velocity, given, density;     // of hold(); not a number: kept
    bool holds = false;
    std::vector<std::array<double, 3>> pushed;  // for each thread
    std::vector<Aligned<double>> directions;    // Lanczos'
    std::unique_ptr<GasCard> card;              // where the steps are done, if not here
    bool away = false;                          // what is on the card is newer than y
    bool stale = true;                          // and the other way round
    Aligned<double> root, press, stream;        // sqrt(rho) in the places; rho Theta and what it lets through at their corners

    Parts(const Law& law, int values, int threads)
        : n(law.grid), d(law.dimensions), values(values), rows(d == 3 ? static_cast<long>(n) * n : n), size(rows * n), wide(n + 2 * GHOSTS),
          cell(SIDE / n), crew(threads), y(size * values), first(size * values), rate(size * values), w(rows * wide * values), pushed(crew.size, {0, 0, 0})
    {
        for (int a = 0; a < d; a++) over[a] = Aligned<double>(size * values);
    }
    /* act(line) for every line, shared among the threads in runs that stay together. */
    template <typename F>
    void lines(F&& act, long count = 0)
    {
        if (!count) count = rows;
        const std::function<void(int)> part = [&](int thread)
        {
            const long from = count * thread / crew.size, to = count * (thread + 1) / crew.size;
            for (long r = from; r < to; r++)
                if constexpr (std::is_invocable_v<F, long, int>) act(r, thread);
                else act(r);
        };
        crew.run(part);
    }
    long moved(long row, int axis, int by) const        // the line so many places away along an axis that is not the last
    {
        if (d == 2 || axis == 1)
        {
            const long head = d == 2 ? 0 : row / n * n, here = row - head;
            return head + (here + by + n) % n;
        }
        return (row + static_cast<long>(by) * n + rows) % rows;
    }
    const double* line(int value, long row) const { return w.get() + (value * rows + row) * wide + GHOSTS; }
    const double* near(int value, long row, int axis, int by) const { return axis == d - 1 ? line(value, row) + by : line(value, moved(row, axis, by)); }
    const double* near(int value, long row, int a, int by, int b, int also) const
    {
        if (a != d - 1) row = moved(row, a, by), by = 0;
        if (b != d - 1) row = moved(row, b, also), also = 0;
        return line(value, row) + by + also;
    }
    /* What is kept -> what it means, and what is beyond the ends of each line. */
    void read(const Gas& gas, const double* now)
    {
        lines([&](long r)
        {
            double *to[MOST_VALUES];
            const double* from[MOST_VALUES];
            for (int v = 0; v < values; v++) to[v] = w.get() + (v * rows + r) * wide + GHOSTS, from[v] = now + v * size + r * n;
            const int freedom = d + gas.inner;
            const bool round = gas.law.newton;
#pragma GCC ivdep
            for (int q = 0; q < n; q++) to[0][q] = from[0][q];
            for (int i = 1; i <= d; i++)
#pragma GCC ivdep
                for (int q = 0; q < n; q++) to[i][q] = from[i][q] / from[0][q];
            if (round)
                for (int q = 0; q < n; q++)
                {
                    double motion = 0;
                    for (int i = 1; i <= d; i++) motion += to[i][q] * to[i][q];
                    to[d + 1][q] = (2 * from[d + 1][q] / from[0][q] - motion) / freedom;
                }
            else
            {
                if (gas.ladder.order > 2)
                {
                    static thread_local std::vector<double> room;       // the moments
                    room.resize(static_cast<std::size_t>(gas.ladder.fields) * n);
                    for (int f = d; f < gas.ladder.fields; f++)
#pragma GCC ivdep
                        for (int q = 0; q < n; q++) to[1 + f][q] = from[1 + f][q] / from[0][q];
                    for (int f = 0; f < gas.ladder.fields; f++) std::copy(to[1 + f], to[1 + f] + n, room.data() + f * n);
                    for (const Moments::Term& term : gas.moments.up)
                    {
                        double* const out = to[1 + term.to];
                        const double *const k = to[1 + term.cumulant], *const m = room.data() + term.moment * n, share = term.share;
#pragma GCC ivdep
                        for (int q = 0; q < n; q++) out[q] -= share * k[q] * m[q];
                    }
                    double is[MOST_VALUES], part[2];
                    for (int q = 0; q < n; q++)
                    {
                        for (int v = 1 + d; v <= gas.ladder.fields; v++) is[v] = to[v][q];
                        gas.state.part_of(is, part);
                        for (int order = 3; order <= gas.ladder.order; order++)
                            if (part[order - 3] < 1)
                                for (int f = gas.ladder.first[order]; f < gas.ladder.first[order + 1]; f++) to[1 + f][q] *= part[order - 3];
                    }
                }
                else
                for (int i = 0; i < d; i++)
                    for (int j = i; j < d; j++)
                    {
                        const int v = 1 + d + at(d, i, j);
#pragma GCC ivdep
                        for (int q = 0; q < n; q++) to[v][q] = from[v][q] / from[0][q] - to[1 + i][q] * to[1 + j][q];
                    }
                if (gas.inner)
#pragma GCC ivdep
                    for (int q = 0; q < n; q++) to[values - 1][q] = from[values - 1][q] / from[0][q];
            }
            for (int v = 0; v < values; v++)
                for (int g = 0; g < GHOSTS; g++) to[v][-1 - g] = to[v][n - 1 - g], to[v][n + g] = to[v][g];
        });
    }
    /* change(what a place is: rho, u, Theta.., thread, place) for every place, of the state y. */
    template <typename F>
    void places(const Gas& gas, F&& change)
    {
        read(gas, y.get());
        lines([&](long r, int thread)
        {
            const double* from[MOST_VALUES];
            for (int v = 0; v < values; v++) from[v] = line(v, r);
            double is[MOST_VALUES];
            for (int q = 0; q < n; q++)
            {
                for (int v = 0; v < values; v++) is[v] = from[v][q];
                change(is, thread, r * n + q);
                gas.state.keep(is, y.get() + r * n + q, size);
            }
        });
    }
};

Gas::Gas(const Law& law, int inner, int threads, const std::string& device, bool single)
    : state(law, inner), law(state.law), ladder(state.ladder), moments(state.moments), inner(inner), pairs(state.pairs), values(state.values)
{
    if (law.dimensions != 2 && law.dimensions != 3) throw std::invalid_argument("a gas has 2 or 3 dimensions");
    if (law.grid < 8) throw std::invalid_argument("the grid is too small");
    if (!(law.tau > 0) || !(law.heat > 0) || inner < 0 || !(law.power >= 0)) throw std::invalid_argument("tau and heat are above 0, and power not below");
    own = std::make_unique<Parts>(law, values, threads);
    if (device != "cpu") own->card = std::make_unique<GasCard>(state, device, single);
    set(nullptr, nullptr, nullptr);
}

Gas::~Gas() = default;

/* y as it is now, here; `changes`: and it is about to be changed here. */
void Gas::home(bool changes)
{
    Parts& p = *own;
    if (!p.card) return;
    if (p.away) p.card->take(p.y.get());
    p.away = false;
    p.stale = p.stale || changes;
}

GasCard* Gas::card()
{
    Parts& p = *own;
    if (p.card && p.stale) p.card->put(p.y.get()), p.stale = false;
    return p.card.get();
}

void Gas::set(const double* density, const double* u, const double* theta)
{
    Parts& p = *own;
    const int d = p.d;
    p.away = false, p.stale = true;
    if (density)
        for (long q = 0; q < p.size; q++)
            if (!(density[q] > 0)) throw std::invalid_argument("a density is above 0 everywhere");
    p.lines([&](long r)
    {
        double is[MOST_VALUES] = {};
        for (long q = r * p.n; q < (r + 1) * p.n; q++)
        {
            is[0] = density ? density[q] : 1;
            for (int i = 0; i < d; i++) is[1 + i] = u ? u[i * p.size + q] : 0;
            double heat = 0;
            for (int i = 0; i < d; i++) heat += theta ? theta[i * p.size + q] / d : law.heat / d;
            if (law.newton) is[1 + d] = heat;
            else
            {
                for (int s = 0; s < pairs; s++) is[1 + d + s] = theta ? theta[s * p.size + q] : s < d ? law.heat : 0;
                if (inner) is[values - 1] = heat;
            }
            state.keep(is, p.y.get() + q, p.size);
        }
    });
}

void Gas::carry(const Gas& from)
{
    if (from.law.grid != law.grid || from.law.dimensions != law.dimensions) throw std::invalid_argument("the grids are not the same");
    const_cast<Gas&>(from).home(false);
    home(true);
    const Parts& o = *from.own;
    if (from.values == values && from.ladder.order == ladder.order && from.inner == inner && from.law.newton == law.newton)
    {
        std::copy(o.y.get(), o.y.get() + o.y.size, own->y.get());
        return;
    }
    std::vector<double> density(o.size), u(o.size * o.d), theta(o.size * pairs);
    const_cast<Gas&>(from).get(density.data(), u.data(), nullptr, theta.data());
    set(density.data(), u.data(), theta.data());
}

void Gas::hold(const double* rate, const double* velocity, const double* heat, const double* density)
{
    Parts& p = *own;
    p.holds = rate != nullptr;
    if (p.card) { p.card->hold(rate, velocity, heat, density); return; }
    if (!rate) return;
    if (!p.pull.size) p.pull = Aligned<double>(p.size), p.velocity = Aligned<double>(p.size * p.d), p.given = Aligned<double>(p.size), p.density = Aligned<double>(p.size);
    std::copy(rate, rate + p.size, p.pull.get());
    std::copy(velocity, velocity + p.size * p.d, p.velocity.get());
    std::copy(heat, heat + p.size, p.given.get());
    std::copy(density, density + p.size, p.density.get());
}

void Gas::kick(const double* momentum)
{
    Parts& p = *own;
    home(true);
    p.read(*this, p.y.get());
    p.lines([&](long r)
    {
        double is[MOST_VALUES] = {};
        for (int q = 0; q < p.n; q++)
        {
            for (int v = 0; v < values; v++) is[v] = p.line(v, r)[q];
            for (int i = 0; i < p.d; i++) is[1 + i] += momentum[i * p.size + r * p.n + q] / is[0];
            state.keep(is, p.y.get() + r * p.n + q, p.size);
        }
    });
}

void Gas::get(double* density, double* u, double* gradient, double* theta)
{
    Parts& p = *own;
    const int d = p.d, n = p.n;
    home(false);
    p.read(*this, p.y.get());
    p.lines([&](long r)
    {
        const long to = r * n;
        const double half = 0.5 / p.cell;
        if (density) std::copy(p.line(0, r), p.line(0, r) + n, density + to);
        for (int i = 0; i < d && u; i++) std::copy(p.line(1 + i, r), p.line(1 + i, r) + n, u + i * p.size + to);
        const auto slope = [&](int i, int j, int q) { return half * (p.near(1 + i, r, j, 1)[q] - p.near(1 + i, r, j, -1)[q]); };
        for (int i = 0; i < d && gradient; i++)
            for (int j = 0; j < d; j++)
                for (int q = 0; q < n; q++) gradient[(i * d + j) * p.size + to + q] = slope(i, j, q);
        if (!theta) return;
        if (!law.newton)
            for (int s = 0; s < pairs; s++) std::copy(p.line(1 + d + s, r), p.line(1 + d + s, r) + n, theta + s * p.size + to);
        else
            for (int q = 0; q < n; q++)         // what it is for a short tau
            {
                const double heat = p.line(1 + d, r)[q];
                double widens = 0;
                for (int i = 0; i < d; i++) widens += slope(i, i, q);
                for (int i = 0; i < d; i++)
                    for (int j = i; j < d; j++)
                        theta[at(d, i, j) * p.size + to + q] = heat * ((i == j) - law.tau * (slope(i, j, q) + slope(j, i, q) - (i == j && !law.bath ? 2 * widens / (d + inner) : 0)));
            }
    });
}

void Gas::rates(const double* now, double* out)
{
    Parts& p = *own;
    const int d = p.d, n = p.n, freedom = d + inner;
    p.read(*this, now);
    p.lines([&](long r)
    {
        for (int a = 0; a < d; a++)
        {
            const double* in[4][MOST_VALUES];
            const double* const* places[4];
            double* flux[MOST_VALUES];
            for (int v = 0; v < values; v++)
            {
                for (int s = 0; s < 4; s++) in[s][v] = p.near(v, r, a, s - 2);
                flux[v] = p.over[a].get() + v * p.size + r * n;
            }
            for (int s = 0; s < 4; s++) places[s] = in[s];
            if (ladder.order > 2) kernels().stairs(ladder, moments, a, inner > 0, farthest(), places, flux, n);
            else kernels().faces(d, a, law.newton, inner > 0, freedom, places, flux, n);
            if (!law.newton) continue;
            const double one = 1 / p.cell, across = 0.25 / p.cell;     // the friction and the conduction of a short tau
            const double *here[MOST_VALUES], *back[MOST_VALUES];
            for (int v = 0; v < values; v++) here[v] = p.line(v, r), back[v] = p.near(v, r, a, -1);
            const double *side[3][3][4];        // u_i beside the face, along m
            for (int i = 0; i < d; i++)
                for (int m = 0; m < d; m++)
                    if (m != a) side[i][m][0] = p.near(1 + i, r, m, 1), side[i][m][1] = p.near(1 + i, r, m, -1),
                                side[i][m][2] = p.near(1 + i, r, a, -1, m, 1), side[i][m][3] = p.near(1 + i, r, a, -1, m, -1);
            const double conducts = law.cut ? 0.5 * (2 * d + inner) : 0;
#pragma GCC ivdep
            for (int q = 0; q < n; q++)
            {
                double L[3][3];
                for (int i = 0; i < d; i++)
                    for (int m = 0; m < d; m++)
                        L[i][m] = m == a ? one * (here[1 + i][q] - back[1 + i][q]) : across * (side[i][m][0][q] - side[i][m][1][q] + side[i][m][2][q] - side[i][m][3][q]);
                double widens = 0;
                for (int i = 0; i < d; i++) widens += L[i][i];
                const double thick = 0.5 * law.tau * (here[0][q] * here[1 + d][q] + back[0][q] * back[1 + d][q]);
                double work = 0;
                for (int i = 0; i < d; i++)
                {
                    const double drag = -thick * (L[i][a] + L[a][i] - (i == a && !law.bath ? 2 * widens / freedom : 0));
                    flux[1 + i][q] += drag, work += 0.5 * (here[1 + i][q] + back[1 + i][q]) * drag;
                }
                flux[1 + d][q] += work - conducts * thick * one * (here[1 + d][q] - back[1 + d][q]);
            }
        }
    });
    p.lines([&](long r)
    {
        for (int v = 0; v < values; v++)
        {
            double* const to = out + v * p.size + r * n;
            std::fill(to, to + n, 0.0);
            for (int a = 0; a < d; a++)
            {
                const double* const f = p.over[a].get() + v * p.size;
                const double* const from = f + r * n;
                if (a == d - 1)
                {
#pragma GCC ivdep
                    for (int q = 0; q < n - 1; q++) to[q] += from[q] - from[q + 1];
                    to[n - 1] += from[n - 1] - from[0];
                }
                else
                {
                    const double* const next = f + p.moved(r, a, 1) * n;
#pragma GCC ivdep
                    for (int q = 0; q < n; q++) to[q] += from[q] - next[q];
                }
            }
#pragma GCC ivdep
            for (int q = 0; q < n; q++) to[q] /= p.cell;
        }
    });
}

double Gas::farthest() const { return state.farthest(); }

void Gas::relax(double time)
{
    if (law.newton && !law.bath) return;
    own->places(*this, [&](double* is, int, long) { state.relax(is, time); });
}

void Gas::held(double time)
{
    Parts& p = *own;
    if (!p.holds) return;
    const double room = std::pow(p.cell, p.d);
    p.places(*this, [&](double* is, int thread, long q)
    {
        if (!(p.pull.get()[q] > 0)) return;
        double v[3] = {}, gave[3];
        const double before = is[0], density = p.density.get()[q];
        for (int i = 0; i < p.d; i++) v[i] = p.velocity.get()[i * p.size + q];
        state.held(is, time, p.pull.get()[q], v, p.given.get()[q], density, gave);
        for (int i = 0; i < p.d && std::isnan(density); i++) p.pushed[thread][i] += before * gave[i] * room;
    });
}

void Gas::push(double* out)
{
    if (own->card) { own->card->push(out); return; }
    for (int i = 0; i < law.dimensions; i++)
    {
        out[i] = 0;
        for (auto& one : own->pushed) out[i] += one[i], one[i] = 0;
    }
}

/* exp(- time D) of each part of Theta (and of the inner heat), with the A of the Theta there is. With q = sqrt(rho) Theta_ij the operator is
the symmetric B = rho^-1/2 G' (rho Theta) G rho^-1/2, G the slope at the corners between the places: never below 0. */
void Gas::cut(double time)
{
    Parts& p = *own;
    if (!law.cut || law.newton) return;
    const int d = p.d, n = p.n;
    const long N = p.size;
    if (!p.root.size) p.root = Aligned<double>(N), p.press = Aligned<double>(N * pairs), p.stream = Aligned<double>(N * d);
    p.read(*this, p.y.get());
    const auto corner = [&](long r, int k, long* lines) { lines[0] = r; lines[1] = d == 3 ? p.moved(r, 1, 1) : p.moved(r, 0, 1); if (d == 3) lines[2] = p.moved(r, 0, k), lines[3] = p.moved(lines[1], 0, k); };
    const int around = d == 3 ? 4 : 2;          // lines about a corner
    p.lines([&](long r)
    {
        long beside[4];
        corner(r, 1, beside);
        double* const root = p.root.get() + r * n;
        for (int q = 0; q < n; q++) root[q] = std::sqrt(p.line(0, r)[q]);
        for (int s = 0; s < pairs; s++)
        {
            double* const to = p.press.get() + s * N + r * n;
            std::fill(to, to + n, 0.0);
            for (int c = 0; c < around; c++)
            {
                const double *const rho = p.line(0, beside[c]), *const t = p.line(1 + d + s, beside[c]);
#pragma GCC ivdep
                for (int q = 0; q < n; q++) to[q] += (rho[q] * t[q] + rho[q + 1] * t[q + 1]) / (2 * around);
            }
        }
    });
    // out = B in
    const double scale = 1 / (around * p.cell);
    const auto apply = [&](const double* in, double* out)
    {
        p.lines([&](long r)                     // the slope at the corner after each place, and what the pressure lets through
        {
            long beside[4];
            corner(r, 1, beside);
            const double *x[4], *root[4];
            for (int c = 0; c < around; c++) x[c] = in + beside[c] * n, root[c] = p.root.get() + beside[c] * n;
            const auto one = [&](int q, int next)
            {
                double a[4], b[4], g[3], f[3];
                for (int c = 0; c < around; c++) a[c] = x[c][q] / root[c][q], b[c] = x[c][next] / root[c][next];
                if (d == 2) g[0] = a[1] + b[1] - a[0] - b[0], g[1] = b[0] + b[1] - a[0] - a[1];
                else
                {
                    g[0] = a[2] + b[2] + a[3] + b[3] - a[0] - b[0] - a[1] - b[1];
                    g[1] = a[1] + b[1] + a[3] + b[3] - a[0] - b[0] - a[2] - b[2];
                    g[2] = b[0] + b[1] + b[2] + b[3] - a[0] - a[1] - a[2] - a[3];
                }
                const long here = r * n + q;
                for (int i = 0; i < d; i++)
                {
                    f[i] = 0;
                    for (int j = 0; j < d; j++) f[i] += p.press.get()[at(d, i, j) * N + here] * g[j];
                    p.stream.get()[i * N + here] = f[i] * scale * scale;
                }
            };
#pragma GCC ivdep
            for (int q = 0; q < n - 1; q++) one(q, q + 1);
            one(n - 1, 0);
        });
        p.lines([&](long r)
        {
            long beside[4];                     // the corners before
            beside[0] = r, beside[1] = d == 3 ? p.moved(r, 1, -1) : p.moved(r, 0, -1);
            if (d == 3) beside[2] = p.moved(r, 0, -1), beside[3] = p.moved(beside[1], 0, -1);
            const double* const root = p.root.get() + r * n;
            double* const to = out + r * n;
            const auto one = [&](int q, int back)
            {
                double sum = 0;
                for (int c = 0; c < around; c++)
                {
                    const long high = beside[c] * n + q, low = beside[c] * n + back;
                    const double *const f0 = p.stream.get(), *const f1 = f0 + N, *const f2 = f1 + N;
                    const double first = d == 2 ? (c ? 1.0 : -1.0) : (c & 2 ? 1.0 : -1.0);
                    sum += first * (f0[high] + f0[low]);
                    if (d == 2) sum += f1[low] - f1[high];
                    else sum += (c & 1 ? 1.0 : -1.0) * (f1[high] + f1[low]) + f2[low] - f2[high];
                }
                to[q] = sum / root[q];
            };
            one(0, n - 1);
#pragma GCC ivdep
            for (int q = 1; q < n; q++) one(q, q - 1);
        });
    };
    std::vector<double> sums(p.crew.size);
    const auto product = [&](const double* a, const double* b)
    {
        std::fill(sums.begin(), sums.end(), 0.0);
        p.lines([&](long r, int thread)
        {
            double sum = 0;
#pragma GCC ivdep
            for (long q = r * n; q < (r + 1) * n; q++) sum += a[q] * b[q];
            sums[thread] += sum;
        });
        double all = 0;
        for (const double one : sums) all += one;
        return all;
    };
    const auto direction = [&](std::size_t i) -> double*
    {
        while (p.directions.size() <= i) p.directions.emplace_back(N);
        return p.directions[i].get();
    };
    const int last = ladder.first[ladder.order], parts = ladder.fields - last;         // the cumulants at the end of the ladder; the small ones need no more digits than the largest
    turns = 0;
    double whole = 0;
    for (int pass = 0; pass < 2; pass++)
        for (int s = 0; s < parts + (inner > 0); s++)
        {
            const bool within = s == parts;
            const int value = 1 + last + s;
            double* const v = direction(0);
            const double* const root = p.root.get();
            p.lines([&](long r) { for (int q = 0; q < n; q++) v[r * n + q] = root[r * n + q] * p.line(value, r)[q]; });
            const double mean = product(v, root) / product(root, root);
            p.lines([&](long r) { for (long q = r * n; q < (r + 1) * n; q++) v[q] -= mean * root[q]; });
            const double norm = std::sqrt(product(v, v));
            if (!pass) { whole = std::max(whole, norm); continue; }
            if (norm <= 1e-14 * std::sqrt(static_cast<double>(N)) * std::pow(law.heat, 0.5 * ladder.order) || norm <= 1e-3 * law.close * whole) continue;
            const auto f = [&](double a)
            {
                a = std::max(a, 0.0);
                return std::exp(-time * (within ? a / (1 / law.tau + std::sqrt(2 * a)) : ladder.order * a / (1 / law.tau + std::sqrt((ladder.order + 1) * a))));
            };
            p.lines([&](long r) { for (long q = r * n; q < (r + 1) * n; q++) v[q] /= norm; });
            const std::vector<double> weight = through(direction, apply, product, [&](auto&& act) { p.lines([&](long r) { act(r * n, (r + 1) * n); }); },
                                                       f, std::min(1.0, law.close * whole / norm), turns);
            p.lines([&](long r)
            {
                double* const to = p.y.get() + value * N + r * n;      // rho (u u + Theta), or rho times the inner heat
                const double* const is = p.line(value, r);
                for (int q = 0; q < n; q++)
                {
                    double sum = 0;
                    for (std::size_t i = 0; i < weight.size(); i++) sum += weight[i] * p.directions[i].get()[r * n + q];
                    to[q] += root[r * n + q] * (norm * sum + root[r * n + q] * (mean - is[q]));
                }
            });
        }
}

/* The widest motions get faster in proportion, so that the energy grows by the power and the momentum by nothing. */
void Gas::drive(double time)
{
    Parts& p = *own;
    if (!(law.power > 0)) return;
    const int d = p.d, n = p.n;
    p.read(*this, p.y.get());
    const std::vector<std::array<int, 3>> waves = widest(law);
    std::vector<double> cosine(n), sine(n);
    for (int q = 0; q < n; q++) cosine[q] = std::cos(q * p.cell), sine[q] = std::sin(q * p.cell);
    const std::size_t each = waves.size() * 2 * d;
    std::vector<double> sums(each * p.crew.size, 0.0), push(p.size * d);
    const auto turn = [&](const std::array<int, 3>& k, long r, int q)
    {
        const long at = d == 2 ? k[0] * r + k[1] * q : k[0] * (r / n) + k[1] * (r % n) + static_cast<long>(k[2]) * q;
        return static_cast<int>((at % n + n) % n);
    };
    p.lines([&](long r, int thread)
    {
        double* const sum = sums.data() + each * thread;
        for (std::size_t w = 0; w < waves.size(); w++)
            for (int q = 0; q < n; q++)
            {
                const int t = turn(waves[w], r, q);
                for (int i = 0; i < d; i++) sum[(w * d + i) * 2] += p.line(1 + i, r)[q] * cosine[t], sum[(w * d + i) * 2 + 1] += p.line(1 + i, r)[q] * sine[t];
            }
    });
    for (int thread = 1; thread < p.crew.size; thread++)
        for (std::size_t s = 0; s < each; s++) sums[s] += sums[each * thread + s];
    std::vector<std::array<double, 4>> parts(p.crew.size, {0, 0, 0, 0});        // the mass that moves with it, and the mass
    p.lines([&](long r, int thread)
    {
        for (int q = 0; q < n; q++)
        {
            for (std::size_t w = 0; w < waves.size(); w++)
            {
                const int t = turn(waves[w], r, q);
                for (int i = 0; i < d; i++) push[i * p.size + r * n + q] += 2.0 / p.size * (sums[(w * d + i) * 2] * cosine[t] + sums[(w * d + i) * 2 + 1] * sine[t]);
            }
            for (int i = 0; i < d; i++) parts[thread][i] += p.line(0, r)[q] * push[i * p.size + r * n + q];
            parts[thread][3] += p.line(0, r)[q];
        }
    });
    std::array<double, 4> all = {0, 0, 0, 0};
    for (const auto& one : parts)
        for (int i = 0; i < 4; i++) all[i] += one[i];
    double along = 0, square = 0;
    for (long r = 0; r < p.rows; r++)
        for (int q = 0; q < n; q++)
            for (int i = 0; i < d; i++)
            {
                double& one = push[i * p.size + r * n + q];
                one -= all[i] / all[3];
                along += p.line(0, r)[q] * p.line(1 + i, r)[q] * one / p.size, square += p.line(0, r)[q] * one * one / p.size;
            }
    if (!(square > 0)) return;
    const double by = (std::sqrt(along * along + 2 * square * law.power * time) - along) / square;      // along by + square by^2 / 2 = power time
    p.places(*this, [&](double* is, int, long q) { for (int i = 0; i < d; i++) is[1 + i] += by * push[i * p.size + q]; });
}

void Gas::step(double dt, int count)
{
    Parts& p = *own;
    if (GasCard* const there = card()) { p.away = true; there->step(dt, count, turns); return; }
    cut(0.5 * dt);
    for (int i = 0; i < count; i++)
    {
        drive(dt);
        relax(0.5 * dt), held(0.5 * dt);
        // what a wall or a wind has just set off may be faster than when the step was chosen
        const int parts = std::clamp(static_cast<int>(std::ceil(dt / (1.25 * carried_step()) - 1e-9)), 1, 1000);
        const double part = dt / parts;
        for (int one = 0; one < parts; one++)
        {
        std::copy(p.y.get(), p.y.get() + p.y.size, p.first.get());
        const double keeps[3] = {0, 0.75, 1.0 / 3};             // the third order way that lets nothing swing (Shu and Osher)
        for (const double kept : keeps)
        {
            rates(p.y.get(), p.rate.get());
            p.lines([&](long r)
            {
                double *const y = p.y.get() + r * p.n, *const a = p.first.get() + r * p.n, *const f = p.rate.get() + r * p.n;
#pragma GCC ivdep
                for (int q = 0; q < p.n; q++) y[q] = kept * a[q] + (1 - kept) * (y[q] + part * f[q]);
            }, p.rows * values);
        }
        }
        held(0.5 * dt), relax(0.5 * dt);
        cut(i + 1 < count ? dt : 0.5 * dt);
    }
}

double Gas::longest_step()
{
    const double dt = carried_step();
    return law.newton ? dt : std::min(dt, law.tau);
}

/* The longest time over which nothing goes farther than to the next place. */
double Gas::carried_step()
{
    if (GasCard* const there = card()) return there->carried_step();
    Parts& p = *own;
    const int d = p.d;
    p.read(*this, p.y.get());
    std::vector<double> most(p.crew.size, 0.0), hot(p.crew.size, 0.0);
    const double sound = 1 + 2.0 / (d + inner);
    p.lines([&](long r, int thread)
    {
        for (int q = 0; q < p.n; q++)
        {
            double sum = 0;
            for (int i = 0; i < d; i++) sum += std::abs(p.line(1 + i, r)[q]) + (law.newton ? std::sqrt(sound * p.line(1 + d, r)[q]) : farthest() * std::sqrt(p.line(1 + d + i, r)[q]));
            most[thread] = sum > most[thread] || std::isnan(sum) ? sum : most[thread];
            if (law.newton) hot[thread] = std::max(hot[thread], p.line(1 + d, r)[q]);
        }
    });
    double fast = 0, heat = 0;
    for (const double one : most) fast = one > fast || std::isnan(one) ? one : fast;
    for (const double one : hot) heat = std::max(heat, one);
    const double dt = 0.6 * p.cell / fast;
    return law.newton ? std::min(dt, 0.25 * p.cell * p.cell / (d * law.tau * heat)) : dt;
}

GasMeasure Gas::measure()
{
    Parts& p = *own;
    const int d = p.d;
    const double part = 1.0 / p.size, half = 0.5 / p.cell, sound = 1 + 2.0 / (d + inner);
    std::vector<double> theta(p.size * pairs);
    get(nullptr, nullptr, nullptr, theta.data());
    std::vector<GasMeasure> each(p.crew.size);
    p.lines([&](long r, int thread)
    {
        GasMeasure& m = each[thread];
        for (int q = 0; q < p.n; q++)
        {
            const double density = p.line(0, r)[q];
            double t[6], L[3][3], square = 0, heat = 0, exchange = 0, strain = 0, spin = 0;
            for (int s = 0; s < pairs; s++) t[s] = theta[s * p.size + r * p.n + q];
            for (int i = 0; i < d; i++)
            {
                square += std::pow(p.line(1 + i, r)[q], 2), heat += t[i];
                for (int j = 0; j < d; j++) L[i][j] = half * (p.near(1 + i, r, j, 1)[q] - p.near(1 + i, r, j, -1)[q]);
            }
            for (int i = 0; i < d; i++)
                for (int j = 0; j < d; j++)
                    exchange -= t[at(d, i, j)] * L[i][j], strain += std::pow(0.5 * (L[i][j] + L[j][i]), 2), spin += 0.5 * std::pow(L[i][j] - L[j][i], 2);
            const double within = law.newton ? p.line(1 + d, r)[q] : inner ? p.line(values - 1, r)[q] : 0, least = least_of(d, t);
            const double whole = d == 2 ? t[0] * t[1] - t[2] * t[2] : t[0] * (t[1] * t[2] - t[5] * t[5]) - t[3] * (t[3] * t[2] - t[5] * t[4]) + t[4] * (t[3] * t[5] - t[1] * t[4]);
            const double even = law.newton ? within : (heat + inner * within) / (d + inner);
            m.motion += 0.5 * density * square * part;
            m.warmth += 0.5 * density * (law.newton ? (d + inner) * within : heat + inner * within) * part;
            m.information += density * (law.newton ? 0.5 * (d + inner) * std::log(within) : (least > 0 ? 0.5 * std::log(whole) : 0) + (inner ? 0.5 * inner * std::log(within) : 0)) * part - density * std::log(density) * part;
            m.exchange += density * exchange * part, m.strain += strain * part, m.spin += spin * part;
            m.least_heat = std::min(m.least_heat, heat / d), m.most_heat = std::max(m.most_heat, heat / d);
            m.most_speed = std::max(m.most_speed, std::sqrt(square)), m.most_strain = std::max(m.most_strain, std::sqrt(strain));
            m.broken += (law.newton ? !(within > 0) : !(least > 0)) * part;
            if (ladder.order > 2)
            {
                double is[MOST_VALUES], part[2];
                for (int f = d; f < ladder.fields; f++) is[1 + f] = p.line(1 + f, r)[q];
                state.part_of(is, part);
                m.held_back += (part[0] < 1 + 1e-9 || (ladder.order > 3 && part[1] < 1 + 1e-9)) / static_cast<double>(p.size);
            }
            m.least_density = std::min(m.least_density, density), m.most_density = std::max(m.most_density, density);
            m.mach = std::max(m.mach, std::sqrt(square / (sound * even)));
        }
    });
    GasMeasure all;
    for (const GasMeasure& m : each)
    {
        all.motion += m.motion, all.warmth += m.warmth, all.information += m.information, all.exchange += m.exchange, all.strain += m.strain, all.spin += m.spin;
        all.broken += m.broken;
        all.least_heat = std::min(all.least_heat, m.least_heat), all.most_heat = std::max(all.most_heat, m.most_heat);
        all.most_speed = std::max(all.most_speed, m.most_speed), all.most_strain = std::max(all.most_strain, m.most_strain);
        all.least_density = std::min(all.least_density, m.least_density), all.most_density = std::max(all.most_density, m.most_density);
        all.mach = std::max(all.mach, m.mach);
    }
    return all;
}

} // namespace flowfield
