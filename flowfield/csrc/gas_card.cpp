#include "gas_card.h"
#include "diagonals.h"
#include "device/on_card.h"

#include <array>
#include <cmath>
#include <stdexcept>

/* The kernels of the gas on the grid: state.cpp, gas.cpp and the faces and stairs of lanes.cpp, each place for itself. */
const char* const flowfield::GAS_KERNELS = R"(
// P: grid, dimensions, values, fields, pairs, inner, newton, order, bath, the first field of order 3, 4, 5, the terms of `up`, -, where the terms of over[a] begin (3), how many (3);
//    from TERMS on each term: to, cumulant, moment.   Q: tau, heat, cell, farthest, the most of a third and a fourth cumulant; from WAYS on of each field; from SHARES on of each term
#define MOST 36
#define TERMS 20
#define WAYS 8
#define SHARES 48

FUNCTION int pair(int d, int i, int j) { return i == j ? i : d == 2 ? 2 : i + j + 2; }

// the place so many farther along an axis, round the box
FUNCTION long beyond(int n, int d, long i, int axis, int by)
{
    long stride = 1;
    for (int a = d - 1; a > axis; a--) stride *= n;
    int c = (int)(i / stride % n), to = c + by;
    if (to < 0) to += n;
    if (to >= n) to -= n;
    return i + (long)(to - c) * stride;
}

FUNCTION REAL least_of(int d, const REAL* t)
{
    REAL least = t[0] * t[1] - t[d] * t[d];
    if (d == 3)
    {
        REAL whole = t[0] * (t[1] * t[2] - t[5] * t[5]) - t[3] * (t[3] * t[2] - t[5] * t[4]) + t[4] * (t[3] * t[5] - t[1] * t[4]);
        least = least < whole ? least : whole;
    }
    return least;
}

// State::read
FUNCTION void means_of(const REAL* kept, REAL* is, GLOBAL const int* P, GLOBAL const REAL* Q)
{
    int d = P[1], fields = P[3], inner = P[5], order = P[7];
    REAL one = 1 / kept[0], motion = 0;
    is[0] = kept[0];
    for (int i = 1; i <= d; i++) { is[i] = kept[i] * one; motion += is[i] * is[i]; }
    if (P[6]) { is[1 + d] = (2 * kept[1 + d] * one - motion) / (d + inner); return; }
    if (order > 2)
    {
        for (int f = d; f < fields; f++) is[1 + f] = kept[1 + f] * one;
        for (int k = 0; k < P[12]; k++)
        {
            GLOBAL const int* T = P + TERMS + 3 * k;
            is[1 + T[0]] -= Q[SHARES + k] * is[1 + T[1]] * (kept[1 + T[2]] * one);
        }
        REAL heat = 0;
        for (int i = 0; i < d; i++) heat += is[1 + d + i] / d;
        heat = heat > 0 ? heat : R(1e-30);
        for (int o = 3; o <= order; o++)
        {
            REAL sum = 0;
            for (int f = P[6 + o]; f < P[7 + o]; f++) sum += Q[WAYS + f] * is[1 + f] * is[1 + f];
            REAL size = sqrt(sum), most = Q[1 + o] * heat * (o == 3 ? sqrt(heat) : heat);
            if (size > most)
                for (int f = P[6 + o]; f < P[7 + o]; f++) is[1 + f] *= most / size;
        }
    }
    else
        for (int i = 0; i < d; i++)
            for (int j = i; j < d; j++) { int v = 1 + d + pair(d, i, j); is[v] = kept[v] * one - is[1 + i] * is[1 + j]; }
    if (inner) is[P[2] - 1] = kept[P[2] - 1] * one;
}

FUNCTION void raised(const REAL* is, REAL* m, GLOBAL const int* P, GLOBAL const REAL* Q)
{
    for (int f = 0; f < P[3]; f++) m[f] = is[1 + f];
    for (int k = 0; k < P[12]; k++)
    {
        GLOBAL const int* T = P + TERMS + 3 * k;
        m[T[0]] += Q[SHARES + k] * is[1 + T[1]] * m[T[2]];
    }
}

// State::keep
FUNCTION void keep(const REAL* is, GLOBAL REAL* y, long N, long i, GLOBAL const int* P, GLOBAL const REAL* Q)
{
    int d = P[1], fields = P[3], inner = P[5];
    REAL density = is[0], motion = 0;
    y[i] = density;
    for (int a = 0; a < d; a++) { y[(1 + a) * N + i] = density * is[1 + a]; motion += is[1 + a] * is[1 + a]; }
    if (P[6]) { y[(1 + d) * N + i] = R(0.5) * density * (motion + (d + inner) * is[1 + d]); return; }
    if (P[7] > 2)
    {
        REAL m[MOST];
        raised(is, m, P, Q);
        for (int f = d; f < fields; f++) y[(1 + f) * N + i] = density * m[f];
    }
    else
        for (int a = 0; a < d; a++)
            for (int b = a; b < d; b++) { int v = 1 + d + pair(d, a, b); y[v * N + i] = density * (is[1 + a] * is[1 + b] + is[v]); }
    if (inner) y[(P[2] - 1) * N + i] = density * is[P[2] - 1];
}

// State::mix
FUNCTION void spread_in(REAL* is, REAL share, const REAL* v, REAL heat, GLOBAL const int* P, GLOBAL const REAL* Q)
{
    int d = P[1];
    REAL own[MOST], other[MOST], even[MOST];
    for (int f = 0; f <= P[3]; f++) even[f] = f > d && f <= 2 * d ? heat : f > 0 && f <= d ? v[f - 1] : 0;
    raised(is, own, P, Q);
    raised(even, other, P, Q);
    for (int f = 0; f < P[3]; f++) { own[f] += share * (other[f] - own[f]); is[1 + f] = own[f]; }
    for (int k = 0; k < P[12]; k++)
    {
        GLOBAL const int* T = P + TERMS + 3 * k;
        is[1 + T[0]] -= Q[SHARES + k] * is[1 + T[1]] * own[T[2]];
    }
}

FUNCTION void state_at(GLOBAL const REAL* y, long N, long i, REAL* is, GLOBAL const int* P, GLOBAL const REAL* Q)
{
    REAL kept[MOST];
    for (int v = 0; v < P[2]; v++) kept[v] = y[v * N + i];
    means_of(kept, is, P, Q);
}

KERNEL means(long count, GLOBAL const REAL* y, GLOBAL REAL* w, GLOBAL const int* P, GLOBAL const REAL* Q)
{
    long i = AT;
    if (i >= count) return;
    REAL is[MOST];
    state_at(y, count, i, is, P, Q);
    for (int v = 0; v < P[2]; v++) w[v * count + i] = is[v];
}

FUNCTION REAL beside(REAL back, REAL here, REAL next)
{
    REAL from = here - back, to = next - here, sign = to < 0 ? -1 : 1;
    REAL most = 2 * sign * (from * sign < to * sign ? from : to), by = sign * (2 * to + from) / 3;
    REAL least = by < most ? by : most;
    return here + R(0.5) * sign * (least > 0 ? least : 0);
}

// what goes over the face before each place, along each axis: [axis][value][places]
KERNEL faces(long count, GLOBAL const REAL* w, GLOBAL REAL* flux, GLOBAL const int* P, GLOBAL const REAL* Q)
{
    long t = AT;
    if (t >= count) return;
    int n = P[0], d = P[1], values = P[2], pairs = P[4], inner = P[5], plain = P[6], heat = 1 + P[1];
    long N = count / d, i = t % N;
    int a = (int)(t / N);
    long at[4];
    for (int s = 0; s < 4; s++) at[s] = beyond(n, d, i, a, s - 2);
    REAL kept[2][11], carried[2][11], speed[2], far[2], freedom = d + inner;
    for (int s = 0; s < 2; s++)
    {
        REAL is[11];
        for (int v = 0; v < values; v++) is[v] = beside(w[v * N + at[s ? 3 : 0]], w[v * N + at[1 + s]], w[v * N + at[s ? 1 : 2]]);
        if (!plain && !(least_of(d, is + heat) > 0))
            for (int v = heat; v < heat + pairs; v++) is[v] = w[v * N + at[1 + s]];
        REAL density = is[0], u = is[1 + a];
        speed[s] = u;
        far[s] = sqrt((plain ? 1 + 2 / freedom : R(3.0)) * is[plain ? heat : heat + a]);
        kept[s][0] = density;
        carried[s][0] = density * u;
        for (int b = 0; b < d; b++)
        {
            kept[s][1 + b] = density * is[1 + b];
            carried[s][1 + b] = density * (is[1 + b] * u + (plain ? (b == a ? is[heat] : 0) : is[heat + pair(d, b, a)]));
        }
        if (plain)
        {
            REAL motion = 0;
            for (int b = 0; b < d; b++) motion += is[1 + b] * is[1 + b];
            kept[s][heat] = R(0.5) * density * (motion + freedom * is[heat]);
            carried[s][heat] = u * (kept[s][heat] + density * is[heat]);
        }
        else
        {
            for (int b = 0; b < d; b++)
                for (int c = b; c < d; c++)
                {
                    int v = heat + pair(d, b, c);
                    kept[s][v] = density * (is[1 + b] * is[1 + c] + is[v]);
                    carried[s][v] = u * kept[s][v] + density * (is[1 + b] * is[heat + pair(d, c, a)] + is[1 + c] * is[heat + pair(d, b, a)]);
                }
            if (inner) { kept[s][values - 1] = density * is[values - 1]; carried[s][values - 1] = u * kept[s][values - 1]; }
        }
    }
    REAL low = speed[0] - far[0] < speed[1] - far[1] ? speed[0] - far[0] : speed[1] - far[1], high = speed[0] + far[0] > speed[1] + far[1] ? speed[0] + far[0] : speed[1] + far[1];
    low = low < 0 ? low : 0;
    high = high > 0 ? high : 0;
    REAL part = 1 / (high - low), out[11];
    for (int v = 0; v < values; v++) out[v] = part * (high * carried[0][v] - low * carried[1][v] + high * low * (kept[1][v] - kept[0][v]));
    if (plain)                                  // the friction and the conduction of a short tau
    {
        REAL L[3][3], one = 1 / Q[2], widens = 0, work = 0;
        long back = at[1];
        for (int b = 0; b < d; b++)
            for (int m = 0; m < d; m++)
            {
                GLOBAL const REAL* u = w + (1 + b) * N;
                L[b][m] = m == a ? one * (u[i] - u[back])
                                 : R(0.25) * one * (u[beyond(n, d, i, m, 1)] - u[beyond(n, d, i, m, -1)] + u[beyond(n, d, back, m, 1)] - u[beyond(n, d, back, m, -1)]);
            }
        for (int b = 0; b < d; b++) widens += L[b][b];
        GLOBAL const REAL* h = w + heat * N;
        REAL thick = R(0.5) * Q[0] * (w[i] * h[i] + w[back] * h[back]);
        for (int b = 0; b < d; b++)
        {
            REAL drag = -thick * (L[b][a] + L[a][b] - (b == a && !P[8] ? 2 * widens / freedom : 0));
            out[1 + b] += drag;
            work += R(0.5) * (w[(1 + b) * N + i] + w[(1 + b) * N + back]) * drag;
        }
        out[heat] += work - (P[13] ? R(0.5) * (2 * d + inner) : 0) * thick * one * (h[i] - h[back]);
    }
    for (int v = 0; v < values; v++) flux[(a * values + v) * N + i] = out[v];
}

// the same of a gas that is followed beyond Theta
KERNEL stairs(long count, GLOBAL const REAL* w, GLOBAL REAL* flux, GLOBAL const int* P, GLOBAL const REAL* Q)
{
    long t = AT;
    if (t >= count) return;
    int n = P[0], d = P[1], values = P[2], fields = P[3], pairs = P[4];
    long N = count / d, i = t % N;
    int a = (int)(t / N);
    long at[4];
    for (int s = 0; s < 4; s++) at[s] = beyond(n, d, i, a, s - 2);
    REAL is[2][MOST], m[2][MOST], over[2][MOST], speed[2], far[2];
    for (int s = 0; s < 2; s++)
    {
        for (int v = 0; v < values; v++) is[s][v] = beside(w[v * N + at[s ? 3 : 0]], w[v * N + at[1 + s]], w[v * N + at[s ? 1 : 2]]);
        if (!(least_of(d, is[s] + 1 + d) > 0))
            for (int v = 1 + d; v < 1 + d + pairs; v++) is[s][v] = w[v * N + at[1 + s]];
        raised(is[s], m[s], P, Q);
        for (int f = 0; f < fields; f++) over[s][f] = 0;
        for (int k = P[14 + a]; k < P[14 + a] + P[17 + a]; k++)
        {
            GLOBAL const int* T = P + TERMS + 3 * k;
            over[s][T[0]] += Q[SHARES + k] * is[s][1 + T[1]] * (T[2] < 0 ? 1 : m[s][T[2]]);
        }
        speed[s] = is[s][1 + a];
        far[s] = Q[3] * sqrt(is[s][1 + d + a]);
    }
    REAL low = speed[0] - far[0] < speed[1] - far[1] ? speed[0] - far[0] : speed[1] - far[1], high = speed[0] + far[0] > speed[1] + far[1] ? speed[0] + far[0] : speed[1] + far[1];
    low = low < 0 ? low : 0;
    high = high > 0 ? high : 0;
    for (int v = 0; v < values; v++)
    {
        int field = v > 0 && v <= fields;
        REAL one = field ? m[0][v - 1] : v ? is[0][v] : 1, two = field ? m[1][v - 1] : v ? is[1][v] : 1;
        REAL first = field ? over[0][v - 1] : one * speed[0], second = field ? over[1][v - 1] : two * speed[1];
        flux[(a * values + v) * N + i] = (high * is[0][0] * first - low * is[1][0] * second + high * low * (is[1][0] * two - is[0][0] * one)) / (high - low);
    }
}

// y = kept first + (1 - kept) (y + part of what comes in)
KERNEL flows(long count, GLOBAL REAL* y, GLOBAL const REAL* first, GLOBAL const REAL* flux, GLOBAL const int* P, REAL kept, REAL part)
{
    long t = AT;
    if (t >= count) return;
    int n = P[0], d = P[1], values = P[2];
    long N = count / values, i = t % N;
    REAL sum = 0;
    for (int a = 0; a < d; a++)
    {
        GLOBAL const REAL* f = flux + (a * values + t / N) * N;
        sum += f[i] - f[beyond(n, d, i, a, 1)];
    }
    // only the change is rounded as what it is, so that in 32 bits too nothing leaks
    y[t] += (1 - kept) * part * sum + kept * (first[t] - y[t]);
}

KERNEL copied(long count, GLOBAL const REAL* from, GLOBAL REAL* to)
{
    long t = AT;
    if (t < count) to[t] = from[t];
}

KERNEL filled(long count, GLOBAL REAL* to)
{
    long t = AT;
    if (t < count) to[t] = 0;
}

// State::relax: part of the way to round
KERNEL relaxes(long count, GLOBAL REAL* y, GLOBAL const int* P, GLOBAL const REAL* Q, REAL part)
{
    long i = AT;
    if (i >= count) return;
    int d = P[1], inner = P[5], last = P[2] - 1;
    REAL is[MOST], heat = Q[1];
    state_at(y, count, i, is, P, Q);
    if (P[6]) { is[1 + d] = heat; keep(is, y, count, i, P, Q); return; }
    if (!P[8])
    {
        heat = inner ? inner * is[last] : 0;
        for (int a = 0; a < d; a++) heat += is[1 + d + a];
        heat /= d + inner;
    }
    if (P[7] > 2)
    {
        REAL v[3];
        for (int a = 0; a < d; a++) v[a] = is[1 + a];
        spread_in(is, part, v, heat, P, Q);
    }
    else
        for (int s = 0; s < P[4]; s++) is[1 + d + s] += part * ((s < d ? heat : 0) - is[1 + d + s]);
    if (inner) is[last] += part * (heat - is[last]);
    keep(is, y, count, i, P, Q);
}

// State::held
KERNEL holds(long count, GLOBAL REAL* y, GLOBAL const int* P, GLOBAL const REAL* Q, GLOBAL const REAL* pull, GLOBAL const REAL* velocity, GLOBAL const REAL* given, GLOBAL const REAL* dense,
             GLOBAL REAL* pushed, REAL time)
{
    long i = AT;
    if (i >= count) return;
    if (!(pull[i] > 0)) return;
    int d = P[1], inner = P[5], last = P[2] - 1, freedom = d + inner;
    REAL is[MOST], v[3], slip[3], square = 0, heat = given[i], density = dense[i];
    state_at(y, count, i, is, P, Q);
    REAL* th = is + 1 + d;
    REAL part = -expm1(-time * pull[i]), before = is[0];
    int kept = isnan(density);
    REAL old = (1 - part) * before, put = part * (kept ? before : density), whole = old + put, both = old / whole * (put / whole);
    for (int a = 0; a < d; a++) { v[a] = velocity[a * count + i]; slip[a] = is[1 + a] - v[a]; square += slip[a] * slip[a]; }
    if (isnan(heat))
    {
        REAL sum = square;
        if (P[6]) sum += freedom * th[0];
        else
        {
            for (int a = 0; a < d; a++) sum += th[a];
            if (inner) sum += inner * is[last];
        }
        heat = sum / freedom;
    }
    if (P[6]) th[0] = (old * th[0] + put * heat) / whole + both * square / freedom;
    else
    {
        if (P[7] > 2) spread_in(is, put / whole, v, heat, P, Q);
        else
            for (int a = 0; a < d; a++)
                for (int b = a; b < d; b++)
                {
                    int s = pair(d, a, b);
                    th[s] = (old * th[s] + put * (a == b ? heat : 0)) / whole + both * slip[a] * slip[b];
                }
        if (inner) is[last] = (old * is[last] + put * heat) / whole;
    }
    for (int a = 0; a < d; a++)
    {
        if (P[7] == 2) is[1 + a] -= put / whole * slip[a];
        if (kept) pushed[a * count + i] += before * part * slip[a];
    }
    is[0] = whole;
    keep(is, y, count, i, P, Q);
}

// the fastest of every so many places, and the hottest
KERNEL fastest(long count, GLOBAL const REAL* w, GLOBAL const int* P, GLOBAL const REAL* Q, long N, GLOBAL REAL* out)
{
    long t = AT;
    if (t >= count) return;
    int d = P[1];
    REAL most = 0, hot = 0, sound = 1 + R(2.0) / (d + P[5]);
    for (long i = t; i < N; i += count)
    {
        REAL sum = 0;
        for (int a = 0; a < d; a++) sum += fabs(w[(1 + a) * N + i]) + (P[6] ? sqrt(sound * w[(1 + d) * N + i]) : Q[3] * sqrt(w[(1 + d + a) * N + i]));
        if (!(sum <= most) && most == most) most = sum;
        if (w[(1 + d) * N + i] > hot) hot = w[(1 + d) * N + i];
    }
    out[t] = most;
    out[count + t] = hot;
}

// ── D ── the root of the density in the places, and the pressure at the corner after each
KERNEL corners(long count, GLOBAL const REAL* w, GLOBAL REAL* root, GLOBAL REAL* press, GLOBAL const int* P)
{
    long i = AT;
    if (i >= count) return;
    int n = P[0], d = P[1], many = 1 << d;
    root[i] = sqrt(w[i]);
    REAL sum[6];
    for (int s = 0; s < P[4]; s++) sum[s] = 0;
    for (int c = 0; c < many; c++)
    {
        long at = i;
        for (int a = 0; a < d; a++) if (c >> a & 1) at = beyond(n, d, at, a, 1);
        for (int s = 0; s < P[4]; s++) sum[s] += w[at] * w[(1 + d + s) * count + at];
    }
    for (int s = 0; s < P[4]; s++) press[s * count + i] = sum[s] / many;
}

KERNEL slopes(long count, GLOBAL const REAL* in, GLOBAL const REAL* root, GLOBAL const REAL* press, GLOBAL REAL* stream, GLOBAL const int* P, REAL scale)
{
    long i = AT;
    if (i >= count) return;
    int n = P[0], d = P[1];
    REAL g[3];
    for (int a = 0; a < d; a++) g[a] = 0;
    for (int c = 0; c < 1 << d; c++)
    {
        long at = i;
        for (int a = 0; a < d; a++) if (c >> a & 1) at = beyond(n, d, at, a, 1);
        REAL x = in[at] / root[at];
        for (int a = 0; a < d; a++) g[a] += c >> a & 1 ? x : -x;
    }
    for (int a = 0; a < d; a++)
    {
        REAL f = 0;
        for (int b = 0; b < d; b++) f += press[pair(d, a, b) * count + i] * g[b];
        stream[a * count + i] = f * scale;
    }
}

KERNEL gathers(long count, GLOBAL const REAL* stream, GLOBAL const REAL* root, GLOBAL REAL* out, GLOBAL const int* P)
{
    long i = AT;
    if (i >= count) return;
    int n = P[0], d = P[1];
    REAL sum = 0;
    for (int c = 0; c < 1 << d; c++)
    {
        long at = i;
        for (int a = 0; a < d; a++) if (c >> a & 1) at = beyond(n, d, at, a, -1);
        for (int a = 0; a < d; a++) sum += c >> a & 1 ? stream[a * count + at] : -stream[a * count + at];
    }
    out[i] = sum / root[i];
}

// the sum of a b c (c from -1 on: of a b) over every so many places
KERNEL products(long count, GLOBAL const REAL* a, long ta, GLOBAL const REAL* b, long tb, GLOBAL const REAL* c, long tc, long N, GLOBAL REAL* out)
{
    long t = AT;
    if (t >= count) return;
    REAL sum = 0;
    for (long i = t; i < N; i += count) sum += a[ta + i] * b[tb + i] * (tc < 0 ? 1 : c[tc + i]);
    out[t] = sum;
}

KERNEL weighs(long count, GLOBAL REAL* v, GLOBAL const REAL* root, GLOBAL const REAL* w, long begin)
{
    long i = AT;
    if (i < count) v[i] = root[i] * w[begin + i];
}

// v = (v - by x - also z) times
KERNEL lessens(long count, GLOBAL REAL* v, GLOBAL const REAL* x, REAL by, GLOBAL const REAL* z, REAL also, REAL times)
{
    long i = AT;
    if (i < count) v[i] = (v[i] - by * x[i] - (also != 0 ? also * z[i] : 0)) * times;
}

KERNEL laid(long count, GLOBAL REAL* y, GLOBAL const REAL* root, GLOBAL const REAL* w, GLOBAL const REAL* sum, long begin, REAL mean, REAL norm)
{
    long i = AT;
    if (i < count) y[begin + i] += root[i] * (norm * sum[i] + root[i] * (mean - w[begin + i]));
}

// ── what drives ── turn[wave][3]; sums[wave][direction][cosine, sine]
FUNCTION int turned(GLOBAL const int* wave, int n, int d, long i)
{
    long sum = 0;
    for (int a = d - 1; a >= 0; a--) { sum += wave[a] * (i % n); i /= n; }
    return (int)((sum % n + n) % n);
}

KERNEL waves(long count, GLOBAL const REAL* w, GLOBAL const int* wave, GLOBAL const REAL* circle, GLOBAL const int* P, long N, int parts, GLOBAL REAL* out)
{
    long t = AT;
    if (t >= count) return;
    int d = P[1], n = P[0], which = (int)(t / parts), sine = which % 2, a = which / 2 % d, k = which / 2 / d;
    REAL sum = 0;
    for (long i = t % parts; i < N; i += parts) sum += w[(1 + a) * N + i] * circle[sine * n + turned(wave + 3 * k, n, d, i)];
    out[t] = sum;
}

KERNEL urges(long count, GLOBAL REAL* push, GLOBAL const int* wave, GLOBAL const REAL* circle, GLOBAL const REAL* sums, GLOBAL const int* P, int many)
{
    long t = AT;
    if (t >= count) return;
    int n = P[0], d = P[1];
    long N = count / d, i = t % N;
    int a = (int)(t / N);
    REAL sum = 0;
    for (int k = 0; k < many; k++)
    {
        int c = turned(wave + 3 * k, n, d, i);
        sum += sums[(k * d + a) * 2] * circle[c] + sums[(k * d + a) * 2 + 1] * circle[n + c];
    }
    push[t] = sum;
}

KERNEL shifted(long count, GLOBAL REAL* push, long begin, REAL by)
{
    long i = AT;
    if (i < count) push[begin + i] -= by;
}

KERNEL drives(long count, GLOBAL REAL* y, GLOBAL const int* P, GLOBAL const REAL* Q, GLOBAL const REAL* push, REAL by)
{
    long i = AT;
    if (i >= count) return;
    REAL is[MOST];
    state_at(y, count, i, is, P, Q);
    for (int a = 0; a < P[1]; a++) is[1 + a] += by * push[a * count + i];
    keep(is, y, count, i, P, Q);
}
)";

namespace flowfield {
namespace {

using namespace m00nny::device;
constexpr double SIDE = 6.283185307179586476925;
constexpr std::int64_t SHARES = 1024;           // of a sum over the box: each on the card, and together here in 64 bits

} // namespace

struct GasCard::Parts : OnCard
{
    const State& state;
    const int n, d, values;
    const long size;
    const double cell;
    std::vector<std::unique_ptr<Buffer>> directions;
    bool holds = false;

    Parts(const State& state, const std::string& device, bool single)
        : OnCard(device, single), state(state), n(state.law.grid), d(state.d), values(state.values), size(static_cast<long>(std::pow(n, d) + 0.5)), cell(SIDE / n) {}

    Buffer& direction(std::size_t i)
    {
        while (directions.size() <= i) directions.push_back(card->buffer(size * each()));
        return *directions[i];
    }
    void filled(const std::string& name, long count) { run("filled", count, {at(name)}); }
    void means() { run("means", size, {at("y"), at("w"), at("P"), at("Q")}); }

    double product(const Argument& a, long from_a, const Argument& b, long from_b, const Argument* c = nullptr, long from_c = -1)
    {
        run("products", SHARES, {a, many(from_a), b, many(from_b), c ? *c : a, many(from_c), many(size), room("shares", 2 * SHARES).argument()});
        double parts[SHARES], sum = 0;
        take("shares", parts, SHARES);
        for (const double one : parts) sum += one;
        return sum;
    }
    void cut(double time, int& turns);
    void drive(double time);
    void relax(double time);
    void held(double time);
};

GasCard::GasCard(const State& state, const std::string& device, bool single) : own(std::make_unique<Parts>(state, device, single))
{
    Parts& p = *own;
    const Law& law = state.law;
    const Ladder& ladder = state.ladder;
    const auto first = [&](int order) { return order < static_cast<int>(ladder.first.size()) ? ladder.first[order] : ladder.fields; };
    std::vector<std::int32_t> P = {p.n, p.d, p.values, ladder.fields, state.pairs, state.inner, law.newton, ladder.order, law.bath, first(3), first(4), first(5), 0, law.cut, 0, 0, 0, 0, 0, 0};
    std::vector<double> Q(48, 0.0);
    Q[0] = law.tau, Q[1] = law.heat, Q[2] = p.cell, Q[3] = state.farthest(), Q[4] = MOST_THIRD, Q[5] = MOST_FOURTH;
    for (int f = 0; f < ladder.fields; f++) Q[8 + f] = state.ways(f);
    const auto add = [&](const std::vector<Moments::Term>& terms) { for (const Moments::Term& t : terms) P.insert(P.end(), {t.to, t.cumulant, t.moment}), Q.push_back(t.share); };
    if (!law.newton)
    {
        add(state.moments.up);
        P[12] = static_cast<std::int32_t>(state.moments.up.size());
        for (int a = 0; a < p.d; a++) P[14 + a] = static_cast<std::int32_t>(Q.size()) - 48, P[17 + a] = static_cast<std::int32_t>(state.moments.over[a].size()), add(state.moments.over[a]);
    }
    p.lay("P", P), p.put("Q", Q.data(), static_cast<long>(Q.size()));
    const long all = p.size * p.values;
    p.room("y", all), p.room("first", all), p.room("w", all), p.room("flux", all * p.d);
}

GasCard::~GasCard() = default;

void GasCard::put(const double* y) { own->OnCard::put("y", y, own->size * own->values); }
void GasCard::take(double* y) { own->OnCard::take("y", y, own->size * own->values); }

void GasCard::hold(const double* rate, const double* velocity, const double* heat, const double* density)
{
    Parts& p = *own;
    p.holds = rate != nullptr;
    if (!rate) return;
    const long N = p.size;
    const bool begins = !p.rooms.count("pushed");
    p.put("pull", rate, N), p.put("velocity", velocity, N * p.d), p.put("given", heat, N), p.put("dense", density, N);
    p.room("pushed", N * p.d);
    if (begins) p.filled("pushed", N * p.d);
}

void GasCard::push(double* out)
{
    Parts& p = *own;
    for (int i = 0; i < p.d; i++) out[i] = 0;
    if (!p.rooms.count("pushed")) return;
    const std::vector<double> ones(p.size, 1.0);
    p.put("one", ones.data(), p.size);
    for (int i = 0; i < p.d; i++) out[i] = p.product(p.at("pushed"), i * p.size, p.at("one"), 0) * std::pow(p.cell, p.d);
    p.filled("pushed", p.size * p.d);
}

double GasCard::carried_step()
{
    Parts& p = *own;
    p.means();
    p.run("fastest", SHARES, {p.at("w"), p.at("P"), p.at("Q"), OnCard::many(p.size), p.room("shares", 2 * SHARES).argument()});
    double found[2 * SHARES], fast = 0, hot = 0;
    p.take("shares", found, 2 * SHARES);
    for (int i = 0; i < SHARES; i++) fast = found[i] > fast || std::isnan(found[i]) ? found[i] : fast, hot = std::max(hot, found[SHARES + i]);
    const Law& law = p.state.law;
    const double dt = 0.6 * p.cell / fast;
    return law.newton ? std::min(dt, 0.25 * p.cell * p.cell / (p.d * law.tau * hot)) : dt;
}

void GasCard::Parts::relax(double time)
{
    const Law& law = state.law;
    if (law.newton && !law.bath) return;
    const double part = std::min(time / law.tau, 0.999);
    run("relaxes", size, {at("y"), at("P"), at("Q"), real(1 - std::sqrt((1 - part) / (1 + part)))});
}

void GasCard::Parts::held(double time)
{
    if (holds) run("holds", size, {at("y"), at("P"), at("Q"), at("pull"), at("velocity"), at("given"), at("dense"), at("pushed"), real(time)});
}

void GasCard::Parts::cut(double time, int& turns)
{
    const Law& law = state.law;
    if (!law.cut || law.newton) return;
    const Ladder& ladder = state.ladder;
    room("root", size), room("press", size * state.pairs), room("stream", size * d), room("sum", size);
    means();
    run("corners", size, {at("w"), at("root"), at("press"), at("P")});
    const double scale = 1 / ((1 << (d - 1)) * cell);
    const auto apply = [&](Buffer* in, Buffer* out)
    {
        run("slopes", size, {in->argument(), at("root"), at("press"), at("stream"), at("P"), real(scale * scale)});
        run("gathers", size, {at("stream"), at("root"), out->argument(), at("P")});
    };
    const auto lessen = [&](const Argument& v, const Argument& x, double by, const Argument& z, double also, double times) { run("lessens", size, {v, x, real(by), z, real(also), real(times)}); };
    const int last = ladder.first[ladder.order], parts = ladder.fields - last;
    const double near = single ? std::max(law.close, 1e-6) : law.close;     // 32-bit sums are no nearer than that
    const double rest = (single ? 1e-7 : 1e-14) * std::sqrt(static_cast<double>(size)) * std::pow(law.heat, 0.5 * ladder.order);
    turns = 0;
    double most = 0;
    const double weight_of_all = product(at("root"), 0, at("root"), 0);
    for (int pass = 0; pass < 2; pass++)
        for (int s = 0; s < parts + (state.inner > 0); s++)
        {
            const bool within = s == parts;
            const long begin = (1 + last + s) * size;
            const Argument v = direction(0).argument();
            run("weighs", size, {v, at("root"), at("w"), many(begin)});
            const double mean = product(v, 0, at("root"), 0) / weight_of_all;
            lessen(v, at("root"), mean, v, 0, 1);
            const double norm = std::sqrt(product(v, 0, v, 0));
            if (!pass) { most = std::max(most, norm); continue; }
            if (norm <= rest || norm <= 1e-3 * near * most) continue;
            lessen(v, v, 0, v, 0, 1 / norm);
            const auto f = [&](double a)
            {
                a = std::max(a, 0.0);
                return std::exp(-time * (within ? a / (1 / law.tau + std::sqrt(2 * a)) : ladder.order * a / (1 / law.tau + std::sqrt((ladder.order + 1) * a))));
            };
            const std::vector<double> weight = through<Buffer*>([&](std::size_t i) { return &direction(i); }, apply, [&](Buffer* a, Buffer* b) { return product(a->argument(), 0, b->argument(), 0); },
                [&](Buffer* next, Buffer* now, double along, Buffer* before, double back) { lessen(next->argument(), now->argument(), along, before ? before->argument() : v, before ? back : 0, 1); },
                [&](Buffer* next, double by) { lessen(next->argument(), v, 0, v, 0, by); }, f, std::min(1.0, near * most / norm), turns);
            filled("sum", size);
            for (std::size_t i = 0; i < weight.size(); i += 2)
                lessen(at("sum"), direction(i).argument(), -weight[i], direction(i + 1).argument(), i + 1 < weight.size() ? -weight[i + 1] : 0, 1);
            run("laid", size, {at("y"), at("root"), at("w"), at("sum"), many(begin), real(mean), real(norm)});
        }
}

void GasCard::Parts::drive(double time)
{
    const Law& law = state.law;
    if (!(law.power > 0)) return;
    const std::vector<std::array<int, 3>> waves = widest(law);
    const int many_waves = static_cast<int>(waves.size()), sums = many_waves * 2 * d, parts = 256;
    if (!rooms.count("waves"))
    {
        lay("waves", waves);
        std::vector<double> circle(2 * n);
        for (int q = 0; q < n; q++) circle[q] = std::cos(q * cell), circle[n + q] = std::sin(q * cell);
        put("circle", circle.data(), 2 * n);
        room("parts", static_cast<long>(sums) * parts), room("sums", sums), room("push", size * d);
    }
    means();
    run("waves", static_cast<long>(sums) * parts, {at("w"), at("waves"), at("circle"), at("P"), many(size), whole(parts), at("parts")});
    std::vector<double> some(static_cast<std::size_t>(sums) * parts), sum(sums, 0.0);
    take("parts", some.data(), static_cast<long>(some.size()));
    for (std::size_t i = 0; i < some.size(); i++) sum[i / parts] += 2.0 / size * some[i];
    put("sums", sum.data(), sums);
    run("urges", size * d, {at("push"), at("waves"), at("circle"), at("sums"), at("P"), whole(many_waves)});
    const std::vector<double> ones(size, 1.0);
    put("one", ones.data(), size);
    const double mass = product(at("w"), 0, at("one"), 0);
    double mean[3], along = 0, square = 0;
    const Argument push = at("push"), w = at("w");
    for (int i = 0; i < d; i++)                 // about the mean by weight, so that no momentum comes
    {
        mean[i] = product(w, 0, push, i * size) / mass;
        run("shifted", size, {push, many(i * size), real(mean[i])});
        along += product(w, 0, w, (1 + i) * size, &push, i * size) / size, square += product(w, 0, push, i * size, &push, i * size) / size;
    }
    if (!(square > 0)) return;
    run("drives", size, {at("y"), at("P"), at("Q"), push, real((std::sqrt(along * along + 2 * square * law.power * time) - along) / square)});
}

void GasCard::step(double dt, int count, int& turns)
{
    Parts& p = *own;
    const long all = p.size * p.values;
    p.cut(0.5 * dt, turns);
    for (int i = 0; i < count; i++)
    {
        p.drive(dt);
        p.relax(0.5 * dt), p.held(0.5 * dt);
        const int parts = std::clamp(static_cast<int>(std::ceil(dt / (1.25 * carried_step()) - 1e-9)), 1, 1000);
        const double part = dt / parts;
        for (int one = 0; one < parts; one++)
        {
            p.run("copied", all, {p.at("y"), p.at("first")});
            for (const double kept : {0.0, 0.75, 1.0 / 3})
            {
                p.means();
                p.run(p.state.ladder.order > 2 ? "stairs" : "faces", p.size * p.d, {p.at("w"), p.at("flux"), p.at("P"), p.at("Q")});
                p.run("flows", all, {p.at("y"), p.at("first"), p.at("flux"), p.at("P"), p.real(kept), p.real(part / p.cell)});
            }
        }
        p.held(0.5 * dt), p.relax(0.5 * dt);
        p.cut(i + 1 < count ? dt : 0.5 * dt, turns);
    }
}

} // namespace flowfield
