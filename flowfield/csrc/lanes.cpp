#include "lanes.h"

#include <cmath>
#include <cstring>
#include <utility>

/* The loops that use the vector registers, compiled once for each kind of processor (m00nny_utils/device/extension.cmake). */
namespace flowfield {
namespace {

/* One pass, from x to y, without a permutation (Stockham). */
template <int RADIX>
void pass(const Pass& p, const double* xr, const double* xi, double* yr, double* yi)
{
    const int parts = p.length / RADIX, run = p.stride * LANES;
    for (int j = 0; j < parts; j++)
    {
        const double* const w = p.turn.data() + 2 * (RADIX - 1) * j;
        const double *ar[RADIX], *ai[RADIX];
        double *br[RADIX], *bi[RADIX];
        for (int c = 0; c < RADIX; c++)
        {
            ar[c] = xr + static_cast<long>(run) * (j + c * parts), ai[c] = xi + static_cast<long>(run) * (j + c * parts);
            br[c] = yr + static_cast<long>(run) * (RADIX * j + c), bi[c] = yi + static_cast<long>(run) * (RADIX * j + c);
        }
#pragma omp simd
        for (int q = 0; q < run; q++)
        {
            double r[RADIX], i[RADIX];
            if constexpr (RADIX == 2)
            {
                r[0] = ar[0][q] + ar[1][q], i[0] = ai[0][q] + ai[1][q];
                r[1] = ar[0][q] - ar[1][q], i[1] = ai[0][q] - ai[1][q];
            }
            else if constexpr (RADIX == 3)
            {
                constexpr double SINE = 0.86602540378443864676;
                const double sr = ar[1][q] + ar[2][q], si = ai[1][q] + ai[2][q];
                const double dr = SINE * (ar[1][q] - ar[2][q]), di = SINE * (ai[1][q] - ai[2][q]);
                const double mr = ar[0][q] - 0.5 * sr, mi = ai[0][q] - 0.5 * si;
                r[0] = ar[0][q] + sr, i[0] = ai[0][q] + si;
                r[1] = mr + di, i[1] = mi - dr;
                r[2] = mr - di, i[2] = mi + dr;
            }
            else if constexpr (RADIX == 4)
            {
                const double pr = ar[0][q] + ar[2][q], pi = ai[0][q] + ai[2][q], mr = ar[0][q] - ar[2][q], mi = ai[0][q] - ai[2][q];
                const double sr = ar[1][q] + ar[3][q], si = ai[1][q] + ai[3][q], dr = ar[1][q] - ar[3][q], di = ai[1][q] - ai[3][q];
                r[0] = pr + sr, i[0] = pi + si;
                r[1] = mr + di, i[1] = mi - dr;
                r[2] = pr - sr, i[2] = pi - si;
                r[3] = mr - di, i[3] = mi + dr;
            }
            else
            {
                constexpr double C1 = 0.30901699437494742410, C2 = -0.80901699437494742410, S1 = 0.95105651629515357212, S2 = 0.58778525229247312917;
                const double s1r = ar[1][q] + ar[4][q], s1i = ai[1][q] + ai[4][q], d1r = ar[1][q] - ar[4][q], d1i = ai[1][q] - ai[4][q];
                const double s2r = ar[2][q] + ar[3][q], s2i = ai[2][q] + ai[3][q], d2r = ar[2][q] - ar[3][q], d2i = ai[2][q] - ai[3][q];
                const double m1r = ar[0][q] + C1 * s1r + C2 * s2r, m1i = ai[0][q] + C1 * s1i + C2 * s2i;
                const double m2r = ar[0][q] + C2 * s1r + C1 * s2r, m2i = ai[0][q] + C2 * s1i + C1 * s2i;
                const double t1r = S1 * d1r + S2 * d2r, t1i = S1 * d1i + S2 * d2i, t2r = S2 * d1r - S1 * d2r, t2i = S2 * d1i - S1 * d2i;
                r[0] = ar[0][q] + s1r + s2r, i[0] = ai[0][q] + s1i + s2i;
                r[1] = m1r + t1i, i[1] = m1i - t1r;
                r[2] = m2r + t2i, i[2] = m2i - t2r;
                r[3] = m2r - t2i, i[3] = m2i + t2r;
                r[4] = m1r - t1i, i[4] = m1i + t1r;
            }
            br[0][q] = r[0], bi[0][q] = i[0];
            for (int c = 1; c < RADIX; c++)
            {
                const double cosine = w[2 * (c - 1)], sine = w[2 * (c - 1) + 1];
                br[c][q] = r[c] * cosine - i[c] * sine, bi[c][q] = r[c] * sine + i[c] * cosine;
            }
        }
    }
}

void transform(const Transform& plan, double* re, double* im, double* work_re, double* work_im)
{
    double *xr = re, *xi = im, *yr = work_re, *yi = work_im;
    for (const Pass& p : plan.passes)
    {
        switch (p.radix)
        {
        case 2: pass<2>(p, xr, xi, yr, yi); break;
        case 3: pass<3>(p, xr, xi, yr, yi); break;
        case 4: pass<4>(p, xr, xi, yr, yi); break;
        default: pass<5>(p, xr, xi, yr, yi);
        }
        std::swap(xr, yr), std::swap(xi, yi);
    }
    if (xr != re)
    {
        const std::size_t size = sizeof(double) * static_cast<std::size_t>(plan.length) * LANES;
        std::memcpy(re, xr, size), std::memcpy(im, xi, size);
    }
}

constexpr int at(int d, int i, int j)           // the place of ij among 00, 11, (22), 01, (02, 12)
{
    return i == j ? i : d == 2 ? 2 : i + j + 2;
}

/* in: u_i, then L_ij = d_j u_i, then Theta. out: u_i u_j, then u_k Theta_ij, then (L Theta + Theta L^T)_ij. */
template <int D>
void products(bool heat, const double* const* in, double* const* out, int count)
{
    constexpr int S = D * (D + 1) / 2;
    for (int i = 0; i < D; i++)
        for (int j = i; j < D; j++)
        {
            const double *const a = in[i], *const b = in[j];
            double* const to = out[at(D, i, j)];
#pragma omp simd
            for (int q = 0; q < count; q++) to[q] = a[q] * b[q];
        }
    if (!heat) return;
    const double *const *const L = in + D, *const *const T = L + D * D;
    for (int k = 0; k < D; k++)
        for (int s = 0; s < S; s++)
        {
            const double *const a = in[k], *const b = T[s];
            double* const to = out[S + k * S + s];
#pragma omp simd
            for (int q = 0; q < count; q++) to[q] = a[q] * b[q];
        }
    for (int i = 0; i < D; i++)
        for (int j = i; j < D; j++)
        {
            const double *l[D], *t[D], *m[D], *v[D];
            for (int k = 0; k < D; k++) l[k] = L[i * D + k], t[k] = T[at(D, k, j)], m[k] = L[j * D + k], v[k] = T[at(D, i, k)];
            double* const to = out[S + D * S + at(D, i, j)];
#pragma omp simd
            for (int q = 0; q < count; q++)
            {
                double sum = 0;
                for (int k = 0; k < D; k++) sum += l[k][q] * t[k][q] + v[k][q] * m[k][q];
                to[q] = sum;
            }
        }
}

void any_products(int dimensions, bool heat, const double* const* in, double* const* out, int count)
{
    if (dimensions == 2) products<2>(heat, in, out, count);
    else products<3>(heat, in, out, count);
}

template <int D>
void flux(int fields, const double* theta, const double* const* in, double* const* out, int count)
{
    for (int v = 0; v < fields; v++)
        for (int i = 0; i < D; i++)
        {
            const double *t[D], *g[D];
            for (int j = 0; j < D; j++) t[j] = theta + static_cast<long>(at(D, i, j)) * count, g[j] = in[v * D + j];
            double* const to = out[v * D + i];
#pragma omp simd
            for (int q = 0; q < count; q++)
            {
                double sum = 0;
                for (int j = 0; j < D; j++) sum += t[j][q] * g[j][q];
                to[q] = sum;
            }
        }
}

constexpr int SOME = 64;                        // places taken together

/* E of every field, into e: a round spread (its mean, its heat) less what there is. */
void spread_less(const Ladder& ladder, const double* const* in, const double* const* mean, const double* heat, const double* kept, double given, int from, int some,
                 double (*e)[SOME])
{
    const int d = ladder.dimensions;
    double sum[SOME] = {};
    for (int i = 0; i < d; i++)
    {
        const double *const u = in[i] + from, *const v = mean ? mean[i] + from : nullptr;
#pragma omp simd
        for (int q = 0; q < some; q++) e[i][q] = v ? v[q] - u[q] : 0;
        const double* const t = in[d + i] + from;
#pragma omp simd
        for (int q = 0; q < some; q++) sum[q] += t[q] + e[i][q] * e[i][q];
    }
    for (int q = 0; q < some; q++) sum[q] = heat ? kept[from + q] * sum[q] / d + (1 - kept[from + q]) * heat[from + q] : given < 0 ? sum[q] / d : given;
    for (int f = d; f < ladder.fields; f++)
    {
        const double* const k = in[f] + from;
        const double round = f < 2 * d;
#pragma omp simd
        for (int q = 0; q < some; q++) e[f][q] = round * sum[q] - k[q];
    }
}

void toward(const std::vector<Ladder::Parting>& partings, const double (*e)[SOME], const double* rate, double often, double* const* out, int from, int some)
{
    for (const Ladder::Parting& p : partings)
    {
        double product[SOME];
        for (int q = 0; q < some; q++) product[q] = often * (rate ? rate[from + q] : 1.0);
        for (const int f : p.parts)
#pragma omp simd
            for (int q = 0; q < some; q++) product[q] *= e[f][q];
        double* const to = out[p.to] + from;
#pragma omp simd
        for (int q = 0; q < some; q++) to[q] += product[q];
    }
}

void climb(const Ladder& ladder, const double* const* in, double* const* out, double often, double heat, const double* held, int count)
{
    double e[40][SOME];
    const double* mean[3] = {};
    for (int i = 0; i < ladder.dimensions && held; i++) mean[i] = held + static_cast<long>(i + 1) * count;
    for (int from = 0; from < count; from += SOME)
    {
        const int some = count - from < SOME ? count - from : SOME;
        for (int f = 0; f < ladder.fields; f++) std::memset(out[f] + from, 0, some * sizeof(double));
        for (const Ladder::Term& t : ladder.terms)
        {
            const double *const a = in[t.a] + from, *const b = in[t.b] + from, share = t.share;
            double* const to = out[t.to] + from;
#pragma omp simd
            for (int q = 0; q < some; q++) to[q] += share * a[q] * b[q];
        }
        if (!ladder.pairs.empty())              // the rest of a collision is a decay, which is taken exactly elsewhere
        {
            spread_less(ladder, in, nullptr, nullptr, nullptr, heat, from, some, e);
            toward(ladder.pairs, e, nullptr, often, out, from, some);
        }
        if (!held) continue;
        spread_less(ladder, in, mean, held + static_cast<long>(ladder.dimensions + 1) * count, held + static_cast<long>(ladder.dimensions + 2) * count, 0, from, some, e);
        toward(ladder.partings, e, held, 1, out, from, some);
    }
}

template <int D>
void hold(const double* held, const double* const* u, const double* const* theta, double* const* pull, double* const* loss, int count)
{
    const double *const rate = held, *const heat = held + static_cast<long>(D + 1) * count, *const kept = heat + count;
    double slip[D][64];
    for (int from = 0; from < count; from += 64)
    {
        const int some = count - from < 64 ? count - from : 64;
        for (int i = 0; i < D; i++)
        {
            const double *const a = u[i] + from, *const b = held + static_cast<long>(i + 1) * count + from, *const r = rate + from;
            double *const s = slip[i], *const to = pull[i] + from;
#pragma omp simd
            for (int q = 0; q < some; q++) s[q] = a[q] - b[q], to[q] = -r[q] * s[q];
        }
        if (!loss) continue;
        double round[64];
#pragma omp simd
        for (int q = 0; q < some; q++)
        {
            double sum = 0;
            for (int i = 0; i < D; i++) sum += theta[i][from + q] + slip[i][q] * slip[i][q];
            round[q] = kept[from + q] * sum / D + (1 - kept[from + q]) * heat[from + q];
        }
        for (int i = 0; i < D; i++)
            for (int j = i; j < D; j++)
            {
                const double *const t = theta[at(D, i, j)] + from, *const r = rate + from, *const a = slip[i], *const b = slip[j];
                double* const to = loss[at(D, i, j)] + from;
                const double own = i == j;
#pragma omp simd
                for (int q = 0; q < some; q++) to[q] += r[q] * (t[q] - own * round[q] - a[q] * b[q]);
            }
    }
}

void any_hold(int dimensions, const double* held, const double* const* u, const double* const* theta, double* const* pull, double* const* loss, int count)
{
    if (dimensions == 2) hold<2>(held, u, theta, pull, loss, count);
    else hold<3>(held, u, theta, pull, loss, count);
}

void any_flux(int dimensions, int fields, const double* theta, const double* const* in, double* const* out, int count)
{
    if (dimensions == 2) flux<2>(fields, theta, in, out, count);
    else flux<3>(fields, theta, in, out, count);
}

/* Between two places the values run as the parabola through three of them, held back where that would make a new extreme. */
inline double beside(double back, double here, double next)
{
    const double from = here - back, to = next - here, sign = to < 0 ? -1.0 : 1.0;
    const double most = 2 * sign * (from * sign < to * sign ? from : to), step = sign * (2 * to + from) / 3;
    const double least = step < most ? step : most;
    return here + 0.5 * sign * (least > 0 ? least : 0.0);
}

template <int D, bool ROUND, bool INNER>
void faces(int n, double freedom, const double* const* const* at_, double* const* flux, int count)
{
    constexpr int PAIRS = ROUND ? 1 : D * (D + 1) / 2, HEAT = 1 + D, WITHIN = HEAT + PAIRS, ALL = WITHIN + (INNER ? 1 : 0);
    const double *in[4][ALL];
    double* out[ALL];
    for (int v = 0; v < ALL; v++)
    {
        out[v] = flux[v];
        for (int p = 0; p < 4; p++) in[p][v] = at_[p][v];
    }
#pragma omp simd
    for (int q = 0; q < count; q++)
    {
        double side[2][ALL], kept[2][ALL], carried[2][ALL], speed[2], far[2];
        for (int s = 0; s < 2; s++)
        {
            double* const w = side[s];
            for (int v = 0; v < ALL; v++) w[v] = s ? beside(in[3][v][q], in[2][v][q], in[1][v][q]) : beside(in[0][v][q], in[1][v][q], in[2][v][q]);
            if constexpr (!ROUND)       // a line between two variances can leave them: then the place's own is taken
            {
                double* const t = w + HEAT;
                double least = t[0] * t[1] - t[D] * t[D];
                if constexpr (D == 3)
                {
                    const double whole = t[0] * (t[1] * t[2] - t[5] * t[5]) - t[3] * (t[3] * t[2] - t[5] * t[4]) + t[4] * (t[3] * t[5] - t[1] * t[4]);
                    least = least < whole ? least : whole;
                }
                for (int v = 0; v < PAIRS; v++) t[v] = least > 0 ? t[v] : in[1 + s][HEAT + v][q];
            }
            const double density = w[0], u = w[1 + n];
            const double across = ROUND ? w[HEAT] : w[HEAT + n];
            speed[s] = u, far[s] = std::sqrt((ROUND ? 1 + 2 / freedom : 3.0) * across);
            kept[s][0] = density, carried[s][0] = density * u;
            for (int i = 0; i < D; i++)
            {
                kept[s][1 + i] = density * w[1 + i];
                const double push = ROUND ? (i == n ? w[HEAT] : 0.0) : w[HEAT + at(D, i, n)];
                carried[s][1 + i] = density * (w[1 + i] * u + push);
            }
            if constexpr (ROUND)
            {
                double motion = 0;
                for (int i = 0; i < D; i++) motion += w[1 + i] * w[1 + i];
                kept[s][HEAT] = 0.5 * density * (motion + freedom * w[HEAT]);
                carried[s][HEAT] = u * (kept[s][HEAT] + density * w[HEAT]);
            }
            else
                for (int i = 0; i < D; i++)
                    for (int j = i; j < D; j++)
                    {
                        const int v = at(D, i, j);
                        kept[s][HEAT + v] = density * (w[1 + i] * w[1 + j] + w[HEAT + v]);
                        carried[s][HEAT + v] = u * kept[s][HEAT + v] + density * (w[1 + i] * w[HEAT + at(D, j, n)] + w[1 + j] * w[HEAT + at(D, i, n)]);
                    }
            if constexpr (INNER) kept[s][WITHIN] = density * w[WITHIN], carried[s][WITHIN] = u * kept[s][WITHIN];
        }
        const double a = speed[0] - far[0], b = speed[1] - far[1], c = speed[0] + far[0], d = speed[1] + far[1];
        double low = a < b ? a : b, high = c > d ? c : d;
        low = low < 0 ? low : 0.0, high = high > 0 ? high : 0.0;
        const double part = 1 / (high - low);
        for (int v = 0; v < ALL; v++) out[v][q] = part * (high * carried[0][v] - low * carried[1][v] + high * low * (kept[1][v] - kept[0][v]));
    }
}

void any_faces(int dimensions, int n, bool round, bool inner, double freedom, const double* const* const* at_, double* const* flux, int count)
{
    if (dimensions == 2) (round ? faces<2, true, false> : inner ? faces<2, false, true> : faces<2, false, false>)(n, freedom, at_, flux, count);
    else (round ? faces<3, true, false> : inner ? faces<3, false, true> : faces<3, false, false>)(n, freedom, at_, flux, count);
}

void stairs(const Ladder& ladder, const Moments& moments, int n, bool inner, double far, const double* const* const* at_, double* const* flux, int count)
{
    constexpr int SOME = 64, MOST = 36;
    const int D = ladder.dimensions, F = ladder.fields, ALL = 1 + F + inner, PAIRS = D * (D + 1) / 2;
    alignas(64) double w[2][MOST][SOME], m[2][MOST][SOME], over[2][MOST][SOME], low[SOME], high[SOME];
    for (int from = 0; from < count; from += SOME)
    {
        const int some = count - from < SOME ? count - from : SOME;
        for (int s = 0; s < 2; s++)
        {
            for (int v = 0; v < ALL; v++)
            {
                const double *const a = at_[s ? 3 : 0][v] + from, *const b = at_[s ? 2 : 1][v] + from, *const c = at_[s ? 1 : 2][v] + from;
#pragma omp simd
                for (int q = 0; q < some; q++) w[s][v][q] = beside(a[q], b[q], c[q]);
            }
            double (*const t)[SOME] = w[s] + 1 + D;
            const double* own[6];
            for (int v = 0; v < PAIRS; v++) own[v] = at_[1 + s][1 + D + v] + from;
#pragma omp simd
            for (int q = 0; q < some; q++)
            {
                double least = t[0][q] * t[1][q] - t[D][q] * t[D][q];
                if (D == 3)
                {
                    const double whole = t[0][q] * (t[1][q] * t[2][q] - t[5][q] * t[5][q]) - t[3][q] * (t[3][q] * t[2][q] - t[5][q] * t[4][q]) + t[4][q] * (t[3][q] * t[5][q] - t[1][q] * t[4][q]);
                    least = least < whole ? least : whole;
                }
                for (int v = 0; v < PAIRS; v++) t[v][q] = least > 0 ? t[v][q] : own[v][q];
            }
            for (int f = 0; f < F; f++) std::memcpy(m[s][f], w[s][1 + f], some * sizeof(double)), std::memset(over[s][f], 0, some * sizeof(double));
            const auto add = [&](const std::vector<Moments::Term>& terms, double (*to)[SOME])
            {
                for (const Moments::Term& term : terms)
                {
                    double* const out = to[term.to];
                    const double* const k = w[s][1 + term.cumulant];
                    const double share = term.share;
                    if (term.moment < 0)
#pragma omp simd
                        for (int q = 0; q < some; q++) out[q] += share * k[q];
                    else
                    {
                        const double* const with = m[s][term.moment];
#pragma omp simd
                        for (int q = 0; q < some; q++) out[q] += share * k[q] * with[q];
                    }
                }
            };
            add(moments.up, m[s]);
            add(moments.over[n], over[s]);
        }
#pragma omp simd
        for (int q = 0; q < some; q++)
        {
            const double u = w[0][1 + n][q], v = w[1][1 + n][q], c = far * std::sqrt(w[0][1 + D + n][q]), e = far * std::sqrt(w[1][1 + D + n][q]);
            const double a = u - c < v - e ? u - c : v - e, b = u + c > v + e ? u + c : v + e;
            low[q] = a < 0 ? a : 0.0, high[q] = b > 0 ? b : 0.0;
        }
        for (int v = 0; v < ALL; v++)
        {
            double* const out = flux[v] + from;
            const bool field = v > 0 && v <= F;
#pragma omp simd
            for (int q = 0; q < some; q++)
            {
                const double one = field ? m[0][v > 0 ? v - 1 : 0][q] : v ? w[0][v][q] : 1.0, two = field ? m[1][v > 0 ? v - 1 : 0][q] : v ? w[1][v][q] : 1.0;
                const double first = field ? over[0][v > 0 ? v - 1 : 0][q] : one * w[0][1 + n][q], second = field ? over[1][v > 0 ? v - 1 : 0][q] : two * w[1][1 + n][q];
                const double r = w[0][0][q], p = w[1][0][q];
                out[q] = (high[q] * r * first - low[q] * p * second + high[q] * low[q] * (p * two - r * one)) / (high[q] - low[q]);
            }
        }
    }
}

template <int D, bool HIGH, bool INNER>
void over(const Ladder& ladder, const Moments& moments, double far, double calm, Edges& e, int count)
{
    constexpr int SOME = Edges::SOME, PAIRS = D * (D + 1) / 2;
    constexpr int at[3][3] = {{0, D == 2 ? 2 : 3, 4}, {D == 2 ? 2 : 3, 1, 5}, {4, 5, 2}};
    const int F = HIGH ? ladder.fields : D + PAIRS, ALL = 1 + F + INNER;
    alignas(64) double U[2][Edges::MOST][SOME], G[2][Edges::MOST][SOME], go[2][SOME], fast[2][SOME], rough[SOME];
    for (int s = 0; s < 2; s++)
    {
        double (*const is)[SOME] = e.is[s], (*const by)[SOME] = e.by[s];
#pragma omp simd
        for (int q = 0; q < count; q++)         // where there would be nothing left of it, or no variance, it is at the edge what it is in the middle
        {
            const double a = is[1 + D][q] + by[1 + D][q], b = is[2 + D][q] + by[2 + D][q], c = is[1 + 2 * D][q] + by[1 + 2 * D][q];
            double least = a * b - c * c, was = is[1 + D][q] * is[2 + D][q] - is[1 + 2 * D][q] * is[1 + 2 * D][q];
            if (D == 3)
            {
                const double f = is[3 + D][q] + by[3 + D][q], g = is[2 + 2 * D][q] + by[2 + 2 * D][q], h = is[3 + 2 * D][q] + by[3 + 2 * D][q];
                const double whole = a * (b * f - h * h) - c * (c * f - h * g) + g * (c * h - b * g);
                const double A = is[1 + D][q], B = is[2 + D][q], C = is[1 + 2 * D][q], E = is[3 + D][q], P = is[2 + 2 * D][q], R = is[3 + 2 * D][q];
                const double old = A * (B * E - R * R) - C * (C * E - R * P) + P * (C * R - B * P);
                least = least > 0.02 * was ? whole : -1.0, was = old;
            }
            const double inside = INNER ? is[ALL - 1][q] + by[ALL - 1][q] - 0.1 * is[ALL - 1][q] : 1.0;
            go[s][q] = (is[0][q] + by[0][q] > 0.2 * is[0][q]) & (a > 0) & (least > 0.02 * was) & (inside > 0) ? 1.0 : 0.0;
        }
        for (int v = 0; v < ALL; v++)
#pragma omp simd
            for (int q = 0; q < count; q++) by[v][q] = is[v][q] + go[s][q] * by[v][q];
    }
    // how rough it is there: as much as the two sides do not agree on what is between them
#pragma omp simd
    for (int q = 0; q < count; q++)
    {
        double most = 0;
        const double rho = 0.5 * (e.is[0][0][q] + e.is[1][0][q]), heat = 0.5 * (e.is[0][1 + D][q] + e.is[1][1 + D][q]), root = std::sqrt(heat > 0 ? heat : 0.0);
        for (int v = 0; v <= D; v++)
        {
            const double one = std::abs(e.by[0][v][q] - e.by[1][v][q]) / (std::abs(e.is[0][v][q] - e.is[1][v][q]) + 0.05 * (v ? root : rho) + 1e-300);
            most = one > most ? one : most;
        }
        const double part = 2 * most * most / (most * most + 0.25);
        rough[q] = calm + (1 - calm) * (part < 1 ? part : 1.0);
    }
    for (int s = 0; s < 2; s++)
    {
        double (*const is)[SOME] = e.by[s], (*const u)[SOME] = U[s], (*const g)[SOME] = G[s], *const along = go[s];
        alignas(64) double tn[D][SOME];
#pragma omp simd
        for (int q = 0; q < count; q++)
        {
            double sum = -e.w[q], hot = 0;
            for (int i = 0; i < D; i++)
            {
                double t = 0;
                for (int j = 0; j < D; j++) t += e.n[j][q] * is[1 + D + at[i][j]][q];
                tn[i][q] = t, hot += e.n[i][q] * t, sum += e.n[i][q] * is[1 + i][q];
            }
            along[q] = sum, fast[s][q] = std::abs(sum) + far * std::sqrt(hot > 0 ? hot : 0.0);
            u[0][q] = is[0][q], g[0][q] = is[0][q] * sum;
        }
        if constexpr (!HIGH)
        {
            for (int i = 0; i < D; i++)
#pragma omp simd
                for (int q = 0; q < count; q++) u[1 + i][q] = is[0][q] * is[1 + i][q], g[1 + i][q] = along[q] * u[1 + i][q] + is[0][q] * tn[i][q];
            for (int i = 0; i < D; i++)
                for (int j = i; j < D; j++)
                {
                    const int v = 1 + D + at[i][j];
#pragma omp simd
                    for (int q = 0; q < count; q++)
                        u[v][q] = is[0][q] * (is[1 + i][q] * is[1 + j][q] + is[v][q]), g[v][q] = along[q] * u[v][q] + is[0][q] * (is[1 + i][q] * tn[j][q] + is[1 + j][q] * tn[i][q]);
                }
        }
        else
        {
            for (int f = 0; f < F; f++) std::memcpy(u[1 + f], is[1 + f], count * sizeof(double)), std::memset(g[1 + f], 0, count * sizeof(double));
            for (const Moments::Term& term : moments.up)
            {
                double* const out = u[1 + term.to];
                const double *const k = is[1 + term.cumulant], *const m = u[1 + term.moment], share = term.share;
#pragma omp simd
                for (int q = 0; q < count; q++) out[q] += share * k[q] * m[q];
            }
            for (int l = 0; l < D; l++)
                for (const Moments::Term& term : moments.over[l])
                {
                    double* const out = g[1 + term.to];
                    const double *const k = is[1 + term.cumulant], *const m = term.moment < 0 ? nullptr : u[1 + term.moment], *const n = e.n[l], share = term.share;
                    if (m)
#pragma omp simd
                        for (int q = 0; q < count; q++) out[q] += n[q] * share * k[q] * m[q];
                    else
#pragma omp simd
                        for (int q = 0; q < count; q++) out[q] += n[q] * share * k[q];
                }
            for (int f = 1; f <= F; f++)
#pragma omp simd
                for (int q = 0; q < count; q++) g[f][q] = is[0][q] * (g[f][q] - e.w[q] * u[f][q]), u[f][q] *= is[0][q];
        }
        if constexpr (INNER)
#pragma omp simd
            for (int q = 0; q < count; q++) u[ALL - 1][q] = is[0][q] * is[ALL - 1][q], g[ALL - 1][q] = along[q] * u[ALL - 1][q];
    }
    for (int v = 0; v < ALL; v++)
#pragma omp simd
        for (int q = 0; q < count; q++)
        {
            const double most = fast[0][q] > fast[1][q] ? fast[0][q] : fast[1][q];
            e.out[v][q] = 0.5 * (G[0][v][q] + G[1][v][q]) - 0.5 * most * rough[q] * (U[1][v][q] - U[0][v][q]), e.mean[v][q] = 0.5 * (U[0][v][q] + U[1][v][q]);
        }
}
void any_over(const Ladder& ladder, const Moments& moments, bool inner, double far, double calm, Edges& e, int count)
{
    const auto one = [&]<int D>() { if (ladder.order > 2) inner ? over<D, true, true>(ladder, moments, far, calm, e, count) : over<D, true, false>(ladder, moments, far, calm, e, count);
                                    else inner ? over<D, false, true>(ladder, moments, far, calm, e, count) : over<D, false, false>(ladder, moments, far, calm, e, count); };
    if (ladder.dimensions == 2) one.template operator()<2>();
    else one.template operator()<3>();
}

} // namespace

Kernels VARIANT() { return {transform, any_products, climb, any_hold, any_flux, any_faces, stairs, any_over}; }

} // namespace flowfield
