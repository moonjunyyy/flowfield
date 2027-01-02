#include "net_card.h"

#include <cmath>
#include <stdexcept>

const char* const flowfield::NET_KERNELS = R"(
// ── what goes over the edges of the net of the cells (across.inl) ── P, Q of the parts as above; T, F: P, Q of the gas
#define TELLS 14
#define LINE 16

// how the plane of one that is beside k goes, into the slot s of it. 0: no more room
FUNCTION int slot_of(long k, int j, int* found, int d, GLOBAL int* who, GLOBAL REAL* tells, GLOBAL const int* C, GLOBAL const REAL* X, GLOBAL const REAL* lift, GLOBAL const REAL* leans,
                     GLOBAL const int* P, GLOBAL const REAL* Q)
{
    for (int s = 0; s < *found; s++) if (who[k * SLOTS + s] == j) return s;
    if (*found >= SLOTS) return -1;
    int s = (*found)++;
    REAL w[3];
    w[2] = 0;
    REAL off = between(k, j, d, w, C, X, lift, leans, P, Q);
    who[k * SLOTS + s] = j;
    GLOBAL REAL* to = tells + (k * SLOTS + s) * TELLS;
    for (int a = 0; a < 3; a++) to[a] = w[a];
    to[3] = off;
    for (int a = 4; a < TELLS; a++) to[a] = 0;
    return s;
}
// whole: how large a part is, its middle, its variance as Theta is written in space, how far it goes; below 0: what ends it is not only others
KERNEL net_flat(long count, GLOBAL const int* order, GLOBAL const int* bins, GLOBAL const int* C, GLOBAL const REAL* X, GLOBAL const REAL* lift, GLOBAL const REAL* leans, GLOBAL const int* P,
                GLOBAL const REAL* Q, GLOBAL int* few, GLOBAL int* who, GLOBAL REAL* tells, GLOBAL REAL* whole)
{
    long k = AT;
    if (k >= count) return;
    Flat one, two;
    REAL far, all = 0, x1 = 0, y1 = 0, xx = 0, xy = 0, yy = 0;
    Flat* p = part_flat(&one, &two, &far, k, order, bins, C, X, lift, leans, P, Q);
    int found = 0, ends = 0;
    for (int i = 0; i < p->count; i++)
    {
        int j = i + 1 < p->count ? i + 1 : 0;
        REAL x = p->x[i], y = p->y[i], u = p->x[j], v = p->y[j], w = x * v - u * y;
        all += w; x1 += w * (x + u); y1 += w * (y + v);
        xx += w * (x * x + x * u + u * u); yy += w * (y * y + y * v + v * v); xy += w * (2 * x * y + x * v + u * y + 2 * u * v);
        if (p->of[i] < 0) { ends = 1; continue; }
        int s = slot_of(k, p->of[i], &found, 2, who, tells, C, X, lift, leans, P, Q);
        if (s < 0) { found = SLOTS + 1; break; }
        GLOBAL REAL* to = tells + (k * SLOTS + s) * TELLS;
        to[4] = sqrt((u - x) * (u - x) + (v - y) * (v - y)); to[5] = R(0.5) * (x + u); to[6] = R(0.5) * (y + v);
    }
    GLOBAL REAL* o = whole + k * 11;
    for (int v = 0; v < 11; v++) o[v] = 0;
    few[k] = found;
    o[10] = ends ? -sqrt(far) : sqrt(far);
    if (!(all > 0)) return;
    REAL mx = x1 / (3 * all), my = y1 / (3 * all);
    o[0] = R(0.5) * all; o[1] = mx; o[2] = my;
    o[4] = xx / (6 * all) - mx * mx; o[5] = yy / (6 * all) - my * my; o[7] = xy / (12 * all) - mx * my;
}
KERNEL net_solid(long count, GLOBAL const int* order, GLOBAL const int* bins, GLOBAL const int* C, GLOBAL const REAL* X, GLOBAL const REAL* lift, GLOBAL const REAL* leans, GLOBAL const int* P,
                 GLOBAL const REAL* Q, GLOBAL int* few, GLOBAL int* who, GLOBAL REAL* tells, GLOBAL REAL* whole)
{
    long k = AT;
    if (k >= count) return;
    Solid_ one, two;
    Cutting room;
    REAL far, c[20];
    Solid_* p = part_solid(&one, &two, &room, &far, k, order, bins, C, X, lift, leans, P, Q);
    int found = 0, ends = 0;
    for (int f = 0; f < p->faces; f++)
    {
        if (p->of[f] < 0) { ends = 1; continue; }
        REAL n[3], all = 0, mid[3], sq[6];
        solid_out(p, f, n);
        REAL twice = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        int s = slot_of(k, p->of[f], &found, 3, who, tells, C, X, lift, leans, P, Q);
        if (s < 0) { found = SLOTS + 1; break; }
        if (!(twice > 0)) continue;
        for (int a = 0; a < 3; a++) mid[a] = 0;
        for (int a = 0; a < 6; a++) sq[a] = 0;
        const REAL* o = p->x[p->turn[p->start[f]]];
        for (int e = p->start[f] + 1; e + 1 < p->start[f + 1]; e++)
        {
            const REAL *a = p->x[p->turn[e]], *b = p->x[p->turn[e + 1]];
            REAL u0 = a[0] - o[0], u1 = a[1] - o[1], u2 = a[2] - o[2], w0 = b[0] - o[0], w1 = b[1] - o[1], w2 = b[2] - o[2];
            REAL part = ((u1 * w2 - u2 * w1) * n[0] + (u2 * w0 - u0 * w2) * n[1] + (u0 * w1 - u1 * w0) * n[2]) / twice;
            all += part;
            for (int x = 0; x < 3; x++)
            {
                mid[x] += part * (o[x] + a[x] + b[x]) / 3;
                for (int y = x; y < 3; y++) sq[pair(3, x, y)] += part * (o[x] * o[y] + a[x] * a[y] + b[x] * b[y] + (o[x] + a[x] + b[x]) * (o[y] + a[y] + b[y])) / 12;
            }
        }
        GLOBAL REAL* to = tells + (k * SLOTS + s) * TELLS;
        to[4] = R(0.5) * twice;
        for (int x = 0; x < 3; x++) { mid[x] /= all; to[5 + x] = mid[x]; }
        for (int x = 0; x < 3; x++) for (int y = x; y < 3; y++) to[8 + pair(3, x, y)] = sq[pair(3, x, y)] / all - mid[x] * mid[y];
    }
    solid_contents(p, c);
    GLOBAL REAL* o = whole + k * 11;
    for (int v = 0; v < 11; v++) o[v] = 0;
    few[k] = found;
    o[10] = ends ? -sqrt(far) : sqrt(far);
    if (!(c[0] > 0)) return;
    o[0] = c[0];
    for (int a = 0; a < 3; a++) o[1 + a] = c[1 + a] / c[0];
    for (int a = 0; a < 3; a++) for (int b = a; b < 3; b++) o[4 + pair(3, a, b)] = c[two_of(a, b)] / c[0] - o[1 + a] * o[1 + b];
}

// read_all: the slopes of what the fluid is, [cells][d][values]. W: of a wall: how much of it is a slope [3], v [3], the heat (below 0: none)
KERNEL net_slopes(long count, GLOBAL const REAL* prime, GLOBAL REAL* slopes, GLOBAL const int* from, GLOBAL const int* beyond, GLOBAL const int* line, GLOBAL const REAL* by, GLOBAL const REAL* lines,
                  GLOBAL const int* walls, GLOBAL const REAL* W, GLOBAL const int* T)
{
    long k = AT;
    if (k >= count) return;
    int d = T[1], V = T[2], inner = T[5];
    REAL g[3][MOST], low[MOST], high[MOST], least[MOST], size[MOST], mine[MOST];
    for (int v = 0; v < V; v++) { mine[v] = low[v] = high[v] = prime[k * V + v]; least[v] = 1; for (int a = 0; a < 3; a++) g[a][v] = 0; }
    for (int s = from[k]; s < from[k + 1]; s++)
    {
        GLOBAL const REAL* other = prime + (long)beyond[s] * V;
        for (int v = 0; v < V; v++)
        {
            REAL o = other[v];
            for (int a = 0; a < d; a++) g[a][v] += by[(long)s * d + a] * (o - mine[v]);
            if (o < low[v]) low[v] = o;
            if (o > high[v]) high[v] = o;
        }
    }
    for (int w = walls[k]; w < walls[k + 1]; w++)
    {
        GLOBAL const REAL* is = W + (long)w * 7;
        for (int v = 1; v < V; v++)
        {
            int speed = v <= d, warm = !speed && is[6] >= 0 && (v <= 2 * d || (inner && v == V - 1));
            if (!speed && !warm) continue;
            REAL o = speed ? is[2 + v] : is[6];
            for (int a = 0; a < d; a++) g[a][v] += is[a] * (o - mine[v]);
            if (o < low[v]) low[v] = o;
            if (o > high[v]) high[v] = o;
        }
    }
    REAL heat = 0, most = 0;
    for (int a = 0; a < d; a++) heat += mine[1 + d + a] / d;
    REAL root = sqrt(heat > 0 ? heat : 0);
    for (int v = 0; v < V; v++)
    {
        REAL is = v == 0 ? mine[0] : inner && v == V - 1 ? heat : v <= d ? root : v - 1 < T[9] ? heat : v - 1 < T[10] ? heat * root : heat * heat;
        REAL range = (high[v] - low[v]) / (R(0.3) * is);
        size[v] = range * range / (1 + range * range);
        if (size[v] > most) most = size[v];
    }
    if (most >= R(1e-3))
    {
        for (int s = from[k]; s < from[k + 1]; s++)
        {
            int e = line[s];
            GLOBAL const REAL* x = lines + (long)(e > 0 ? e - 1 : -e - 1) * LINE + (e > 0 ? 4 : 7);
            for (int v = 0; v < V; v++)
            {
                REAL step = 0;
                for (int a = 0; a < d; a++) step += g[a][v] * x[a];
                REAL room = step > 0 ? high[v] - mine[v] : low[v] - mine[v], part = fabs(room) / (fabs(step) + R(1e-30));
                if (part < least[v]) least[v] = part;
            }
        }
        for (int a = 0; a < d; a++) for (int v = 0; v < V; v++) g[a][v] *= 1 - size[v] * (1 - least[v]);
    }
    for (int a = 0; a < d; a++) for (int v = 0; v < V; v++) slopes[(k * d + a) * V + v] = g[a][v];
}
// in_the_middle. H: how many ways there are to part a cumulant into two, and of each: of which, the one, the other
KERNEL net_middles(long count, GLOBAL REAL* prime, GLOBAL const REAL* slopes, GLOBAL const REAL* roots, GLOBAL const int* T, GLOBAL const int* H)
{
    long k = AT;
    if (k >= count) return;
    int d = T[1], V = T[2], inner = T[5];
    REAL is[MOST], more[MOST], by[MOST], to[MOST];
    for (int v = 0; v < V; v++) { is[v] = prime[k * V + v]; more[v] = 0; }
    for (int q = 0; q < d; q++)
    {
        for (int v = 0; v < V; v++) { by[v] = 0; for (int a = 0; a < d; a++) by[v] += roots[(k * d + q) * 3 + a] * slopes[(k * d + a) * V + v]; }
        for (int h = 0; h < H[0]; h++) more[H[1 + 3 * h]] += by[H[2 + 3 * h]] * by[H[3 + 3 * h]];
        for (int v = 1; v < V; v++) more[v] += by[0] / is[0] * by[v];
    }
    for (REAL part = 1; part > R(0.1); part *= R(0.5))
    {
        for (int v = 0; v < V; v++) to[v] = is[v] - part * more[v];
        if (!(to[1 + d] > R(0.2) * is[1 + d]) || !(least_of(d, to + 1 + d) > R(0.2) * least_of(d, is + 1 + d)) || (inner && !(to[V - 1] > R(0.2) * is[V - 1]))) continue;
        for (int v = 0; v < V; v++) prime[k * V + v] = to[v];
        return;
    }
}

// what is kept of a unit, and what of it goes along n where the edge goes at w
FUNCTION void carried(const REAL* is, const REAL* n, REAL w, REAL far, REAL* U, REAL* G, REAL* fast, GLOBAL const int* T, GLOBAL const REAL* F)
{
    int d = T[1], V = T[2], fields = T[3];
    REAL m[MOST], over[MOST], go = -w, hot = 0, rho = is[0];
    for (int i = 0; i < d; i++) { go += n[i] * is[1 + i]; for (int j = 0; j < d; j++) hot += n[i] * n[j] * is[1 + d + pair(d, i, j)]; }
    *fast = fabs(go) + far * sqrt(hot > 0 ? hot : 0);
    raised(is, m, T, F);
    for (int f = 0; f < fields; f++) over[f] = 0;
    for (int l = 0; l < d; l++)
        for (int k = T[14 + l]; k < T[14 + l] + T[17 + l]; k++)
        {
            GLOBAL const int* t = T + TERMS + 3 * k;
            over[t[0]] += n[l] * F[SHARES + k] * is[1 + t[1]] * (t[2] < 0 ? 1 : m[t[2]]);
        }
    U[0] = rho; G[0] = rho * go;
    for (int f = 0; f < fields; f++) { U[1 + f] = rho * m[f]; G[1 + f] = rho * (over[f] - w * m[f]); }
    if (T[5]) { U[V - 1] = rho * is[V - 1]; G[V - 1] = go * U[V - 1]; }
}
// give: lines: how long, n [3], from the middle of the one and of the other [3] each, how far it reaches [2][3]. mass: what of the amount goes over, and so much less for each length farther
KERNEL net_gives(long count, GLOBAL const int* ends, GLOBAL const REAL* lines, GLOBAL const REAL* way, GLOBAL const REAL* turns, GLOBAL const REAL* prime, GLOBAL const REAL* slopes, GLOBAL REAL* over,
                 GLOBAL REAL* mean, GLOBAL REAL* mass, GLOBAL const int* T, GLOBAL const REAL* F, GLOBAL const int* H, REAL time, REAL amount, REAL calm, int plain)
{
    long e = AT;
    if (e >= count) return;
    int d = T[1], V = T[2];
    GLOBAL const REAL* L = lines + e * LINE;
    REAL is[2][MOST], at[2][MOST], by[MOST], U[2][MOST], G[2][MOST], fast[2], n[3], w = way[e] / time;
    for (int a = 0; a < 3; a++) n[a] = L[1 + a];
    for (int s = 0; s < 2; s++)
    {
        GLOBAL const REAL *p = prime + (long)ends[2 * e + s] * V, *g = slopes + (long)ends[2 * e + s] * d * V;
        for (int v = 0; v < V; v++) { is[s][v] = at[s][v] = p[v]; for (int a = 0; a < d; a++) at[s][v] += g[a * V + v] * L[4 + 3 * s + a]; }
        for (int r = 0; r < d - 1 && !plain; r++)
        {
            REAL more[MOST];
            for (int v = 0; v < V; v++) { by[v] = more[v] = 0; for (int a = 0; a < d; a++) by[v] += g[a * V + v] * L[10 + 3 * r + a]; }
            for (int h = 0; h < H[0]; h++) more[H[1 + 3 * h]] += by[H[2 + 3 * h]] * by[H[3 + 3 * h]];
            for (int v = 1; v < V; v++) at[s][v] += more[v] + by[0] / is[s][0] * by[v];
        }
        REAL was = d == 2 ? is[s][3] * is[s][4] - is[s][5] * is[s][5] : 0, now = d == 2 ? at[s][3] * at[s][4] - at[s][5] * at[s][5] : 0;
        int fine = at[s][0] > R(0.2) * is[s][0] && at[s][1 + d] > 0 && (!T[5] || at[s][V - 1] > R(0.1) * is[s][V - 1]);
        if (d == 2) fine = fine && now > R(0.02) * was;
        else
        {
            REAL x = at[s][4] * at[s][5] - at[s][7] * at[s][7], y = is[s][4] * is[s][5] - is[s][7] * is[s][7];
            REAL a = at[s][4] * (at[s][5] * at[s][6] - at[s][9] * at[s][9]) - at[s][7] * (at[s][7] * at[s][6] - at[s][9] * at[s][8]) + at[s][8] * (at[s][7] * at[s][9] - at[s][5] * at[s][8]);
            REAL b = is[s][4] * (is[s][5] * is[s][6] - is[s][9] * is[s][9]) - is[s][7] * (is[s][7] * is[s][6] - is[s][9] * is[s][8]) + is[s][8] * (is[s][7] * is[s][9] - is[s][5] * is[s][8]);
            fine = fine && x > R(0.02) * y && a > R(0.02) * b;
        }
        if (!fine) for (int v = 0; v < V; v++) at[s][v] = is[s][v];
    }
    REAL most = 0, rho = R(0.5) * (is[0][0] + is[1][0]), heat = R(0.5) * (is[0][1 + d] + is[1][1 + d]), root = sqrt(heat > 0 ? heat : 0);
    for (int v = 0; v <= d; v++)
    {
        REAL one = fabs(at[0][v] - at[1][v]) / (fabs(is[0][v] - is[1][v]) + R(0.05) * (v ? root : rho) + R(1e-30));
        if (one > most) most = one;
    }
    REAL part = 2 * most * most / (most * most + R(0.25)), rough = calm + (1 - calm) * (part < 1 ? part : 1), times = L[0] / amount;
    for (int s = 0; s < 2; s++) carried(at[s], n, w, F[3], U[s], G[s], fast + s, T, F);
    REAL fastest_ = fast[0] > fast[1] ? fast[0] : fast[1], out[MOST];
    for (int v = 0; v < V; v++)
    {
        out[v] = time * (R(0.5) * (G[0][v] + G[1][v]) - R(0.5) * fastest_ * rough * (U[1][v] - U[0][v]));
        mean[e * V + v] = times * R(0.5) * (U[0][v] + U[1][v]);
    }
    for (int r = 0; r < d - 1 && !plain; r++)
    {
        REAL turn = turns[2 * e + r];
        if (turn == 0) continue;
        for (int s = 0; s < 2; s++)
        {
            GLOBAL const REAL* g = slopes + (long)ends[2 * e + s] * d * V;
            REAL up[MOST], low[MOST], m[2][MOST];
            for (int v = 0; v < V; v++) { REAL more = 0; for (int a = 0; a < d; a++) more += g[a * V + v] * L[10 + 3 * r + a]; up[v] = at[s][v] + more; low[v] = at[s][v] - more; }
            raised(up, m[0], T, F);
            raised(low, m[1], T, F);
            out[0] -= R(0.25) * turn * (up[0] - low[0]);
            for (int f = 0; f < T[3]; f++) out[1 + f] -= R(0.25) * turn * (up[0] * m[0][f] - low[0] * m[1][f]);
            if (T[5]) out[V - 1] -= R(0.25) * turn * (up[0] * up[V - 1] - low[0] * low[V - 1]);
        }
    }
    for (int v = 0; v < V; v++) over[e * V + v] = times * out[v];
    mass[2 * e] = times * out[0]; mass[2 * e + 1] = mean[e * V];
}
KERNEL net_gathers(long count, GLOBAL const int* from, GLOBAL const int* line, GLOBAL const REAL* over, GLOBAL const REAL* mean, GLOBAL const REAL* more, GLOBAL REAL* out, int V, int farther)
{
    long k = AT;
    if (k >= count) return;
    REAL sum[MOST];
    for (int v = 0; v < V; v++) sum[v] = 0;
    for (int s = from[k]; s < from[k + 1]; s++)
    {
        int e = line[s], sign = e > 0 ? 1 : -1;
        long q = (long)(e > 0 ? e - 1 : -e - 1);
        REAL less = farther ? more[q] : 0;
        for (int v = 0; v < V; v++) sum[v] += sign * (over[q * V + v] - less * mean[q * V + v]);
    }
    for (int v = 0; v < V; v++) out[k * V + v] = sum[v];
}
)";

namespace flowfield {

NetCard::NetCard(const State& state, const std::string& device, bool single, double side)
    : OnCard(device, single), d(state.d), values(state.values), side(side), tolerance(single ? 2e-5 : 1e-9)
{
    const Ladder& ladder = state.ladder;
    // as GasCard has them
    const auto first = [&](int order) { return order < static_cast<int>(ladder.first.size()) ? ladder.first[order] : ladder.fields; };
    std::vector<std::int32_t> T = {state.law.grid, d, values, ladder.fields, state.pairs, state.inner, 0, ladder.order, state.law.bath, first(3), first(4), first(5), 0, 0, 0, 0, 0, 0, 0, 0}, H = {0};
    std::vector<double> F(48, 0.0);
    F[3] = state.farthest(), F[4] = MOST_THIRD, F[5] = MOST_FOURTH;
    const auto add = [&](const std::vector<Moments::Term>& terms) { for (const Moments::Term& t : terms) T.insert(T.end(), {t.to, t.cumulant, t.moment}), F.push_back(t.share); };
    add(state.moments.up), T[12] = static_cast<std::int32_t>(state.moments.up.size());
    for (int a = 0; a < d; a++) T[14 + a] = static_cast<std::int32_t>(F.size()) - 48, T[17 + a] = static_cast<std::int32_t>(state.moments.over[a].size()), add(state.moments.over[a]);
    for (const Ladder::Parting& p : ladder.halves) H.insert(H.end(), {1 + p.to, 1 + p.parts[0], 1 + p.parts[1]}), H[0]++;
    lay("T", T), lay("H", H), put("F", F.data(), static_cast<long>(F.size()));
}

void NetCard::sites(const std::vector<Vector>& site, const std::vector<int>& order, const std::vector<long>& bins, int along_, const std::array<bool, 3>& ends)
{
    along = along_, open = ends, cells = static_cast<long>(site.size());
    std::vector<std::int32_t> bin(cells * d);
    std::vector<double> rest(cells * d);
    for (long i = 0; i < cells; i++)
        for (int a = 0; a < d; a++)
        {
            const double x = ends[a] ? site[i][a] : site[i][a] - side * std::floor(site[i][a] / side);
            const int b = std::clamp(static_cast<int>(std::floor(x / side * along)), 0, along - 1);
            bin[i * d + a] = b, rest[i * d + a] = x - b * (side / along);
        }
    lay("C", bin), put("X", rest.data(), cells * d);
    lay("order", std::vector<std::int32_t>(order.begin(), order.end())), lay("bins", std::vector<std::int32_t>(bins.begin(), bins.end()));
    lay("P", std::vector<std::int32_t>{along, ends[0], ends[1], ends[2]});
}

void NetCard::divide(const std::vector<double>& lift, const std::vector<Vector>& leans, const std::array<double, 9>& metric, double reach, double wide, const double* low, const double* high)
{
    std::vector<double> lean(cells * d), Q = {side / along, side, reach, wide, 0.0};
    for (long k = 0; k < cells; k++) for (int a = 0; a < d; a++) lean[k * d + a] = leans[k][a];
    Q.insert(Q.end(), metric.begin(), metric.end()), Q.insert(Q.end(), low, low + 3), Q.insert(Q.end(), high, high + 3);
    put("Q", Q.data(), static_cast<long>(Q.size())), put("lift", lift.data(), cells), put("leans", lean.data(), cells * d);
    bytes("few", cells * sizeof(std::int32_t)), bytes("who", cells * SLOTS * sizeof(std::int32_t)), room("tells", cells * SLOTS * TELLS), room("whole", cells * WHOLE);
    run(d == 2 ? "net_flat" : "net_solid", cells, {at("order"), at("bins"), at("C"), at("X"), at("lift"), at("leans"), at("P"), at("Q"), at("few"), at("who"), at("tells"), at("whole")});
    few.resize(cells), who.resize(cells * SLOTS), tells.resize(cells * SLOTS * TELLS), whole.resize(cells * WHOLE);
    take("few", few.data(), cells), take("who", who.data(), cells * SLOTS), take("tells", tells.data(), cells * SLOTS * TELLS), take("whole", whole.data(), cells * WHOLE);
    for (const int one : few) if (one > SLOTS) throw std::runtime_error("a cell has too many beside it");
}

void NetCard::net(const std::vector<std::int32_t>& ends, const std::vector<double>& lines, const std::vector<std::int32_t>& from, const std::vector<std::int32_t>& beyond, const std::vector<std::int32_t>& line,
                  const std::vector<double>& by, const std::vector<double>& roots, const std::vector<std::int32_t>& walls)
{
    edges = static_cast<long>(ends.size()) / 2, cells = static_cast<long>(from.size()) - 1;
    lay("ends", ends), lay("from", from), lay("beyond", beyond), lay("line", line), lay("walls", walls);
    put("lines", lines.data(), static_cast<long>(lines.size())), put("by", by.data(), static_cast<long>(by.size())), put("roots", roots.data(), static_cast<long>(roots.size()));
}

void NetCard::read(std::vector<double>& prime, std::vector<double>& slopes, const std::vector<double>& walls, bool plain, bool back)
{
    put("prime", prime.data(), cells * values), room("slopes", cells * d * values), room("W", static_cast<long>(walls.size())), put("W", walls.data(), static_cast<long>(walls.size()));
    if (plain) std::fill(slopes.begin(), slopes.end(), 0.0), put("slopes", slopes.data(), cells * d * values);
    else
    {
        run("net_slopes", cells, {at("prime"), at("slopes"), at("from"), at("beyond"), at("line"), at("by"), at("lines"), at("walls"), at("W"), at("T")});
        run("net_middles", cells, {at("prime"), at("slopes"), at("roots"), at("T"), at("H")});
        if (back) take("prime", prime.data(), cells * values), take("slopes", slopes.data(), cells * d * values);
    }
}

void NetCard::give(double time, double amount, double calm, const std::vector<double>& way, const std::vector<double>& turns, std::vector<double>& mass, std::vector<double>& mean)
{
    put("way", way.data(), edges), put("turns", turns.data(), 2 * edges);
    room("over", edges * values), room("mean", edges * values), room("mass", 2 * edges);
    run("net_gives", edges, {at("ends"), at("lines"), at("way"), at("turns"), at("prime"), at("slopes"), at("over"), at("mean"), at("mass"), at("T"), at("F"), at("H"), real(time), real(amount), real(calm), OnCard::whole(calm >= 1)});
    std::vector<double> both(2 * edges);
    take("mass", both.data(), 2 * edges);
    mass.resize(edges), mean.resize(edges);
    for (long e = 0; e < edges; e++) mass[e] = both[2 * e], mean[e] = both[2 * e + 1];
}

void NetCard::gather(const std::vector<double>* more, std::vector<double>& out)
{
    room("more", edges), room("out", cells * values);
    if (more) put("more", more->data(), edges);
    run("net_gathers", cells, {at("from"), at("line"), at("over"), at("mean"), at("more"), at("out"), OnCard::whole(values), OnCard::whole(more != nullptr)});
    out.resize(cells * values);
    take("out", out.data(), cells * values);
}

} // namespace flowfield
