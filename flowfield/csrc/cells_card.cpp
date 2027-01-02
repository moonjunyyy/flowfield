#include "cells_card.h"

#include <cmath>
#include <numeric>
#include <stdexcept>

const char* const flowfield::CELLS_KERNELS = R"(
// ── the Gaussian cells ──
// P: bins along a side, whether the box ends (3).   Q: how wide a bin is, the side of the box, so far beyond a part others are looked for, half the box in which a part begins,
// the farthest corner of any piece, the metric (9), where the box begins (3) and ends (3)
#define SLOTS 48
#define CORNERS 112
#define FACES 56
#define ENDS 480
#define FLAT_MOST 28

// how far from one place to another along an axis, the near way round
FUNCTION REAL way_to(int bins, REAL rest, int a, GLOBAL const int* P, GLOBAL const REAL* Q)
{
    int along = P[0];
    if (!P[1 + a]) { if (2 * bins > along) bins -= along; else if (2 * bins < -along) bins += along; }
    REAL r = bins * Q[0] + rest;
    if (!P[1 + a]) { if (r > R(0.5) * Q[1]) r -= Q[1]; else if (r < -R(0.5) * Q[1]) r += Q[1]; }
    return r;
}
FUNCTION int bin_at(int c, int by, int along) { c = (c + by) % along; return c < 0 ? c + along : c; }
FUNCTION int seen_twice(int a, int along) { return 2 * a > along || 2 * a <= -along; }

// ── in the plane ──
typedef struct { int count; REAL x[FLAT_MOST], y[FLAT_MOST]; int of[FLAT_MOST]; } Flat;

FUNCTION void flat_add(Flat* p, REAL x, REAL y, int what) { if (p->count < FLAT_MOST) { p->x[p->count] = x; p->y[p->count] = y; p->of[p->count] = what; p->count++; } }

// Polygon::cut, from p into q; 0: nothing was cut off, and q is not it
FUNCTION int flat_cut(const Flat* p, Flat* q, REAL a, REAL b, REAL c, int what)
{
    REAL s[FLAT_MOST];
    int past = 0, left = 0;
    for (int i = 0; i < p->count; i++) { s[i] = a * p->x[i] + b * p->y[i] - c; past |= s[i] > 0; left |= s[i] < 0; }
    if (!past) return 0;
    q->count = 0;
    if (!left) return 1;
    for (int i = 0; i < p->count; i++)
    {
        int j = i + 1 < p->count ? i + 1 : 0;
        if (s[i] <= 0) flat_add(q, p->x[i], p->y[i], s[j] > 0 && s[i] == 0 ? what : p->of[i]);
        if ((s[i] < 0 && s[j] > 0) || (s[i] > 0 && s[j] < 0))
        {
            REAL t = s[i] / (s[i] - s[j]);
            flat_add(q, p->x[i] + t * (p->x[j] - p->x[i]), p->y[i] + t * (p->y[j] - p->y[i]), s[i] < 0 ? what : p->of[i]);
        }
    }
    if (q->count < 3) q->count = 0;
    return 1;
}
FUNCTION REAL flat_far(const Flat* p)
{
    REAL far = 0;
    for (int i = 0; i < p->count; i++) { REAL one = p->x[i] * p->x[i] + p->y[i] * p->y[i]; if (one > far) far = one; }
    return far;
}

// the edge between k and j: where w.r = off. Gives off
FUNCTION REAL between(long k, long j, int d, REAL* w, GLOBAL const int* C, GLOBAL const REAL* X, GLOBAL const REAL* lift, GLOBAL const REAL* leans, GLOBAL const int* P, GLOBAL const REAL* Q)
{
    REAL r[3], near = -lift[j];
    for (int a = 0; a < d; a++) r[a] = way_to(C[j * d + a] - C[k * d + a], X[j * d + a] - X[k * d + a], a, P, Q);
    for (int a = 0; a < d; a++)
    {
        REAL along = 0;
        for (int b = 0; b < d; b++) along += Q[5 + a * 3 + b] * r[b];
        near += r[a] * (along + 2 * leans[j * d + a]);
        w[a] = along + leans[j * d + a] - leans[k * d + a];
    }
    return R(0.5) * (near + lift[k]);
}

// whose part of the box k is: what of it no other has; of: who is beyond each edge
FUNCTION Flat* part_flat(Flat* one, Flat* two, REAL* farthest, long k, GLOBAL const int* order, GLOBAL const int* bins, GLOBAL const int* C, GLOBAL const REAL* X, GLOBAL const REAL* lift,
                         GLOBAL const REAL* leans, GLOBAL const int* P, GLOBAL const REAL* Q)
{
    Flat *p = one, *q = two;
    int along = P[0];
    REAL wide = Q[3], w[3];
    p->count = 0;
    flat_add(p, -wide, -wide, -1); flat_add(p, wide, -wide, -1); flat_add(p, wide, wide, -1); flat_add(p, -wide, wide, -1);
    for (int a = 0; a < 2; a++)
        for (int high = 0; high < 2 && P[1 + a] && p->count; high++)
        {
            REAL sign = high ? 1 : -1;
            if (flat_cut(p, q, a == 0 ? sign : 0, a == 1 ? sign : 0, sign * (Q[14 + 3 * high + a] - C[k * 2 + a] * Q[0] - X[k * 2 + a]), -3)) { Flat* t = p; p = q; q = t; }
        }
    REAL far = flat_far(p);
    for (int ring = 0; ring < 9 && p->count; ring++)
    {
        for (int a = -ring; a <= ring; a++)
            for (int b = -ring; b <= ring; b += (a == ring || a == -ring || ring == 0) ? 1 : 2 * ring)
            {
                if (seen_twice(a, along) || seen_twice(b, along)) continue;
                long bin = (long)bin_at(C[k * 2], a, along) * along + bin_at(C[k * 2 + 1], b, along);
                for (int s = bins[bin]; s < bins[bin + 1]; s++)
                {
                    int j = order[s];
                    if (j == k) continue;
                    REAL off = between(k, j, 2, w, C, X, lift, leans, P, Q);
                    if (off > 0 && off * off > far * (w[0] * w[0] + w[1] * w[1])) continue;
                    if (flat_cut(p, q, w[0], w[1], off, j)) { Flat* t = p; p = q; q = t; far = flat_far(p); }
                }
            }
        if (ring && ring * Q[0] > sqrt(far) + Q[2]) break;
    }
    *farthest = far;
    return p;
}

KERNEL parts_flat(long count, GLOBAL const int* order, GLOBAL const int* bins, GLOBAL const int* C, GLOBAL const REAL* X, GLOBAL const REAL* lift, GLOBAL const REAL* leans, GLOBAL const int* P,
                  GLOBAL const REAL* Q, GLOBAL int* few, GLOBAL int* who, GLOBAL REAL* plane, GLOBAL REAL* fars, GLOBAL REAL* areas)
{
    long k = AT;
    if (k >= count) return;
    Flat one, two;
    REAL w[3], far;
    Flat* p = part_flat(&one, &two, &far, k, order, bins, C, X, lift, leans, P, Q);
    REAL area = 0;
    for (int i = 1; i + 1 < p->count; i++) area += (p->x[i] - p->x[0]) * (p->y[i + 1] - p->y[0]) - (p->x[i + 1] - p->x[0]) * (p->y[i] - p->y[0]);
    areas[k] = R(0.5) * area;
    fars[k] = sqrt(far);
    int found = 0;
    for (int i = 0; i < p->count; i++)
    {
        int j = p->of[i], known = j < 0;
        for (int s = 0; s < found && !known; s++) known = who[k * SLOTS + s] == j;
        if (known) continue;
        if (found == SLOTS) { found++; break; }
        REAL off = between(k, j, 2, w, C, X, lift, leans, P, Q);
        who[k * SLOTS + found] = j;
        GLOBAL REAL* to = plane + (k * SLOTS + found) * 4;
        to[0] = w[0]; to[1] = w[1]; to[2] = 0; to[3] = off;
        found++;
    }
    few[k] = found;
}

// tells, of a piece about its middle: amount over what its density makes of it, how dense and its slope [2], the velocity [2], B [4], the heat besides, that within and its slope [2]
KERNEL deal_flat(long count, GLOBAL const int* bins, GLOBAL const int* where, GLOBAL const REAL* rest, GLOBAL const int* what, GLOBAL const REAL* tells, GLOBAL const REAL* corners, GLOBAL const int* C,
                 GLOBAL const REAL* X, GLOBAL const int* P, GLOBAL const REAL* Q, GLOBAL const int* few, GLOBAL const REAL* plane, GLOBAL const REAL* fars, GLOBAL REAL* got, GLOBAL REAL* edge)
{
    long k = AT;
    if (k >= count) return;
    int along = P[0], sides = few[k];
    REAL all[16], over[SLOTS], e[SLOTS][4], far = fars[k];
    for (int v = 0; v < 16; v++) all[v] = 0;
    for (int s = 0; s < sides; s++)
    {
        over[s] = 0;
        for (int a = 0; a < 2; a++) e[s][a] = plane[(k * SLOTS + s) * 4 + a];
        e[s][2] = plane[(k * SLOTS + s) * 4 + 3];
        e[s][3] = sqrt(e[s][0] * e[s][0] + e[s][1] * e[s][1]);
    }
    int ring = (int)((far + Q[4]) / Q[0]) + 1;
    if (ring > along / 2) ring = along / 2;
    Flat one, two;
    for (int a = -ring; a <= ring && sides; a++)
        for (int b = -ring; b <= ring; b++)
        {
            if (seen_twice(a, along) || seen_twice(b, along)) continue;
            long bin = (long)bin_at(C[k * 2], a, along) * along + bin_at(C[k * 2 + 1], b, along);
            for (int at = bins[bin]; at < bins[bin + 1]; at++)
            {
                GLOBAL const REAL* m = tells + (long)at * 15;
                REAL sx = way_to(where[at * 2] - C[k * 2], rest[at * 2] - X[k * 2], 0, P, Q), sy = way_to(where[at * 2 + 1] - C[k * 2 + 1], rest[at * 2 + 1] - X[k * 2 + 1], 1, P, Q), wide = m[14];
                if (sx * sx + sy * sy > (far + wide) * (far + wide)) continue;
                int out = 0;
                for (int s = 0; s < sides && !out; s++) out = e[s][0] * sx + e[s][1] * sy - e[s][2] > e[s][3] * wide;
                if (out) continue;
                Flat *p = &one, *q = &two;
                GLOBAL const REAL* c = corners + 2 * (long)what[at * 2];
                p->count = what[at * 2 + 1];
                for (int i = 0; i < p->count; i++) { p->x[i] = c[2 * i] + sx; p->y[i] = c[2 * i + 1] + sy; p->of[i] = -1; }
                for (int s = 0; s < sides && p->count; s++)
                    if (e[s][0] * sx + e[s][1] * sy - e[s][2] > -e[s][3] * wide && flat_cut(p, q, e[s][0], e[s][1], e[s][2], s)) { Flat* t = p; p = q; q = t; }
                if (!p->count) continue;
                // Integrals
                REAL i1 = 0, ix = 0, iy = 0, ixx = 0, ixy = 0, iyy = 0, ixxx = 0, ixxy = 0, ixyy = 0, iyyy = 0, by = m[0];
                for (int i = 0; i < p->count; i++)
                {
                    int j = i + 1 < p->count ? i + 1 : 0;
                    REAL x = p->x[i], y = p->y[i], u = p->x[j], v = p->y[j], w = x * v - u * y, xx = x * x, xu = x * u, uu = u * u, yy = y * y, yv = y * v, vv = v * v;
                    i1 += w; ix += w * (x + u); iy += w * (y + v);
                    ixx += w * (xx + xu + uu); iyy += w * (yy + yv + vv); ixy += w * (2 * x * y + x * v + u * y + 2 * u * v);
                    ixxx += w * (x + u) * (xx + uu); iyyy += w * (y + v) * (yy + vv);
                    ixxy += w * (xx * (3 * y + v) + 2 * xu * (y + v) + uu * (y + 3 * v)); ixyy += w * (yy * (3 * x + u) + 2 * yv * (x + u) + vv * (x + 3 * u));
                    if (p->of[i] >= 0)
                        over[p->of[i]] += by * (m[1] + m[2] * (R(0.5) * (x + u) - sx) + m[3] * (R(0.5) * (y + v) - sy)) * sqrt((u - x) * (u - x) + (v - y) * (v - y));
                }
                i1 /= 2; ix /= 6; iy /= 6; ixx /= 12; iyy /= 12; ixy /= 24; ixxx /= 20; iyyy /= 20; ixxy /= 60; ixyy /= 60;
                // Moved's take()
                GLOBAL const REAL* B = m + 6;
                REAL gx = m[2], gy = m[3], c0 = m[1] - gx * sx - gy * sy, o[16];
                REAL M = c0 * i1 + gx * ix + gy * iy, mx = c0 * ix + gx * ixx + gy * ixy, my = c0 * iy + gx * ixy + gy * iyy;
                REAL mxx = c0 * ixx + gx * ixxx + gy * ixxy, mxy = c0 * ixy + gx * ixxy + gy * ixyy, myy = c0 * iyy + gx * ixyy + gy * iyyy;
                REAL v0 = m[4] - sx * B[0] - sy * B[2], v1 = m[5] - sx * B[1] - sy * B[3];
                o[0] = M; o[1] = mx; o[2] = my;
                o[3] = v0 * M + B[0] * mx + B[2] * my; o[4] = v1 * M + B[1] * mx + B[3] * my;
                o[5] = mxx; o[6] = mxy; o[7] = myy;
                o[8] = v0 * mx + B[0] * mxx + B[2] * mxy; o[9] = v1 * mx + B[1] * mxx + B[3] * mxy;
                o[10] = v0 * my + B[0] * mxy + B[2] * myy; o[11] = v1 * my + B[1] * mxy + B[3] * myy;
                o[12] = v0 * o[3] + B[0] * o[8] + B[2] * o[10] + m[10] * M;
                o[13] = v0 * o[4] + B[0] * o[9] + B[2] * o[11];
                o[14] = v1 * o[4] + B[1] * o[9] + B[3] * o[11] + m[10] * M;
                o[15] = (m[11] - m[12] * sx - m[13] * sy) * M + m[12] * mx + m[13] * my;
                for (int v = 0; v < 16; v++) all[v] += by * o[v];
            }
        }
    for (int v = 0; v < 16; v++) got[k * 16 + v] = all[v];
    for (int s = 0; s < sides; s++) edge[k * SLOTS + s] = over[s];
}

// ── in space ── solid.h's Solid
typedef struct { int corners, faces; REAL x[CORNERS][3]; short start[FACES + 1]; short turn[ENDS]; int of[FACES]; } Solid_;

FUNCTION void solid_face(Solid_* s, int f, int a, int b, int c, int e)
{
    s->start[f] = (short)(4 * f); s->of[f] = -1;
    s->turn[4 * f] = (short)a; s->turn[4 * f + 1] = (short)b; s->turn[4 * f + 2] = (short)c; s->turn[4 * f + 3] = (short)e;
}
FUNCTION void solid_box(Solid_* s, REAL half_)
{
    s->corners = 8; s->faces = 6; s->start[6] = 24;
    for (int i = 0; i < 8; i++) for (int a = 0; a < 3; a++) s->x[i][a] = i >> a & 1 ? half_ : -half_;
    solid_face(s, 0, 0, 4, 6, 2); solid_face(s, 1, 1, 3, 7, 5); solid_face(s, 2, 0, 1, 5, 4); solid_face(s, 3, 2, 6, 7, 3); solid_face(s, 4, 0, 2, 3, 1); solid_face(s, 5, 4, 5, 7, 6);
}
FUNCTION REAL solid_far(const Solid_* s)
{
    REAL most = 0;
    for (int i = 0; i < s->corners; i++) { REAL one = s->x[i][0] * s->x[i][0] + s->x[i][1] * s->x[i][1] + s->x[i][2] * s->x[i][2]; if (one > most) most = one; }
    return most;
}
typedef struct { REAL s[CORNERS]; short now[CORNERS], next[CORNERS], in[CORNERS], out[CORNERS]; int first, many; } Cutting;

FUNCTION int solid_between(const Solid_* s, Solid_* p, Cutting* c, int in, int out)
{
    for (int e = 0; e < c->many; e++) if (c->in[e] == in && c->out[e] == out) return c->first + e;
    if (p->corners == CORNERS) return -1;
    REAL t = c->s[in] / (c->s[in] - c->s[out]);
    for (int a = 0; a < 3; a++) p->x[p->corners][a] = s->x[in][a] + t * (s->x[out][a] - s->x[in][a]);
    c->in[c->many] = (short)in; c->out[c->many] = (short)out; c->many++;
    c->next[p->corners] = -1;
    return p->corners++;
}
// Solid::cut, from s into p; 0: nothing was cut off, and p is not it
FUNCTION int solid_cut(const Solid_* s, Solid_* p, Cutting* c, const REAL* n, REAL off, int what)
{
    int past = 0, left = 0, first = 0, ends = 0;
    for (int i = 0; i < s->corners; i++) { c->s[i] = n[0] * s->x[i][0] + n[1] * s->x[i][1] + n[2] * s->x[i][2] - off; past |= c->s[i] > 0; left |= c->s[i] < 0; }
    if (!past) return 0;
    p->corners = p->faces = 0;
    if (!left) return 1;
    for (int i = 0; i < s->corners; i++)
        if (c->s[i] <= 0) { c->now[i] = (short)first; for (int a = 0; a < 3; a++) p->x[first][a] = s->x[i][a]; first++; }
        else c->now[i] = -1;
    p->corners = c->first = first;
    c->many = 0;
    for (int f = 0; f < s->faces; f++)
    {
        int from = s->start[f], to = s->start[f + 1], begin = ends, opened = -1, closed = -1;
        for (int e = from; e < to; e++)
        {
            int i = s->turn[e], j = s->turn[e + 1 < to ? e + 1 : from], in = c->now[i] >= 0, in_next = c->now[j] >= 0;
            if (ends + 2 >= ENDS) { p->corners = p->faces = 0; return 1; }
            if (in) p->turn[ends++] = c->now[i];
            if (in == in_next) continue;
            int m = in ? solid_between(s, p, c, i, j) : solid_between(s, p, c, j, i);
            if (m < 0) { p->corners = p->faces = 0; return 1; }
            p->turn[ends++] = (short)m;
            if (in) opened = m;
            else if (opened >= 0) { c->next[m] = (short)opened; opened = -1; }
            else closed = m;
        }
        if (closed >= 0 && opened >= 0) c->next[closed] = (short)opened;
        if (ends - begin >= 3) { p->start[p->faces] = (short)begin; p->of[p->faces++] = s->of[f]; if (p->faces + 1 >= FACES) { p->corners = p->faces = 0; return 1; } }
        else ends = begin;
    }
    for (int e = first; e < p->corners; e++)
    {
        int begin = ends;
        for (int i = e; i >= first && c->next[i] >= 0 && ends < ENDS;) { p->turn[ends++] = (short)i; int to = c->next[i]; c->next[i] = -1; i = to; }
        if (ends - begin >= 3) { p->start[p->faces] = (short)begin; p->of[p->faces++] = what; if (p->faces + 1 >= FACES) { p->corners = p->faces = 0; return 1; } }
        else ends = begin;
    }
    p->start[p->faces] = (short)ends;
    if (p->faces < 4) p->corners = p->faces = 0;
    return 1;
}
FUNCTION void solid_out(const Solid_* s, int f, REAL* n)        // twice the area of a face, as the way out of it
{
    n[0] = n[1] = n[2] = 0;
    const REAL* o = s->x[s->turn[s->start[f]]];
    for (int e = s->start[f] + 1; e + 1 < s->start[f + 1]; e++)
    {
        const REAL *p = s->x[s->turn[e]], *q = s->x[s->turn[e + 1]];
        REAL a0 = p[0] - o[0], a1 = p[1] - o[1], a2 = p[2] - o[2], b0 = q[0] - o[0], b1 = q[1] - o[1], b2 = q[2] - o[2];
        n[0] += a1 * b2 - a2 * b1; n[1] += a2 * b0 - a0 * b2; n[2] += a0 * b1 - a1 * b0;
    }
}
FUNCTION REAL cubed(const REAL* o, const REAL* p, const REAL* q, int a, int b, int c) { return 2 * (o[a] * o[b] * o[c] + p[a] * p[b] * p[c] + q[a] * q[b] * q[c]); }
FUNCTION void solid_contents(const Solid_* s, REAL* w)          // Contents
{
    for (int i = 0; i < 20; i++) w[i] = 0;
    for (int f = 0; f < s->faces; f++)
    {
        const REAL* o = s->x[s->turn[s->start[f]]];
        for (int e = s->start[f] + 1; e + 1 < s->start[f + 1]; e++)
        {
            const REAL *p = s->x[s->turn[e]], *q = s->x[s->turn[e + 1]];
            REAL v = o[0] * (p[1] * q[2] - p[2] * q[1]) - o[1] * (p[0] * q[2] - p[2] * q[0]) + o[2] * (p[0] * q[1] - p[1] * q[0]);
            REAL X = o[0] + p[0] + q[0], Y = o[1] + p[1] + q[1], Z = o[2] + p[2] + q[2];
            REAL xx = o[0] * o[0] + p[0] * p[0] + q[0] * q[0], xy = o[0] * o[1] + p[0] * p[1] + q[0] * q[1], xz = o[0] * o[2] + p[0] * p[2] + q[0] * q[2];
            REAL yy = o[1] * o[1] + p[1] * p[1] + q[1] * q[1], yz = o[1] * o[2] + p[1] * p[2] + q[1] * q[2], zz = o[2] * o[2] + p[2] * p[2] + q[2] * q[2];
            w[0] += v; w[1] += v * X; w[2] += v * Y; w[3] += v * Z;
            w[4] += v * (X * X + xx); w[5] += v * (X * Y + xy); w[6] += v * (X * Z + xz); w[7] += v * (Y * Y + yy); w[8] += v * (Y * Z + yz); w[9] += v * (Z * Z + zz);
            w[10] += v * (X * X * X + 3 * X * xx + cubed(o, p, q, 0, 0, 0)); w[11] += v * (X * X * Y + 2 * X * xy + Y * xx + cubed(o, p, q, 0, 0, 1));
            w[12] += v * (X * X * Z + 2 * X * xz + Z * xx + cubed(o, p, q, 0, 0, 2)); w[13] += v * (X * Y * Y + 2 * Y * xy + X * yy + cubed(o, p, q, 0, 1, 1));
            w[14] += v * (X * Y * Z + X * yz + Y * xz + Z * xy + cubed(o, p, q, 0, 1, 2)); w[15] += v * (X * Z * Z + 2 * Z * xz + X * zz + cubed(o, p, q, 0, 2, 2));
            w[16] += v * (Y * Y * Y + 3 * Y * yy + cubed(o, p, q, 1, 1, 1)); w[17] += v * (Y * Y * Z + 2 * Y * yz + Z * yy + cubed(o, p, q, 1, 1, 2));
            w[18] += v * (Y * Z * Z + 2 * Z * yz + Y * zz + cubed(o, p, q, 1, 2, 2)); w[19] += v * (Z * Z * Z + 3 * Z * zz + cubed(o, p, q, 2, 2, 2));
        }
    }
    w[0] /= 6;
    for (int k = 1; k < 4; k++) w[k] /= 24;
    for (int k = 4; k < 10; k++) w[k] /= 120;
    for (int k = 10; k < 20; k++) w[k] /= 720;
}
FUNCTION int two_of(int a, int b) { int low = a < b ? a : b, high = a < b ? b : a; return 4 + (low == 0 ? high : low + high + 1); }       // of x_a x_b: 00 01 02 11 12 22
FUNCTION int three_of(int a, int b, int c)      // of x_a x_b x_c: 000 001 002 011 012 022 111 112 122 222
{
    int ones = (a == 1) + (b == 1) + (c == 1), twos = (a == 2) + (b == 2) + (c == 2), up = ones + twos;
    return 10 + up * (up + 1) / 2 + twos;
}

// what the numbers of a piece are: FLAT as in the plane with one more direction, then how it is laid: a corner x of its shape is at shift + x F from its middle
//  0 by, 1 density, 2 its slope [3], 5 the velocity [3], 8 B [9], 17 the heat within, 18 its slope [3], 21 how far it goes, 22 shift [3], 25 F [9]
FUNCTION void solid_laid(Solid_* s, GLOBAL const REAL* m, GLOBAL const int* what, GLOBAL const REAL* corners, GLOBAL const short* turns, const REAL* by)
{
    GLOBAL const REAL* c = corners + 3 * (long)what[0];
    GLOBAL const short* r = turns + what[2];
    s->corners = what[1]; s->faces = what[3];
    for (int i = 0; i < s->corners; i++)
        for (int b = 0; b < 3; b++) s->x[i][b] = by[b] + m[22 + b] + c[3 * i] * m[25 + b] + c[3 * i + 1] * m[28 + b] + c[3 * i + 2] * m[31 + b];
    int ends = 0;
    for (int f = 0; f < s->faces; f++)
    {
        int many = r[1];
        r += 2;
        s->of[f] = -1; s->start[f] = (short)ends;
        for (int e = 0; e < many; e++) s->turn[ends++] = *r++;
    }
    s->start[s->faces] = (short)ends;
}

KERNEL weigh_solid(long count, GLOBAL const int* what, GLOBAL REAL* tells, GLOBAL const REAL* corners, GLOBAL const short* turns)
{
    long q = AT;
    if (q >= count) return;
    Solid_ s;
    REAL none[3], w[20];
    none[0] = none[1] = none[2] = 0;
    GLOBAL REAL* m = tells + q * 34;
    solid_laid(&s, m, what + q * 4, corners, turns, none);
    solid_contents(&s, w);
    REAL whole = m[1] * w[0] + m[2] * w[1] + m[3] * w[2] + m[4] * w[3];
    m[0] = whole > 0 ? m[0] / whole : 0;
}

FUNCTION Solid_* part_solid(Solid_* one, Solid_* two, Cutting* room, REAL* farthest, long k, GLOBAL const int* order, GLOBAL const int* bins, GLOBAL const int* C, GLOBAL const REAL* X,
                            GLOBAL const REAL* lift, GLOBAL const REAL* leans, GLOBAL const int* P, GLOBAL const REAL* Q)
{
    Solid_ *p = one, *q = two;
    int along = P[0];
    REAL w[3];
    solid_box(p, Q[3]);
    for (int a = 0; a < 3; a++)
        for (int high = 0; high < 2 && P[1 + a] && p->corners; high++)
        {
            REAL sign = high ? 1 : -1;
            w[0] = w[1] = w[2] = 0;
            w[a] = sign;
            if (solid_cut(p, q, room, w, sign * (Q[14 + 3 * high + a] - C[k * 3 + a] * Q[0] - X[k * 3 + a]), -3)) { Solid_* t = p; p = q; q = t; }
        }
    REAL far = solid_far(p);
    for (int ring = 0; ring < 8 && p->corners; ring++)
    {
        for (int a = -ring; a <= ring; a++)
            for (int b = -ring; b <= ring; b++)
                for (int e = -ring; e <= ring; e += (a == ring || a == -ring || b == ring || b == -ring || ring == 0) ? 1 : 2 * ring)
                {
                    if (seen_twice(a, along) || seen_twice(b, along) || seen_twice(e, along)) continue;
                    long bin = ((long)bin_at(C[k * 3], a, along) * along + bin_at(C[k * 3 + 1], b, along)) * along + bin_at(C[k * 3 + 2], e, along);
                    for (int s = bins[bin]; s < bins[bin + 1]; s++)
                    {
                        int j = order[s];
                        if (j == k) continue;
                        REAL off = between(k, j, 3, w, C, X, lift, leans, P, Q);
                        if (off > 0 && off * off > far * (w[0] * w[0] + w[1] * w[1] + w[2] * w[2])) continue;
                        if (solid_cut(p, q, room, w, off, j)) { Solid_* t = p; p = q; q = t; far = solid_far(p); }
                    }
                }
        if (ring && ring * Q[0] > sqrt(far) + Q[2]) break;
    }
    *farthest = far;
    return p;
}

KERNEL parts_solid(long count, GLOBAL const int* order, GLOBAL const int* bins, GLOBAL const int* C, GLOBAL const REAL* X, GLOBAL const REAL* lift, GLOBAL const REAL* leans, GLOBAL const int* P,
                   GLOBAL const REAL* Q, GLOBAL int* few, GLOBAL int* who, GLOBAL REAL* plane, GLOBAL REAL* fars, GLOBAL REAL* areas)
{
    long k = AT;
    if (k >= count) return;
    Solid_ one, two;
    Cutting room;
    REAL w[3], far;
    Solid_* p = part_solid(&one, &two, &room, &far, k, order, bins, C, X, lift, leans, P, Q);
    REAL volume = 0;
    int found = 0;
    for (int f = 0; f < p->faces; f++)
    {
        REAL n[3];
        solid_out(p, f, n);
        const REAL* o = p->x[p->turn[p->start[f]]];
        volume += n[0] * o[0] + n[1] * o[1] + n[2] * o[2];
        int j = p->of[f], known = j < 0;
        for (int s = 0; s < found && !known; s++) known = who[k * SLOTS + s] == j;
        if (known) continue;
        if (found >= SLOTS) { found = SLOTS + 1; continue; }
        REAL off = between(k, j, 3, w, C, X, lift, leans, P, Q);
        who[k * SLOTS + found] = j;
        GLOBAL REAL* to = plane + (k * SLOTS + found) * 4;
        to[0] = w[0]; to[1] = w[1]; to[2] = w[2]; to[3] = off;
        found++;
    }
    areas[k] = volume / 6;
    fars[k] = sqrt(far);
    few[k] = found;
}

KERNEL deal_solid(long count, GLOBAL const int* bins, GLOBAL const int* where, GLOBAL const REAL* rest, GLOBAL const int* what, GLOBAL const REAL* tells, GLOBAL const REAL* corners, GLOBAL const int* C,
                  GLOBAL const REAL* X, GLOBAL const int* P, GLOBAL const REAL* Q, GLOBAL const int* few, GLOBAL const REAL* plane, GLOBAL const REAL* fars, GLOBAL REAL* got, GLOBAL REAL* edge,
                  GLOBAL const short* turns)
{
    long k = AT;
    if (k >= count) return;
    int along = P[0], sides = few[k];
    REAL all[29], over[SLOTS], e[SLOTS][5], far = fars[k];
    for (int v = 0; v < 29; v++) all[v] = 0;
    for (int s = 0; s < sides; s++)
    {
        over[s] = 0;
        for (int a = 0; a < 4; a++) e[s][a] = plane[(k * SLOTS + s) * 4 + a];
        e[s][4] = sqrt(e[s][0] * e[s][0] + e[s][1] * e[s][1] + e[s][2] * e[s][2]);
    }
    int ring = (int)((far + Q[4]) / Q[0]) + 1;
    if (ring > along / 2) ring = along / 2;
    Solid_ one, two;
    Cutting room;
    for (int a_ = -ring; a_ <= ring && sides; a_++)
        for (int b_ = -ring; b_ <= ring; b_++)
            for (int c_ = -ring; c_ <= ring; c_++)
            {
                if (seen_twice(a_, along) || seen_twice(b_, along) || seen_twice(c_, along)) continue;
                long bin = ((long)bin_at(C[k * 3], a_, along) * along + bin_at(C[k * 3 + 1], b_, along)) * along + bin_at(C[k * 3 + 2], c_, along);
                for (int at = bins[bin]; at < bins[bin + 1]; at++)
                {
                    GLOBAL const REAL* m = tells + (long)at * 34;
                    REAL r[3], wide = m[21], by = m[0], square = 0;
                    for (int a = 0; a < 3; a++) { r[a] = way_to(where[at * 3 + a] - C[k * 3 + a], rest[at * 3 + a] - X[k * 3 + a], a, P, Q); square += r[a] * r[a]; }
                    if (square > (far + wide) * (far + wide)) continue;
                    int out = 0;
                    for (int s = 0; s < sides && !out; s++) out = e[s][0] * r[0] + e[s][1] * r[1] + e[s][2] * r[2] - e[s][3] > e[s][4] * wide;
                    if (out) continue;
                    Solid_ *p = &one, *q = &two;
                    solid_laid(p, m, what + (long)at * 4, corners, turns, r);
                    for (int s = 0; s < sides && p->corners; s++)
                        if (e[s][0] * r[0] + e[s][1] * r[1] + e[s][2] * r[2] - e[s][3] > -e[s][4] * wide && solid_cut(p, q, &room, e[s], e[s][3], s)) { Solid_* t = p; p = q; q = t; }
                    if (!p->corners) continue;
                    for (int f = 0; f < p->faces; f++)
                    {
                        if (p->of[f] < 0) continue;
                        REAL n[3], dense = m[1];
                        int ends = p->start[f + 1] - p->start[f];
                        solid_out(p, f, n);
                        for (int a = 0; a < 3; a++)
                        {
                            REAL h = 0;
                            for (int c = p->start[f]; c < p->start[f + 1]; c++) h += p->x[p->turn[c]][a] / ends;
                            dense += m[2 + a] * (h - r[a]);
                        }
                        over[p->of[f]] += by * R(0.5) * sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) * dense;
                    }
                    // Flown's take()
                    REAL w[20], v[3], x1[3], x2[3][3], xv[3][3], o[29], c0 = m[1], within = m[17];
                    solid_contents(p, w);
                    for (int a = 0; a < 3; a++) v[a] = m[5 + a];
                    for (int a = 0; a < 3; a++)
                    {
                        c0 -= m[2 + a] * r[a]; within -= m[18 + a] * r[a];
                        for (int b = 0; b < 3; b++) v[b] -= r[a] * m[8 + a * 3 + b];
                    }
                    REAL M = c0 * w[0] + m[2] * w[1] + m[3] * w[2] + m[4] * w[3];
                    for (int a = 0; a < 3; a++)
                    {
                        x1[a] = c0 * w[1 + a];
                        for (int b = 0; b < 3; b++) x1[a] += m[2 + b] * w[two_of(a, b)];
                        for (int b = a; b < 3; b++)
                        {
                            REAL sum = c0 * w[two_of(a, b)];
                            for (int c = 0; c < 3; c++) sum += m[2 + c] * w[three_of(a, b, c)];
                            x2[a][b] = x2[b][a] = sum;
                        }
                    }
                    o[0] = M;
                    for (int a = 0; a < 3; a++) { o[1 + a] = x1[a]; o[4 + a] = v[a] * M + m[8 + a] * x1[0] + m[11 + a] * x1[1] + m[14 + a] * x1[2]; }
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++) { xv[a][b] = v[b] * x1[a] + m[8 + b] * x2[a][0] + m[11 + b] * x2[a][1] + m[14 + b] * x2[a][2]; o[13 + a * 3 + b] = xv[a][b]; }
                    int to = 0;
                    for (int a = 0; a < 3; a++)
                        for (int b = a; b < 3; b++) { o[7 + to] = x2[a][b]; o[22 + to] = v[a] * o[4 + b] + m[8 + a] * xv[0][b] + m[11 + a] * xv[1][b] + m[14 + a] * xv[2][b]; to++; }
                    o[28] = within * M + m[18] * x1[0] + m[19] * x1[1] + m[20] * x1[2];
                    for (int i = 0; i < 29; i++) all[i] += by * o[i];
                }
            }
    for (int i = 0; i < 29; i++) got[k * 29 + i] = all[i];
    for (int s = 0; s < sides; s++) edge[k * SLOTS + s] = over[s];
}
)";

namespace flowfield {

CellsCard::CellsCard(const std::string& device, bool single, int dimensions, int got, double side)
    : OnCard(device, single), d(dimensions), got(got), side(side), tolerance(single ? 2e-5 : 1e-9) {}

/* The bin of each, [each][d], and where in it. */
std::vector<std::int32_t> CellsCard::bin_in(const std::vector<Vector>& at, std::vector<double>& rest) const
{
    std::vector<std::int32_t> bin(at.size() * d);
    rest.resize(at.size() * d);
    for (std::size_t i = 0; i < at.size(); i++)
        for (int a = 0; a < d; a++)
        {
            const double x = ends[a] ? at[i][a] : at[i][a] - side * std::floor(at[i][a] / side);      // where the box ends, what is past it is not at the other end
            const int b = std::clamp(static_cast<int>(std::floor(x / side * along)), 0, along - 1);
            bin[i * d + a] = b, rest[i * d + a] = x - b * (side / along);
        }
    return bin;
}

void CellsCard::sites(const std::vector<Vector>& site, const std::vector<int>& order, const std::vector<long>& bins, int along_, const std::array<bool, 3>& ends_)
{
    along = along_, ends = ends_, cells = static_cast<long>(site.size());
    std::vector<double> rest;
    lay("C", bin_in(site, rest));
    put("X", rest.data(), static_cast<long>(rest.size()));
    lay("order", std::vector<std::int32_t>(order.begin(), order.end()));
    lay("bins", std::vector<std::int32_t>(bins.begin(), bins.end()));
    lay("P", std::vector<std::int32_t>{along, ends[0], ends[1], ends[2]});
}

void CellsCard::gas(const std::vector<Piece>& all, const std::vector<double>& corners, const std::vector<short>& round)
{
    std::vector<Vector> middle;
    std::vector<std::size_t> which;
    farthest = 0;
    for (std::size_t q = 0; q < all.size(); q++) if (all[q].there) which.push_back(q), middle.push_back(all[q].middle), farthest = std::max(farthest, all[q].far);
    std::vector<double> rest;
    const std::vector<std::int32_t> in = bin_in(middle, rest);
    long count = along;
    for (int a = 1; a < d; a++) count *= along;
    std::vector<std::int32_t> begins(count + 1, 0);
    std::vector<long> bin(which.size());
    for (std::size_t i = 0; i < which.size(); i++)
    {
        bin[i] = 0;
        for (int a = 0; a < d; a++) bin[i] = bin[i] * along + in[i * d + a];
        begins[bin[i] + 1]++;
    }
    std::partial_sum(begins.begin(), begins.end(), begins.begin());
    pieces = static_cast<long>(which.size());
    const int numbers = d == 2 ? FLAT : SOLID, of = d == 2 ? 2 : 4;
    std::vector<std::int32_t> next(begins.begin(), begins.end() - 1), where(which.size() * d), what(which.size() * of);
    std::vector<double> rests(which.size() * d), tells(which.size() * numbers);
    for (std::size_t i = 0; i < which.size(); i++)
    {
        const std::size_t to = next[bin[i]]++;
        const Piece& one = all[which[i]];
        for (int a = 0; a < d; a++) where[to * d + a] = in[i * d + a], rests[to * d + a] = rest[i * d + a];
        what[to * of] = one.from, what[to * of + 1] = one.count;
        if (d == 3) what[to * of + 2] = one.round, what[to * of + 3] = one.faces;
        std::copy(one.tells, one.tells + numbers, tells.begin() + to * numbers);
    }
    lay("begins", begins), lay("where", where), lay("what", what);
    put("rests", rests.data(), static_cast<long>(rests.size())), put("tells", tells.data(), static_cast<long>(tells.size())), put("corners", corners.data(), static_cast<long>(corners.size()));
    if (d == 3)
    {
        lay("turns", round);
        if (pieces) run("weigh_solid", pieces, {at("what"), at("tells"), at("corners"), at("turns")});
    }
    else bytes("turns", 8);
}

void CellsCard::divide(const std::vector<double>& lift, const std::vector<Vector>& leans, const std::array<double, 9>& metric, double reach, double wide, const double* low, const double* high)
{
    std::vector<double> lean(cells * d), Q = {side / along, side, reach, wide, farthest};
    for (long k = 0; k < cells; k++) for (int a = 0; a < d; a++) lean[k * d + a] = leans[k][a];
    Q.insert(Q.end(), metric.begin(), metric.end()), Q.insert(Q.end(), low, low + 3), Q.insert(Q.end(), high, high + 3);
    put("Q", Q.data(), static_cast<long>(Q.size())), put("lift", lift.data(), cells), put("leans", lean.data(), cells * d);
    bytes("few", cells * sizeof(std::int32_t)), bytes("who", cells * SLOTS * sizeof(std::int32_t)), room("plane", cells * SLOTS * 4), room("fars", cells), room("areas", cells);
    run(d == 2 ? "parts_flat" : "parts_solid", cells, {at("order"), at("bins"), at("C"), at("X"), at("lift"), at("leans"), at("P"), at("Q"), at("few"), at("who"), at("plane"), at("fars"), at("areas")});
    few.resize(cells), who.resize(cells * SLOTS), plane.resize(cells * SLOTS * 4), fars.resize(cells), areas.resize(cells);
    take("few", few.data(), cells), take("who", who.data(), cells * SLOTS), take("plane", plane.data(), cells * SLOTS * 4), take("fars", fars.data(), cells), take("areas", areas.data(), cells);
    for (const int one : few) if (one > SLOTS) throw std::runtime_error("a cell has too many beside it");
}

void CellsCard::deal(std::vector<double>& out, std::vector<double>& edge)
{
    room("got", cells * got), room("edge", cells * SLOTS);
    std::vector<m00nny::device::Argument> with = {at("begins"), at("where"), at("rests"), at("what"), at("tells"), at("corners"), at("C"), at("X"), at("P"), at("Q"), at("few"), at("plane"), at("fars"), at("got"), at("edge")};
    if (d == 3) with.push_back(at("turns"));
    run(d == 2 ? "deal_flat" : "deal_solid", cells, with);
    out.resize(cells * got), edge.resize(cells * SLOTS);
    take("got", out.data(), cells * got), take("edge", edge.data(), cells * SLOTS);
}

} // namespace flowfield
