#ifndef FLOWFIELD_SOLID_H
#define FLOWFIELD_SOLID_H

#include <algorithm>
#include <cmath>
#include <vector>

namespace flowfield {

/* A convex body with flat faces: its corners, and round each face, against the clock from outside, which of them. of: what a face is of. Every edge is of two faces, the one way
in one of them and the other way in the other, whatever the rounding: so it stays closed, and what lies in its pieces is what lay in it. */
struct Solid
{
    static constexpr int CORNERS = 112, FACES = 56, ENDS = 480;
    int corners = 0, faces = 0;
    double x[CORNERS][3];
    short start[FACES + 1];
    short round[ENDS];
    int of[FACES];

    static Solid box(const double* low, const double* high, int what)
    {
        static const short all[6][4] = {{0, 4, 6, 2}, {1, 3, 7, 5}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 2, 3, 1}, {4, 5, 7, 6}};
        Solid s;
        s.corners = 8, s.faces = 6;
        for (int i = 0; i < 8; i++) for (int a = 0; a < 3; a++) s.x[i][a] = i >> a & 1 ? high[a] : low[a];
        for (int f = 0; f < 6; f++) { s.start[f] = static_cast<short>(4 * f), s.of[f] = what; std::copy(all[f], all[f] + 4, s.round + 4 * f); }
        s.start[6] = 24;
        return s;
    }
    void move(const double* by) { for (int i = 0; i < corners; i++) for (int a = 0; a < 3; a++) x[i][a] += by[a]; }
    double farthest() const { double most = 0; for (int i = 0; i < corners; i++) most = std::max(most, x[i][0] * x[i][0] + x[i][1] * x[i][1] + x[i][2] * x[i][2]); return most; }
    void middle(double* m) const { m[0] = m[1] = m[2] = 0; for (int i = 0; i < corners; i++) for (int a = 0; a < 3; a++) m[a] += x[i][a] / corners; }

    /* What of it has n.x <= c is left; the new face is of `what`. True: something was cut off. */
    bool cut(const double* n, double c, int what)
    {
        double s[CORNERS];
        bool past = false, left = false;
        for (int i = 0; i < corners; i++) s[i] = n[0] * x[i][0] + n[1] * x[i][1] + n[2] * x[i][2] - c;
        for (int i = 0; i < corners; i++) past |= s[i] > 0, left |= s[i] < 0;
        if (!past) return false;
        if (!left) { corners = faces = 0; return true; }
        Solid p;
        short now[CORNERS], next[CORNERS];
        int first = 0;
        for (int i = 0; i < corners; i++) if (s[i] <= 0) { now[i] = static_cast<short>(first); for (int a = 0; a < 3; a++) p.x[first][a] = x[i][a]; first++; } else now[i] = -1;
        p.corners = first;
        struct Made { short in, out, at; } made[CORNERS];
        int many = 0, ends = 0;
        const auto between = [&](short in, short out) -> short
        {
            for (int e = 0; e < many; e++) if (made[e].in == in && made[e].out == out) return made[e].at;
            if (p.corners == CORNERS) return -1;
            const double t = s[in] / (s[in] - s[out]);
            for (int a = 0; a < 3; a++) p.x[p.corners][a] = x[in][a] + t * (x[out][a] - x[in][a]);
            made[many++] = {in, out, static_cast<short>(p.corners)};
            next[p.corners] = -1;
            return static_cast<short>(p.corners++);
        };
        for (int f = 0; f < faces; f++)
        {
            const int from = start[f], to = start[f + 1], begin = ends;
            int opened = -1, closed_first = -1;
            for (int e = from; e < to; e++)
            {
                const short i = round[e], j = round[e + 1 < to ? e + 1 : from];
                const bool in = now[i] >= 0, in_next = now[j] >= 0;
                if (ends + 2 >= ENDS) return broken();
                if (in) p.round[ends++] = now[i];
                if (in == in_next) continue;
                const short m = in ? between(i, j) : between(j, i);
                if (m < 0) return broken();
                p.round[ends++] = m;
                if (in) opened = m;             // out here, and in again at the next: that edge is the new face's, the other way round
                else if (opened >= 0) next[m] = static_cast<short>(opened), opened = -1;
                else closed_first = m;
            }
            if (closed_first >= 0 && opened >= 0) next[closed_first] = static_cast<short>(opened);
            if (ends - begin >= 3) { p.start[p.faces] = static_cast<short>(begin), p.of[p.faces++] = of[f]; if (p.faces + 1 >= FACES) return broken(); }
            else ends = begin;
        }
        for (int e = first; e < p.corners; e++)
        {
            const int begin = ends;
            for (int i = e; i >= first && next[i] >= 0 && ends < ENDS;) { p.round[ends++] = static_cast<short>(i); const short to = next[i]; next[i] = -1, i = to; }
            if (ends - begin >= 3) { p.start[p.faces] = static_cast<short>(begin), p.of[p.faces++] = what; if (p.faces + 1 >= FACES) return broken(); }
            else ends = begin;
        }
        p.start[p.faces] = static_cast<short>(ends);
        if (p.faces < 4) p.corners = p.faces = 0;
        corners = p.corners, faces = p.faces;
        for (int i = 0; i < corners; i++) for (int a = 0; a < 3; a++) x[i][a] = p.x[i][a];
        std::copy(p.start, p.start + faces + 1, start), std::copy(p.of, p.of + faces, of), std::copy(p.round, p.round + ends, round);
        return true;
    }
    /* Twice the area of a face, as the way out of it. */
    void out(int f, double* n) const
    {
        n[0] = n[1] = n[2] = 0;
        const double* o = x[round[start[f]]];
        for (int e = start[f] + 1; e + 1 < start[f + 1]; e++)
        {
            const double *p = x[round[e]], *q = x[round[e + 1]], a[3] = {p[0] - o[0], p[1] - o[1], p[2] - o[2]}, b[3] = {q[0] - o[0], q[1] - o[1], q[2] - o[2]};
            n[0] += a[1] * b[2] - a[2] * b[1], n[1] += a[2] * b[0] - a[0] * b[2], n[2] += a[0] * b[1] - a[1] * b[0];
        }
    }
    double area(int f) const { double n[3]; out(f, n); return 0.5 * std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]); }
    double volume() const
    {
        double sum = 0;
        for (int f = 0; f < faces; f++) { double n[3]; out(f, n); const double* o = x[round[start[f]]]; sum += n[0] * o[0] + n[1] * o[1] + n[2] * o[2]; }
        return sum / 6;
    }

private:
    bool broken() { corners = faces = 0; return true; }        // it has more corners than anything that comes here should have
};

/* The integrals over a body of 1, x_a, x_a x_b and x_a x_b x_c, from its corners alone: over the pyramids from the origin to its faces. */
struct Contents
{
    static constexpr int TWO[3][3] = {{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};
    static constexpr int THREE[3][3][3] = {{{10, 11, 12}, {11, 13, 14}, {12, 14, 15}}, {{11, 13, 14}, {13, 16, 17}, {14, 17, 18}}, {{12, 14, 15}, {14, 17, 18}, {15, 18, 19}}};
    double m[20] = {};

    Contents() = default;
    explicit Contents(const Solid& s) { add(s); }
    double one() const { return m[0]; }
    double x(int a) const { return m[1 + a]; }
    double xx(int a, int b) const { return m[TWO[a][b]]; }
    double xxx(int a, int b, int c) const { return m[THREE[a][b][c]]; }
    void add(const Solid& s)
    {
        double w[20] = {};
        for (int f = 0; f < s.faces; f++)
        {
            const double* const o = s.x[s.round[s.start[f]]];
            for (int e = s.start[f] + 1; e + 1 < s.start[f + 1]; e++)
            {
                const double *const p = s.x[s.round[e]], *const q = s.x[s.round[e + 1]];
                const double v = o[0] * (p[1] * q[2] - p[2] * q[1]) - o[1] * (p[0] * q[2] - p[2] * q[0]) + o[2] * (p[0] * q[1] - p[1] * q[0]);
                const double X = o[0] + p[0] + q[0], Y = o[1] + p[1] + q[1], Z = o[2] + p[2] + q[2];
                const double xx = o[0] * o[0] + p[0] * p[0] + q[0] * q[0], xy = o[0] * o[1] + p[0] * p[1] + q[0] * q[1], xz = o[0] * o[2] + p[0] * p[2] + q[0] * q[2];
                const double yy = o[1] * o[1] + p[1] * p[1] + q[1] * q[1], yz = o[1] * o[2] + p[1] * p[2] + q[1] * q[2], zz = o[2] * o[2] + p[2] * p[2] + q[2] * q[2];
                w[0] += v, w[1] += v * X, w[2] += v * Y, w[3] += v * Z;
                w[4] += v * (X * X + xx), w[5] += v * (X * Y + xy), w[6] += v * (X * Z + xz), w[7] += v * (Y * Y + yy), w[8] += v * (Y * Z + yz), w[9] += v * (Z * Z + zz);
                const auto three = [&](int a, int b, int c) { return o[a] * o[b] * o[c] + p[a] * p[b] * p[c] + q[a] * q[b] * q[c]; };
                w[10] += v * (X * X * X + 3 * X * xx + 2 * three(0, 0, 0)), w[11] += v * (X * X * Y + 2 * X * xy + Y * xx + 2 * three(0, 0, 1));
                w[12] += v * (X * X * Z + 2 * X * xz + Z * xx + 2 * three(0, 0, 2)), w[13] += v * (X * Y * Y + 2 * Y * xy + X * yy + 2 * three(0, 1, 1));
                w[14] += v * (X * Y * Z + X * yz + Y * xz + Z * xy + 2 * three(0, 1, 2)), w[15] += v * (X * Z * Z + 2 * Z * xz + X * zz + 2 * three(0, 2, 2));
                w[16] += v * (Y * Y * Y + 3 * Y * yy + 2 * three(1, 1, 1)), w[17] += v * (Y * Y * Z + 2 * Y * yz + Z * yy + 2 * three(1, 1, 2));
                w[18] += v * (Y * Z * Z + 2 * Z * yz + Y * zz + 2 * three(1, 2, 2)), w[19] += v * (Z * Z * Z + 3 * Z * zz + 2 * three(2, 2, 2));
            }
        }
        m[0] += w[0] / 6;
        for (int k = 1; k < 4; k++) m[k] += w[k] / 24;
        for (int k = 4; k < 10; k++) m[k] += w[k] / 120;
        for (int k = 10; k < 20; k++) m[k] += w[k] / 720;
    }
};

/* Bodies laid by, as short as they are. */
struct Shape { int pool = 0, corners = 0, faces = 0; long x = 0, round = 0; };
struct Pool
{
    std::vector<double> x;
    std::vector<short> round;                   // of each face: what it is of, how many, and which corners

    void clear() { x.clear(), round.clear(); }
    Shape put(const Solid& s, int which)
    {
        const Shape at{which, s.corners, s.faces, static_cast<long>(x.size()), static_cast<long>(round.size())};
        x.insert(x.end(), s.x[0], s.x[0] + 3 * s.corners);
        for (int f = 0; f < s.faces; f++)
        {
            round.push_back(static_cast<short>(s.of[f])), round.push_back(static_cast<short>(s.start[f + 1] - s.start[f]));
            round.insert(round.end(), s.round + s.start[f], s.round + s.start[f + 1]);
        }
        return at;
    }
    void get(const Shape& at, Solid& s) const
    {
        s.corners = at.corners, s.faces = at.faces;
        std::copy(x.begin() + at.x, x.begin() + at.x + 3 * at.corners, s.x[0]);
        const short* r = round.data() + at.round;
        int ends = 0;
        for (int f = 0; f < at.faces; f++)
        {
            s.of[f] = *r++, s.start[f] = static_cast<short>(ends);
            const int many = *r++;
            for (int e = 0; e < many; e++) s.round[ends++] = *r++;
        }
        s.start[at.faces] = static_cast<short>(ends);
    }
};

} // namespace flowfield
#endif // FLOWFIELD_SOLID_H
