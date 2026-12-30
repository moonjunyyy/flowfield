#ifndef FLOWFIELD_POLYGON_H
#define FLOWFIELD_POLYGON_H

#include <algorithm>
#include <cmath>

namespace flowfield {

/* A convex polygon, against the clock. of[i]: what the edge from corner i to the next is of. */
struct Polygon
{
    static constexpr int MOST = 28;
    int count = 0;
    double x[MOST], y[MOST];
    int of[MOST];

    void add(double px, double py, int what) { if (count < MOST) x[count] = px, y[count] = py, of[count++] = what; }
    static Polygon square(double half, int what)
    {
        Polygon p;
        p.add(-half, -half, what), p.add(half, -half, what), p.add(half, half, what), p.add(-half, half, what);
        return p;
    }
    /* What of it has a x + b y <= c is left; the new edge is of `what`. True: something was cut off. */
    bool cut(double a, double b, double c, int what)
    {
        double s[MOST];
        bool past = false, left = false;
        for (int i = 0; i < count; i++) s[i] = a * x[i] + b * y[i] - c, past |= s[i] > 0, left |= s[i] < 0;
        if (!past) return false;
        if (!left) { count = 0; return true; }
        Polygon p;
        for (int i = 0; i < count; i++)
        {
            const int j = i + 1 < count ? i + 1 : 0;
            if (s[i] <= 0) p.add(x[i], y[i], s[j] > 0 && s[i] == 0 ? what : of[i]);
            if ((s[i] < 0 && s[j] > 0) || (s[i] > 0 && s[j] < 0))
            {
                const double t = s[i] / (s[i] - s[j]);
                p.add(x[i] + t * (x[j] - x[i]), y[i] + t * (y[j] - y[i]), s[i] < 0 ? what : of[i]);
            }
        }
        *this = p;
        if (count < 3) count = 0;
        return true;
    }
    double area() const
    {
        double sum = 0;
        for (int i = 1; i + 1 < count; i++) sum += (x[i] - x[0]) * (y[i + 1] - y[0]) - (x[i + 1] - x[0]) * (y[i] - y[0]);
        return 0.5 * sum;
    }
    void middle(double& mx, double& my) const
    {
        double sum = 0, ax = 0, ay = 0;
        for (int i = 1; i + 1 < count; i++)
        {
            const double one = (x[i] - x[0]) * (y[i + 1] - y[0]) - (x[i + 1] - x[0]) * (y[i] - y[0]);
            sum += one, ax += one * (x[i] + x[i + 1] - 2 * x[0]) / 3, ay += one * (y[i] + y[i + 1] - 2 * y[0]) / 3;
        }
        if (sum > 0) { mx = x[0] + ax / sum, my = y[0] + ay / sum; return; }
        mx = my = 0;
        for (int i = 0; i < count; i++) mx += x[i] / count, my += y[i] / count;
    }
};

/* The integrals over a polygon of the products of x and y up to the third, from the corners alone. */
struct Integrals
{
    double one = 0, x = 0, y = 0, xx = 0, xy = 0, yy = 0, xxx = 0, xxy = 0, xyy = 0, yyy = 0;

    Integrals() = default;
    explicit Integrals(const Polygon& p) { add(p); }
    void add(const Polygon& p)
    {
        Integrals i;
        i.sum(p);
        one += i.one, x += i.x, y += i.y, xx += i.xx, xy += i.xy, yy += i.yy, xxx += i.xxx, xxy += i.xxy, xyy += i.xyy, yyy += i.yyy;
    }

private:
    void sum(const Polygon& p)
    {
        for (int i = 0; i < p.count; i++)
        {
            const int j = i + 1 < p.count ? i + 1 : 0;
            const double a = p.x[i], b = p.y[i], c = p.x[j], e = p.y[j], w = a * e - c * b;
            const double aa = a * a, ac = a * c, cc = c * c, bb = b * b, be = b * e, ee = e * e;
            one += w, x += w * (a + c), y += w * (b + e);
            xx += w * (aa + ac + cc), yy += w * (bb + be + ee), xy += w * (2 * a * b + a * e + c * b + 2 * c * e);
            xxx += w * (a + c) * (aa + cc), yyy += w * (b + e) * (bb + ee);
            xxy += w * (aa * (3 * b + e) + 2 * ac * (b + e) + cc * (b + 3 * e)), xyy += w * (bb * (3 * a + c) + 2 * be * (a + c) + ee * (a + 3 * c));
        }
        one /= 2, x /= 6, y /= 6, xx /= 12, yy /= 12, xy /= 24, xxx /= 20, yyy /= 20, xxy /= 60, xyy /= 60;
    }
};

} // namespace flowfield
#endif // FLOWFIELD_POLYGON_H
