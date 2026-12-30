// Members of Cells::Parts: in the plane, the parts that the cells have of it, exactly.

/* The part of a cell is where |x - y_k|^2 - w_k is less than of any other: a polygon. The w that give every part its amount are the ones by which the
parts lie closest about their middles: of all ways to deal out what is there in equal amounts, that one loses the least of where it is. */
struct Beside { int which; double x, y, long_, off; };      // another part, the way to its middle r; how long the edge between is; it is where x r.x + y r.y = off
static constexpr int MOST_BESIDE = 32;
std::vector<Vector> site;                       // the middles of the parts
std::vector<double> lift;                       // w
std::vector<Polygon> part;                      // about them, and before what is solid; the edges are of Beside, or below 0
std::vector<std::vector<Polygon>> more;         // of those that lie round a corner, the other pieces
std::vector<Beside> beside;                     // [cells][MOST_BESIDE]
std::vector<int> besides;
std::vector<std::vector<double>> edges;
int turned = 0, rounds = 0;
bool stale = true;                              // `part` is not of `site` and `lift`

/* A side of the box that is open, all of it or so much: beyond it the same goes on without end, steady: v, heat, density. same: as much comes in there as goes out of the box,
in place of what that density sends. */
struct Door { double from, to, v[2], heat, rho; bool same; };
struct Side { bool open = false; double at = 0; std::vector<Door> doors; };
std::array<std::array<Side, 2>, 2> sides;       // [axis][low, high]
double apart(int a, double x) const { return ends[a] ? x : nearest(x); }
void inside(Vector& x) const
{
    for (int a = 0; a < 2; a++)
        if (!ends[a]) x[a] = wrapped(x[a]);
        else x[a] = std::clamp(x[a], sides[a][0].open ? sides[a][0].at + 1e-6 * even : 1e-9, (sides[a][1].open ? sides[a][1].at : SIDE) - 1e-6 * even);
}
/* What of p, about `from`, is in the box. */
bool crop(Polygon& p, const Vector& from) const
{
    bool cut = false;
    for (int a = 0; a < 2; a++)
        for (int high = 0; high < 2 && ends[a]; high++)
        {
            const double at_ = sides[a][high].open ? sides[a][high].at : high ? SIDE : 0.0, sign = high ? 1 : -1;
            cut |= p.cut(a == 0 ? sign : 0, a == 1 ? sign : 0, sign * (at_ - from[a]), -3);
        }
    return cut;
}

struct Moved                                    // a polygon of the gas under way, about `from`; it is so much of the amount of a cell
{
    Polygon at;
    Vector from;
    double amount;
    double g0 = 1, g[2];                        // density: as g0 + r.g
    double v[2], B[4];                          // velocity: v_b + r_a B_ab
    double stream[2], K[4];                     // the same without what is heat in it
    double extra, within, slope[2];             // heat besides; that within a molecule: within + r.slope
};

/* What is solid, as tiles of half a side: each is empty, full, or cut by a line between where its edges are met, so every piece of the fluid that is cut by it is cut by
the same lines. `ground`: how deep the corners of the tiles are, as the body is told of. */
static constexpr int TILES = 2;                 // for a side of a cell
std::vector<std::vector<double>> ground;        // [bodies][n * TILES]^2
void lay_ground()
{
    const int many = n * TILES;
    ground.assign(bodies.size(), {});
    for (std::size_t b = 0; b < bodies.size(); b++)
    {
        ground[b].resize(static_cast<long>(many) * many);
        each(static_cast<long>(many) * many, [&](long q)
        {
            double sum = 0;
            about({(q / many) * even / TILES, (q % many) * even / TILES, 0}, n * fine, [&](long at_, double w) { sum += w * bodies[b].depth[at_]; });
            ground[b][q] = std::abs(sum) < 1e-4 ? 1e-4 : sum;       // no corner is on the line
        });
    }
}

/* Tells of p, about `from`, what lies outside of what is solid, in pieces, and what does not. */
template <typename F, typename G>
void carve(const Polygon& p, const Vector& from, F&& free, G&& solid) const
{
    constexpr int MANY = 64;
    Polygon list[MANY];
    int count = 1;
    list[0] = p;
    double far = 0;
    for (int i = 0; i < p.count; i++) far = std::max(far, std::hypot(p.x[i], p.y[i]));
    for (std::size_t body = 0; body < bodies.size() && count; body++)
    {
        const Body& b = bodies[body];
        if (deep(b, from) < -std::min(far / even + 1.0, DEEP - 1.0)) continue;
        const bool lies = b.angle == 0 && b.now == b.about;     // where the box ends, it does not go on with what is at the other end
        // as the body lies
        const double c = std::cos(b.angle), s = std::sin(b.angle), x0 = lies && ends[0] ? from[0] - b.now[0] : nearest(from[0] - b.now[0]), y0 = lies && ends[1] ? from[1] - b.now[1] : nearest(from[1] - b.now[1]);
        const bool turns = b.angle != 0;
        const double mx = b.about[0] + c * x0 + s * y0, my = b.about[1] + c * y0 - s * x0;      // `from` there
        const auto turned_ = [&](Polygon& q, double sine) { if (turns) for (int i = 0; i < q.count; i++) { const double x = q.x[i], y = q.y[i]; q.x[i] = c * x + sine * y, q.y[i] = c * y - sine * x; } };
        double low[2] = {1e300, 1e300}, high[2] = {-1e300, -1e300};
        for (int e = 0; e < count; e++)
        {
            turned_(list[e], s);
            for (int i = 0; i < list[e].count; i++) low[0] = std::min(low[0], list[e].x[i]), low[1] = std::min(low[1], list[e].y[i]), high[0] = std::max(high[0], list[e].x[i]), high[1] = std::max(high[1], list[e].y[i]);
        }
        const double tile = even / TILES;
        const int many = n * TILES;
        const auto of = [&](int a, int i) { return lies && ends[a] ? std::clamp(i, 0, many - 1) : (i % many + many) % many; };
        const auto deep_at = [&](int i, int j) { return ground[body][static_cast<long>(of(0, i)) * many + of(1, j)]; };
        for (int i = static_cast<int>(std::floor((mx + low[0]) / tile)); i * tile < mx + high[0]; i++)
            for (int j = static_cast<int>(std::floor((my + low[1]) / tile)); j * tile < my + high[1]; j++)
            {
                const double d_[4] = {deep_at(i, j), deep_at(i + 1, j), deep_at(i + 1, j + 1), deep_at(i, j + 1)};
                if (!(d_[0] > 0 || d_[1] > 0 || d_[2] > 0 || d_[3] > 0)) continue;
                // the solid of the tile, against the clock; of: 1 where an edge is the face of the solid
                const double cx[4] = {i * tile - mx, (i + 1) * tile - mx, (i + 1) * tile - mx, i * tile - mx}, cy[4] = {j * tile - my, j * tile - my, (j + 1) * tile - my, (j + 1) * tile - my};
                Polygon t;
                for (int e = 0; e < 4; e++)
                {
                    const int f = (e + 1) % 4;
                    if (d_[e] > 0) t.add(cx[e], cy[e], 0);
                    if ((d_[e] > 0) != (d_[f] > 0))
                    {
                        // from the same end for both tiles that have the edge
                        const bool turn_ = e >= 2;
                        const int g = turn_ ? f : e, h = turn_ ? e : f;
                        const double part_ = d_[g] / (d_[g] - d_[h]);
                        t.add(cx[g] + part_ * (cx[h] - cx[g]), cy[g] + part_ * (cy[h] - cy[g]), d_[e] > 0 ? 1 : 0);
                    }
                }
                Polygon next[MANY];
                int left = 0;
                for (int e = 0; e < count; e++)
                {
                    Polygon in = list[e];
                    const auto edge = [&](int k, double& a, double& b_, double& off) { const int l = (k + 1) % t.count; a = t.y[l] - t.y[k], b_ = t.x[k] - t.x[l], off = a * t.x[k] + b_ * t.y[k]; };
                    for (int k = 0; k < t.count && in.count; k++) { double a, b_, off; edge(k, a, b_, off); in.cut(a, b_, off, -2); }
                    if (!in.count || !(in.area() > 1e-13 * even * even)) { if (left < MANY) next[left++] = list[e]; continue; }
                    Polygon rest = list[e];
                    for (const int face : {1, 0})
                        for (int k = 0; k < t.count && rest.count; k++)
                        {
                            if (t.of[k] != face) continue;
                            double a, b_, off;
                            edge(k, a, b_, off);
                            Polygon outside = rest;
                            if (!rest.cut(a, b_, off, -2)) continue;
                            outside.cut(-a, -b_, -off, -2);
                            if (outside.count && outside.area() > 1e-13 * even * even && left < MANY) next[left++] = outside;
                        }
                    turned_(in, -s);
                    solid(in, body);
                }
                count = left;
                std::copy(next, next + left, list);
                if (!count) return;
            }
        for (int e = 0; e < count; e++) turned_(list[e], -s);
    }
    for (int e = 0; e < count; e++) free(list[e]);
}

/* Who is beside whom, about `site` with `lift`, as if nothing solid were there; exact: the parts too, which are what of it is before what is solid. */
void divide(bool exact)
{
    constexpr int MANY = 400;
    const double box = std::min(7 * even, 0.499 * SIDE);
    besides.resize(N), beside.resize(N * MOST_BESIDE);
    if (exact) part.resize(N), more.resize(N);
    sort(site, 1.25 * even);
    const double high = *std::max_element(lift.begin(), lift.end()), bin_wide = SIDE / along;
    std::vector<char> lost(crew.size, 0);
    each(N, [&](long k, int thread)
    {
        struct One { double nearness; int which; double x, y; };
        One some[MANY];
        Polygon p = Polygon::square(box, -1);
        int c[2], names[MANY], known = 0;
        double nx[MANY], ny[MANY], no[MANY];
        for (int a = 0; a < 2; a++) c[a] = std::min(static_cast<int>(wrapped(site[k][a]) / SIDE * along), along - 1);
        const auto round = [&](int e) { return (e % along + along) % along; };
        for (int ring = 0; ring < 9 && p.count; ring++)
        {
            int count = 0;
            for (int a = -ring; a <= ring; a++)
                for (int b = -ring; b <= ring; b += std::abs(a) == ring || ring == 0 ? 1 : 2 * ring)
                {
                    if (2 * a > along || 2 * a <= -along || 2 * b > along || 2 * b <= -along) continue;     // each bin once
                    const long bin = static_cast<long>(round(c[0] + a)) * along + round(c[1] + b);
                    for (long s = bins[bin]; s < bins[bin + 1] && count < MANY; s++)
                    {
                        const int j = order[s];
                        if (j == k) continue;
                        const double x = apart(0, site[j][0] - site[k][0]), y = apart(1, site[j][1] - site[k][1]);
                        some[count++] = {x * x + y * y - lift[j], j, x, y};
                    }
                }
            std::sort(some, some + count, [](const One& a, const One& b) { return a.nearness < b.nearness; });
            for (int e = 0; e < count && p.count && known < MANY; e++)
            {
                const One& o = some[e];
                const double off = 0.5 * (o.nearness + lift[k]);
                if (p.cut(o.x, o.y, off, known)) names[known] = o.which, nx[known] = o.x, ny[known] = o.y, no[known] = off, known++;
            }
            double far = 0;
            for (int i = 0; i < p.count; i++) far = std::max(far, p.x[i] * p.x[i] + p.y[i] * p.y[i]);
            if (ring && ring * bin_wide > std::sqrt(far) + std::sqrt(std::max(far + high - lift[k], 0.0))) break;
        }
        int few = 0, slot[MANY];
        std::fill(slot, slot + known, -1);
        Beside* mine = beside.data() + k * MOST_BESIDE;
        for (int i = 0; i < p.count; i++)
            if (p.of[i] >= 0 && slot[p.of[i]] < 0)
            {
                if (few == MOST_BESIDE) { lost[thread] = 1; break; }
                const int e = p.of[i];
                mine[few] = {names[e], nx[e], ny[e], 0, no[e]}, slot[e] = few++;
            }
        besides[k] = p.count ? few : 0;
        if (!exact) return;
        for (int i = 0; i < p.count; i++) if (p.of[i] >= 0) p.of[i] = slot[p.of[i]];
        part[k].count = 0, more[k].clear();
        double area = 0;
        crop(p, site[k]);
        if (p.count) carve(p, site[k], [&](const Polygon& q)
        {
            const double one = q.area();
            if (!(one > 1e-9 * even * even)) return;
            area += one;
            for (int i = 0; i < q.count; i++)
            {
                if (q.of[i] < 0) continue;
                const int j = i + 1 < q.count ? i + 1 : 0;
                mine[q.of[i]].long_ += std::hypot(q.x[j] - q.x[i], q.y[j] - q.y[i]);
            }
            if (!part[k].count) part[k] = q;
            else more[k].push_back(q);
        }, [](auto&&...) {});
        room[k] = std::max(area, 1e-2 * even * even);
    });
    if (std::find(lost.begin(), lost.end(), 1) != lost.end()) throw std::runtime_error("a cell has too many beside it");
}

static constexpr int GOT = 16;                  // of a part: how much; r; v; r r; r v; v v; the heat within
static constexpr double EXACTLY = 1e-5;         // to what part of its amount a part is given it

/* The integrals of what is told of m over p, a piece of it that is moved by (sx, sy). */
static void take(const Moved& m, const Polygon& p, double sx, double sy, double* o)
{
    const Integrals i(p);
    const double c0 = m.g0 - m.g[0] * sx - m.g[1] * sy, gx = m.g[0], gy = m.g[1];
    const double M = c0 * i.one + gx * i.x + gy * i.y, X = c0 * i.x + gx * i.xx + gy * i.xy, Y = c0 * i.y + gx * i.xy + gy * i.yy;
    const double XX = c0 * i.xx + gx * i.xxx + gy * i.xxy, XY = c0 * i.xy + gx * i.xxy + gy * i.xyy, YY = c0 * i.yy + gx * i.xyy + gy * i.yyy;
    const double v0 = m.v[0] - sx * m.B[0] - sy * m.B[2], v1 = m.v[1] - sx * m.B[1] - sy * m.B[3];
    o[0] = M, o[1] = X, o[2] = Y;
    o[3] = v0 * M + m.B[0] * X + m.B[2] * Y, o[4] = v1 * M + m.B[1] * X + m.B[3] * Y;
    o[5] = XX, o[6] = XY, o[7] = YY;
    o[8] = v0 * X + m.B[0] * XX + m.B[2] * XY, o[9] = v1 * X + m.B[1] * XX + m.B[3] * XY;
    o[10] = v0 * Y + m.B[0] * XY + m.B[2] * YY, o[11] = v1 * Y + m.B[1] * XY + m.B[3] * YY;
    o[12] = v0 * o[3] + m.B[0] * o[8] + m.B[2] * o[10] + m.extra * M;
    o[13] = v0 * o[4] + m.B[0] * o[9] + m.B[2] * o[11];
    o[14] = v1 * o[4] + m.B[1] * o[9] + m.B[3] * o[11] + m.extra * M;
    o[15] = (m.within - m.slope[0] * sx - m.slope[1] * sy) * M + m.slope[0] * X + m.slope[1] * Y;
}

/* What there is, `gas`, dealt out as `site` and `lift` have it. got: of each part, about its site; edge: how much lies along each of its edges, for a length across. */
void deal(const std::vector<Moved>& gas, std::vector<double>& got, std::vector<double>& edge)
{
    got.resize(N * GOT), edge.resize(N * MOST_BESIDE);
    edges.resize(crew.size);
    runs(static_cast<long>(gas.size()), [&](long from, long to, int thread)
    {
        std::vector<double>&mine = sums[thread], &mine_edge = edges[thread];
        mine.assign(N * GOT, 0.0), mine_edge.assign(N * MOST_BESIDE, 0.0);
        constexpr int MANY = 48;
        int seen_[MANY], k = 0;
        Polygon cuts[MANY];
        double shift[MANY][2], parts_[MANY][GOT];
        for (long q = from; q < to; q++)
        {
            const Moved& m = gas[q];
            if (!m.at.count || !(m.amount > 0)) continue;
            double mx, my;
            m.at.middle(mx, my);
            const Vector here = {m.from[0] + mx, m.from[1] + my, 0};
            double best = 1e300;
            const auto look = [&](int j) { const double x = apart(0, site[j][0] - here[0]), y = apart(1, site[j][1] - here[1]), one = x * x + y * y - lift[j]; if (one < best && besides[j]) best = one, k = j; };
            round_about(here, look);
            if (best == 1e300) for (long j = 0; j < N; j++) look(static_cast<int>(j));
            for (int walk = 0; walk < 100000; walk++)       // from one to one that is nearer
            {
                const double x = apart(0, here[0] - site[k][0]), y = apart(1, here[1] - site[k][1]);
                const Beside* b = beside.data() + static_cast<long>(k) * MOST_BESIDE;
                int next = -1;
                double past = 1e-13;
                for (int s = 0; s < besides[k]; s++) { const double one = b[s].x * x + b[s].y * y - b[s].off; if (one > past) past = one, next = b[s].which; }
                if (next < 0) break;
                k = next;
            }
            int many = 0;
            seen_[many++] = k;
            double whole = 0;
            for (int e = 0; e < many; e++)
            {
                const int one = seen_[e];
                shift[e][0] = apart(0, m.from[0] - site[one][0]), shift[e][1] = apart(1, m.from[1] - site[one][1]);
                Polygon& p = cuts[e];
                p.count = m.at.count;
                for (int i = 0; i < p.count; i++) p.x[i] = m.at.x[i] + shift[e][0], p.y[i] = m.at.y[i] + shift[e][1], p.of[i] = -1;
                const Beside* b = beside.data() + static_cast<long>(one) * MOST_BESIDE;
                for (int s = 0; s < besides[one] && p.count; s++) p.cut(b[s].x, b[s].y, b[s].off, s);
                if (!p.count) continue;
                for (int i = 0; i < p.count; i++)
                {
                    if (p.of[i] < 0) continue;
                    const int next = b[p.of[i]].which;
                    bool known = false;
                    for (int s = 0; s < many; s++) known |= seen_[s] == next;
                    if (!known && many < MANY) seen_[many++] = next;
                }
                take(m, p, shift[e][0], shift[e][1], parts_[e]);
                whole += parts_[e][0];
            }
            if (!(whole > 0)) continue;         // it is a line, of nothing
            const double by = m.amount / whole;
            for (int e = 0; e < many; e++)
            {
                const Polygon& p = cuts[e];
                if (!p.count) continue;
                double* const o = mine.data() + static_cast<long>(seen_[e]) * GOT;
                for (int v = 0; v < GOT; v++) o[v] += by * parts_[e][v];
                double* const w = mine_edge.data() + static_cast<long>(seen_[e]) * MOST_BESIDE;
                for (int i = 0; i < p.count; i++)
                {
                    if (p.of[i] < 0) continue;
                    const int j = i + 1 < p.count ? i + 1 : 0;
                    const double hx = 0.5 * (p.x[i] + p.x[j]) - shift[e][0], hy = 0.5 * (p.y[i] + p.y[j]) - shift[e][1];
                    w[p.of[i]] += by * (m.g0 + m.g[0] * hx + m.g[1] * hy) * std::hypot(p.x[j] - p.x[i], p.y[j] - p.y[i]);
                }
            }
        }
    });
    runs(N, [&](long from, long to)
    {
        std::fill(got.begin() + from * GOT, got.begin() + to * GOT, 0.0), std::fill(edge.begin() + from * MOST_BESIDE, edge.begin() + to * MOST_BESIDE, 0.0);
        for (int t = 0; t < crew.size; t++)
        {
            for (long v = from * GOT; v < to * GOT; v++) got[v] += sums[t][v];
            for (long k = from; k < to; k++) for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) edge[s] += edges[t][s];
        }
    });
}
double product(const std::vector<double>& a, const std::vector<double>& b)
{
    std::vector<double> all(crew.size);
    runs(N, [&](long from, long to, int thread) { double s = 0; for (long i = from; i < to; i++) s += a[i] * b[i]; all[thread] = s; });
    return std::accumulate(all.begin(), all.end(), 0.0);
}

/* The same, with the `lift` that gives every part its amount: by Newton, since how much an edge hands over when it moves is known. */
void share_out(const std::vector<Moved>& gas, std::vector<double>& got)
{
    std::vector<double> edge, old, way(N), off(N), z(N), to(N), Hto(N), one(N), hold(N);
    double step = 1, before = 1e300, least_before = 1;
    bool again = false;
    for (rounds = 0;; rounds++)
    {
        divide(false);
        deal(gas, got, edge);
        double least = 1e300, square = 0;
        uneven = 0;
        for (long k = 0; k < N; k++) { const double e = 1 - got[k * GOT]; least = std::min(least, 1 - e), square += e * e, uneven = std::max(uneven, std::abs(e)); }
        if (std::isnan(square)) throw std::runtime_error("the fluid has no finite velocity any more");
        if (!old.empty() && (least < 0.2 * std::min(1.0, least_before) || square > before) && step > 1e-7)
        {
            step *= 0.5;
            each(N, [&](long k) { lift[k] = old[k] + step * way[k]; });
            continue;
        }
        const bool stuck = rounds >= 60 || (square > 0.98 * before && rounds > 15);
        if (uneven < EXACTLY || (stuck && again)) break;
        if (stuck || (old.empty() && !again && uneven > 20))    // the `lift` of before says nothing of where they are now: from none, by which each has some room
        {
            again = true, old.clear(), step = 1, before = 1e300, least_before = 1, rounds = 0;
            each(N, [&](long k) { lift[k] = 0; });
            continue;
        }
        before = square, least_before = least, old = lift, step = 1;
        each(N, [&](long k)
        {
            one[k] = 0;
            for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) edge[s] *= 0.5 / std::max(std::hypot(beside[s].x, beside[s].y), 1e-6 * even), one[k] += edge[s];
            off[k] = 1 - got[k * GOT], way[k] = 0;
            hold[k] = got[k * GOT] < 0.1 ? 2 / (even * even) : 0;       // it has hardly an edge to be moved by: so far, and no farther
            one[k] += hold[k];
            one[k] = one[k] > 0 ? 1 / one[k] : 0;
            to[k] = z[k] = one[k] * off[k];
        });
        double rz = product(off, z);
        const double enough = 1e-6 * rz;
        for (int turn = 0; turn < 400 && rz > enough; turn++)
        {
            each(N, [&](long k)
            {
                double sum = hold[k] * to[k];
                for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) sum += edge[s] * (to[k] - to[beside[s].which]);
                Hto[k] = sum;
            });
            const double curve = product(to, Hto);
            if (!(curve > 0)) break;
            const double a = rz / curve;
            each(N, [&](long k) { way[k] += a * to[k], off[k] -= a * Hto[k], z[k] = one[k] * off[k]; });
            const double next = product(off, z), b = next / rz;
            rz = next;
            each(N, [&](long k) { to[k] = z[k] + b * to[k]; });
        }
        double mean = 0;
        for (long k = 0; k < N; k++) mean += way[k] / N;
        each(N, [&](long k) { way[k] -= mean, lift[k] = old[k] + way[k]; });
    }
}

/* How a value of the cells changes from part to part, as those beside it have it. */
template <typename F>
void slope_of(long k, F&& value, double* to) const
{
    double a = 0, b = 0, c = 0, p = 0, q = 0;
    const double mine = value(k);
    for (int s = 0; s < besides[k]; s++)
    {
        const Beside& o = beside[k * MOST_BESIDE + s];
        if (!(o.long_ > 0)) continue;
        const double x = apart(0, cells[o.which].x[0] - cells[k].x[0]), y = apart(1, cells[o.which].x[1] - cells[k].x[1]), w = o.long_ / std::max(std::hypot(x, y), 1e-9), v = value(o.which) - mine;
        a += w * x * x, b += w * x * y, c += w * y * y, p += w * x * v, q += w * y * v;
    }
    const double det = a * c - b * b;
    to[0] = to[1] = 0;
    if (det > 1e-3 * (a + c) * (a + c)) to[0] = (c * p - b * q) / det, to[1] = (a * q - b * p) / det;
}
static double least_part(const Polygon& p, const double* g, double most)       // so much of a slope keeps what it changes below `most`
{
    double far = 0;
    for (int i = 0; i < p.count; i++) far = std::max(far, std::abs(g[0] * p.x[i] + g[1] * p.y[i]));
    return far > most ? most / far : 1;
}
static void root2(double a, double b, double c, double* r)      // the symmetric one, of [a b; b c]
{
    const double s = std::sqrt(std::max(a * c - b * b, 0.0)), t = std::sqrt(std::max(a + c + 2 * s, 1e-300));
    r[0] = (a + s) / t, r[1] = b / t, r[2] = (c + s) / t;
}

/* A wall is closed: what of m has flown into it goes back the way that it came, to where it was, with the velocity about the wall's turned round. `was`: m before it
flew; a place r of m now was at (r - way) G then. So what is still stays still, whatever the shape: of each velocity as much goes in as the opposite one has left. */
void throw_back(const Moved& m, const Moved& was, const double* way, const double* G, double time, std::vector<Moved>& all, Vector& took) const
{
    double full[GOT];
    take(m, m.at, 0, 0, full);
    if (!(full[0] > 0)) return;
    const std::size_t before = all.size();
    double given_ = 0;
    const auto part_of = [&](const Polygon& p, double* here) { take(m, p, 0, 0, here); return here[0] > 1e-12 * full[0] ? m.amount * here[0] / full[0] : 0.0; };
    const auto free = [&](const Polygon& p)
    {
        double here[GOT];
        const double some = part_of(p, here);
        if (some > 0) all.push_back(m), all.back().at = p, all.back().amount = some, given_ += some;
    };
    const auto solid = [&](const Polygon& in, std::size_t body)
    {
        const Body& b = bodies[body];
        double here[GOT], after[GOT], mx, my;
        Moved n = was;
        n.amount = part_of(in, here);
        if (!(n.amount > 0)) return;
        given_ += n.amount;
        in.middle(mx, my);
        const Vector w = surface(b, {m.from[0] + mx, m.from[1] + my, 0});
        n.at.count = in.count;
        for (int i = 0; i < in.count; i++)
        {
            const double x = in.x[i] - way[0], y = in.y[i] - way[1];
            n.at.x[i] = x * G[0] + y * G[2], n.at.y[i] = x * G[1] + y * G[3], n.at.of[i] = -1;
        }
        for (int e = 0; e < 2; e++) n.from[e] += time * w[e], n.stream[e] = 2 * w[e] - n.stream[e], n.v[e] = 2 * w[e] - n.v[e];
        for (int e = 0; e < 4; e++) n.K[e] = -n.K[e], n.B[e] = -n.B[e];
        if (!std::isnan(b.heat))                // and as warm as the wall
        {
            std::copy(n.stream, n.stream + 2, n.v), std::copy(n.K, n.K + 4, n.B);
            n.extra = n.within = b.heat, n.slope[0] = n.slope[1] = 0;
        }
        const bool goes = std::any_of(bodies.begin(), bodies.end(), [](const Body& o) { return o.spin != 0 || o.v[0] != 0 || o.v[1] != 0; });
        for (int turn_ = 0; goes && turn_ < 4; turn_++)     // where a wall comes round, or two close, what was before it may lie in it: out by the nearest way
        {
            n.at.middle(mx, my);
            const Vector middle_ = {n.from[0] + mx, n.from[1] + my, 0};
            Vector up{};
            const Body* in_ = nullptr;
            double lies = 0.05;
            for (const Body& o : bodies) if (const double one = deep(o, middle_); one > lies) lies = one, in_ = &o;
            if (!in_) break;
            deep(*in_, middle_, &up);
            for (int e = 0; e < 2; e++) n.from[e] -= (lies + 0.1) * even * up[e];
        }
        take(n, n.at, 0, 0, after);
        for (int e = 0; e < 2; e++) took[e] += amount * n.amount * (here[3 + e] / here[0] - after[3 + e] / after[0]);
        all.push_back(n);
    };
    carve(m.at, m.from, free, solid);
    for (std::size_t i = before; i < all.size() && given_ > 0; i++) all[i].amount *= m.amount / given_;
}

void hear_plane(Cell& c, const double* o, const Vector& at_) const
{
    const double wx = o[1], wy = o[2];
    const double T[3] = {o[12] - o[3] * o[3], o[13] - o[3] * o[4], o[14] - o[4] * o[4]};
    c.x = {at_[0] + wx, at_[1] + wy, 0}, c.u = {o[3], o[4], 0}, c.within = o[15];
    c.S = {o[5] - wx * wx, o[6] - wx * wy, 0, o[6] - wx * wy, o[7] - wy * wy, 0, 0, 0, 0};
    c.C = {o[8] - wx * o[3], o[9] - wx * o[4], 0, o[10] - wy * o[3], o[11] - wy * o[4], 0, 0, 0, 0};
    if (!above(2, c.S, 0.02)) { const double s = std::max(0.5 * (c.S[0] + c.S[4]), 0.01 * even * even); c.S = {s, 0, 0, 0, s, 0, 0, 0, 0}, c.C = Matrix{}; }
    const Matrix one = inverse(2, c.S);
    for (int turn = 0;; turn++)
    {
        double k[4];
        for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) k[a * 2 + b] = one[a * 3] * c.C[b] + one[a * 3 + 1] * c.C[3 + b];
        const double t00 = T[0] - c.C[0] * k[0] - c.C[3] * k[2], t01 = T[1] - c.C[0] * k[1] - c.C[3] * k[3], t11 = T[2] - c.C[1] * k[1] - c.C[4] * k[3];
        c.T = {t00, t01, 0, t01, t11, 0, 0, 0, 0};
        if ((t00 + t11 > 0.3 * (T[0] + T[2]) && above(2, c.T, 0.02)) || turn == 12) break;
        for (double& e : c.C) e *= turn == 11 ? 0 : 0.7;
    }
}

/* The heat gets rounder, once in a step and so far that a step of any length has the viscosity heat tau: what flies for `time` unhindered carries heat time / 2 of it, so
where a step is longer than 2 tau it is turned beyond round. */
void round_off(double time)
{
    const double tau = state.law.tau, h = 0.5 * time / tau, stays = (1 - h) / (1 + h);
    each(N, [&](long i)
    {
        Cell& c = cells[i];
        double heat = state.law.heat;
        if (!state.law.bath) heat = (c.T[0] + c.T[4] + inner * (inner ? c.within : 0.0)) / (2 + inner);
        const auto now = [&](double part) { Matrix T = c.T; T[0] = heat + part * (T[0] - heat), T[4] = heat + part * (T[4] - heat), T[1] = T[3] = part * T[1]; return T; };
        double part = stays;
        Matrix T = now(part);
        double within = heat + part * (c.within - heat);
        if (!above(2, T, 0.2) || (inner && !(within > 0.2 * heat))) part = std::max(part, 0.0), T = now(part), within = heat + part * (c.within - heat);
        c.T = T;
        if (inner) c.within = within;
    });
}

/* Through the open sides: what has flown out is no more, and what flies in is of the gas outside, as much of it as has gone, or, where a density is given, as much as that
sends. `left`: the cells that went out with it. They are taken up again where the gas comes in, since what a cell is, is what it is given of what is there. */
void come_and_go(std::vector<Moved>& gas, const std::vector<int>& left, double time, double angle)
{
    const long many = static_cast<long>(gas.size());
    each(many, [&](long q)
    {
        Moved& m = gas[q];
        Polygon p = m.at;
        if (!crop(p, m.from)) return;
        double here[GOT], full[GOT];
        if (!p.count) { m.at.count = 0, m.amount = 0; return; }
        take(m, p, 0, 0, here), take(m, m.at, 0, 0, full);
        m.amount *= here[0] / full[0], m.at = p;
    });
    double stays = 0, comes = 0, given_ = 0;
    for (const Moved& m : gas) stays += m.amount;
    std::vector<char> same;
    std::vector<Vector> doors;                  // where it comes in
    const std::size_t first = gas.size();
    for (int a = 0; a < 2; a++)
        for (int high = 0; high < 2; high++)
        {
            const Side& s = sides[a][high];
            if (!s.open) continue;
            const int b = 1 - a;
            for (const Door& w : s.doors)
            {
            const double from = w.from, to = w.to;
            const int parts_ = std::max(1, static_cast<int>(std::nearbyint((to - from) / even)));
            const double long_ = (to - from) / parts_;
            for (int node = 0; node < 4; node++)
            {
                const double q = angle + 0.25 * M_PI + 0.5 * M_PI * node, v[2] = {w.v[0] + std::sqrt(2 * w.heat) * std::cos(q), w.v[1] + std::sqrt(2 * w.heat) * std::sin(q)};
                const double in = (high ? -v[a] : v[a]) * time;
                if (!(in > 0)) continue;
                for (int j = 0; j < parts_; j++)
                {
                    Moved o{};
                    o.from[a] = s.at + (high ? -0.5 : 0.5) * in, o.from[b] = from + (j + 0.5) * long_ + time * v[b];
                    const double wide[2] = {a == 0 ? 0.5 * in : 0.5 * long_, a == 0 ? 0.5 * long_ : 0.5 * in};
                    o.at.add(-wide[0], -wide[1], -1), o.at.add(wide[0], -wide[1], -1), o.at.add(wide[0], wide[1], -1), o.at.add(-wide[0], wide[1], -1);
                    crop(o.at, o.from);
                    if (!o.at.count) continue;
                    for (int e = 0; e < 2; e++) o.v[e] = v[e], o.stream[e] = w.v[e];
                    o.within = w.heat;
                    const Polygon whole = o.at;
                    carve(whole, o.from, [&](const Polygon& p)
                    {
                        o.at = p, o.amount = 0.25 * w.rho * p.area() / amount;
                        gas.push_back(o), same.push_back(w.same);
                        (w.same ? comes : given_) += o.amount;
                    }, [](auto&&...) {});
                    if (node == 0 || in > 0.1 * even) { Vector door = o.from; door[a] = s.at + (high ? -0.3 : 0.3) * even, door[b] = from + (j + 0.5) * long_; if (bodies.empty() || deepest(door) < -0.2) doors.push_back(door); }
                }
            }
            }
        }
    const double goes = N - stays, by = comes > 0 ? std::clamp(goes / comes, 0.0, 4.0) : 0;
    double all = stays;
    for (std::size_t i = first; i < gas.size(); i++) { if (same[i - first] && given_ == 0) gas[i].amount *= by; all += gas[i].amount; }
    // every cell keeps the same amount as any other
    for (Moved& m : gas) m.amount *= N / all;
    amount *= all / N;
    if (doors.empty() || left.empty()) return;
    std::vector<char> free(N, 0);
    for (const int i : left) free[i] = 1;
    std::vector<double> room_(doors.size(), 1e300);
    for (std::size_t e = 0; e < doors.size(); e++)
        for (long k = 0; k < N; k++) if (!free[k]) { const double x = apart(0, site[k][0] - doors[e][0]), y = apart(1, site[k][1] - doors[e][1]); room_[e] = std::min(room_[e], x * x + y * y); }
    for (const int i : left)                    // where the others are farthest
    {
        const std::size_t e = std::max_element(room_.begin(), room_.end()) - room_.begin();
        if (room_[e] < 0.16 * even * even) break;                       // there is no room yet: it stays at the side
        site[i] = doors[e], lift[i] = 0;
        for (std::size_t f = 0; f < doors.size(); f++) { const double x = apart(0, doors[e][0] - doors[f][0]), y = apart(1, doors[e][1] - doors[f][1]); room_[f] = std::min(room_[f], x * x + y * y); }
    }
}

void go_plane(double time)
{
    if (stale) divide(true), stale = false;
    std::vector<std::vector<Moved>> made(crew.size);
    std::vector<Vector> took(crew.size, {0, 0, 0});
    const double angle = turned++ % 2 ? 0.25 * M_PI : 0.0;
    struct Slopes { double h[2], w[2]; };
    std::vector<Slopes> slopes(N);
    each(N, [&](long k)
    {
        slope_of(k, [&](long i) { return 0.5 * (cells[i].T[0] + cells[i].T[4]); }, slopes[k].h);
        slope_of(k, [&](long i) { return cells[i].within; }, slopes[k].w);
    });
    turn(time);
    runs(N, [&](long from, long to, int thread)
    {
        for (long i = from; i < to; i++)
        {
            const Cell& c = cells[i];
            constexpr int MOST_ = 32;
            Polygon all_[MOST_];
            int few_ = 0;
            all_[few_++] = part[i];
            for (const Polygon& q : more[i]) if (few_ < MOST_) all_[few_++] = q;
            double mx = 0, my = 0, area = 0;
            for (int s = 0; s < few_; s++) if (all_[s].count) { double x, y; const double one = all_[s].area(); all_[s].middle(x, y), area += one, mx += one * x, my += one * y; }
            mx /= std::max(area, 1e-300), my /= std::max(area, 1e-300);
            const double xx = apart(0, c.x[0] - site[i][0]), xy = apart(1, c.x[1] - site[i][1]);
            if (!(area > 1e-4 * even * even))   // there was no room for it: a little, where it is
            {
                all_[0] = Polygon::square(0.2 * even, -1), few_ = 1, mx = xx, my = xy;
                for (int e = 0; e < all_[0].count; e++) all_[0].x[e] += xx, all_[0].y[e] += xy;
            }
            const auto moved_by = [&](double x, double y) { for (int s = 0; s < few_; s++) for (int e = 0; e < all_[s].count; e++) all_[s].x[e] -= x, all_[s].y[e] -= y; };
            const auto least_of_all = [&](const double* g, double most) { double least = 1; for (int s = 0; s < few_; s++) least = std::min(least, least_part(all_[s], g, most)); return least; };
            moved_by(mx, my);
            Integrals m;
            for (int s = 0; s < few_; s++) m.add(all_[s]);
            const double a = m.xx / m.one, b = m.xy / m.one, e_ = m.yy / m.one, det = a * e_ - b * b;
            // it lies so that its mean is where it is: that is how its density changes
            const double ox = xx - mx, oy = xy - my;
            double g[2] = {(e_ * ox - b * oy) / det, (a * oy - b * ox) / det};
            const double some = least_of_all(g, 0.9);
            g[0] *= some, g[1] *= some;
            const double cx = a * g[0] + b * g[1], cy = b * g[0] + e_ * g[1];        // its mean from the middle of the part
            const double sxx = a + (g[0] * m.xxx + g[1] * m.xxy) / m.one - cx * cx, sxy = b + (g[0] * m.xxy + g[1] * m.xyy) / m.one - cx * cy, syy = e_ + (g[0] * m.xyy + g[1] * m.yyy) / m.one - cy * cy;
            moved_by(cx, cy);
            const double c0 = 1 + g[0] * cx + g[1] * cy;
            g[0] /= c0, g[1] /= c0;
            // the velocity across it, and what heat is left when that is told apart
            const Matrix one = inverse(2, c.S);
            double K[4], T[3] = {c.T[0], c.T[1], c.T[4]};
            for (int e = 0; e < 2; e++) for (int f = 0; f < 2; f++) K[e * 2 + f] = one[e * 3] * c.C[f] + one[e * 3 + 1] * c.C[3 + f];
            T[0] += c.C[0] * K[0] + c.C[3] * K[2], T[1] += c.C[0] * K[1] + c.C[3] * K[3], T[2] += c.C[1] * K[1] + c.C[4] * K[3];
            double t[3];
            for (int turn = 0;; turn++)
            {
                const double px = sxx * K[0] + sxy * K[2], qx = sxy * K[0] + syy * K[2], py = sxx * K[1] + sxy * K[3], qy = sxy * K[1] + syy * K[3];
                t[0] = T[0] - K[0] * px - K[2] * qx, t[1] = T[1] - K[0] * py - K[2] * qy, t[2] = T[2] - K[1] * py - K[3] * qy;
                if (turn == 12 || (t[0] > 0 && t[0] * t[2] > t[1] * t[1] && t[0] + t[2] > 0.2 * (T[0] + T[2]))) break;
                for (double& e : K) e *= turn == 11 ? 0 : 0.7;
            }
            const double heat = 0.5 * (t[0] + t[2]);
            double h[2] = {0.5 * slopes[i].h[0] / heat, 0.5 * slopes[i].h[1] / heat}, w[2] = {slopes[i].w[0], slopes[i].w[1]};
            const double few = least_of_all(h, 0.5), fewer = least_of_all(w, 0.7 * c.within);
            h[0] *= few, h[1] *= few, w[0] *= fewer, w[1] *= fewer;
            const double spread = 1 / (1 + h[0] * h[0] * sxx + 2 * h[0] * h[1] * sxy + h[1] * h[1] * syy);
            double r[3];
            root2(spread * t[0], spread * t[1], spread * t[2], r);
            for (int s_ = 0; s_ < few_; s_++) for (int node = 0; node < 4; node++)
            {
                const Polygon& p = all_[s_];
                double share_ = 0.25;
                if (few_ > 1) { const Integrals i_(p); share_ *= (i_.one + g[0] * i_.x + g[1] * i_.y) / (m.one / c0); }
                const double q = angle + 0.25 * M_PI + 0.5 * M_PI * node, n0 = M_SQRT2 * std::cos(q), n1 = M_SQRT2 * std::sin(q), v[2] = {r[0] * n0 + r[1] * n1, r[1] * n0 + r[2] * n1};
                double A[4], F[4];
                for (int e = 0; e < 2; e++) for (int f = 0; f < 2; f++) A[e * 2 + f] = K[e * 2 + f] + h[e] * v[f], F[e * 2 + f] = (e == f) + time * A[e * 2 + f];
                const double whole = F[0] * F[3] - F[1] * F[2], G[4] = {F[3] / whole, -F[1] / whole, -F[2] / whole, F[0] / whole};     // way = (X - t v) G
                Moved o;
                o.at.count = p.count, o.amount = share_, o.extra = 0;
                for (int e = 0; e < p.count; e++) o.at.x[e] = time * v[0] + p.x[e] * F[0] + p.y[e] * F[2], o.at.y[e] = time * v[1] + p.x[e] * F[1] + p.y[e] * F[3], o.at.of[e] = -1;
                o.from = {c.x[0] + (cx + mx - xx) + time * c.u[0], c.x[1] + (cy + my - xy) + time * c.u[1], 0};
                // a way.s of before is now X.(G s) - t v.(G s)
                const auto moved_ = [&](const double* s, double* to_) { to_[0] = G[0] * s[0] + G[1] * s[1], to_[1] = G[2] * s[0] + G[3] * s[1]; return -time * (v[0] * to_[0] + v[1] * to_[1]); };
                double s[2];
                o.g0 = 1 + moved_(g, s), o.g[0] = s[0], o.g[1] = s[1];
                for (int f = 0; f < 2; f++)
                {
                    const double of_v[2] = {A[f], A[2 + f]}, of_K[2] = {K[f], K[2 + f]};
                    o.v[f] = c.u[f] + v[f] + moved_(of_v, s), o.B[f] = s[0], o.B[2 + f] = s[1];
                    o.stream[f] = c.u[f] + moved_(of_K, s), o.K[f] = s[0], o.K[2 + f] = s[1];
                }
                o.within = c.within + moved_(w, o.slope);
                if (bodies.empty()) made[thread].push_back(o);
                else
                {
                    Moved was{};
                    was.from = {o.from[0] - time * c.u[0], o.from[1] - time * c.u[1], 0};
                    for (int f = 0; f < 2; f++) was.g[f] = g[f], was.stream[f] = c.u[f], was.v[f] = c.u[f] + v[f], was.slope[f] = w[f];
                    for (int f = 0; f < 4; f++) was.K[f] = K[f], was.B[f] = A[f];
                    was.within = c.within;
                    const double way[2] = {time * v[0], time * v[1]};
                    throw_back(o, was, way, G, time, made[thread], took[thread]);
                }
            }
        }
    });
    std::vector<Moved> gas;
    std::vector<int> left;                      // those that have gone out of the box
    for (const auto& one : made) gas.insert(gas.end(), one.begin(), one.end());
    std::vector<char> past(N, 0);
    each(N, [&](long i)
    {
        site[i] = {cells[i].x[0] + time * cells[i].u[0], cells[i].x[1] + time * cells[i].u[1], 0};
        if (!bodies.empty()) out(site[i], 0.1);
        for (int a = 0; a < 2; a++) past[i] |= (sides[a][0].open && site[i][0 + a] < sides[a][0].at + 0.05 * even) || (sides[a][1].open && site[i][a] > sides[a][1].at - 0.05 * even);
        inside(site[i]);
    });
    if (ends[0] || ends[1])
    {
        for (long i = 0; i < N; i++) if (past[i]) left.push_back(static_cast<int>(i));
        come_and_go(gas, left, time, angle);
    }
    std::vector<double> got;
    share_out(gas, got);
    each(N, [&](long k)
    {
        hear_plane(cells[k], got.data() + k * GOT, site[k]);
        inside(cells[k].x);
    });
    for (const Vector& one : took) for (int a = 0; a < 2; a++) pushed[0][a] += one[a];
    divide(true);
}

/* The parts of what lies on a lattice; the middles are drawn into them. */
void lay_plane(const std::vector<double>& rho)
{
    std::vector<std::vector<Moved>> made(crew.size);
    runs(lattice(), [&](long from, long to, int thread)
    {
        for (long q = from; q < to; q++)
        {
            Moved o{};
            o.at = Polygon::square(0.5 * even, -1), o.from = {static_cast<double>(q / n) * even, static_cast<double>(q % n) * even, 0};
            Polygon whole = o.at;
            crop(whole, o.from);
            for (int other = 1; other < 4; other++)     // and the parts of it that are seen at the other ends
            {
                Moved two = o;
                bool there = true;
                for (int a = 0; a < 2; a++) if (other >> a & 1) there &= ends[a] && o.from[a] < 0.5 * even, two.from[a] += SIDE;
                if (!there) continue;
                crop(two.at, two.from);
                if (two.at.count) carve(two.at, two.from, [&](const Polygon& p) { Moved three = two; three.at = p, three.amount = rho[q] * p.area(), made[thread].push_back(three); }, [](auto&&...) {});
            }
            if (whole.count) carve(whole, o.from, [&](const Polygon& p) { o.at = p, o.amount = rho[q] * p.area(), made[thread].push_back(o); }, [](auto&&...) {});
        }
    });
    std::vector<Moved> gas;
    for (const auto& one : made) gas.insert(gas.end(), one.begin(), one.end());
    double all = 0;
    for (const Moved& m : gas) all += m.amount;
    amount = all / N;
    for (Moved& m : gas) m.amount /= amount;
    site.resize(N), lift.assign(N, 0.0);
    each(N, [&](long i) { site[i] = cells[i].x, inside(site[i]); });
    std::vector<double> got;
    for (int turn = 0; turn < 12; turn++)
    {
        share_out(gas, got);
        double square = 0;
        for (long k = 0; k < N; k++) square += (got[k * GOT + 1] * got[k * GOT + 1] + got[k * GOT + 2] * got[k * GOT + 2]) / N;
        if (square < 4e-4 * even * even || turn == 11) break;
        each(N, [&](long k) { site[k] = {site[k][0] + got[k * GOT + 1], site[k][1] + got[k * GOT + 2], 0}, inside(site[k]); });
    }
    each(N, [&](long k) { cells[k].x = {site[k][0] + got[k * GOT + 1], site[k][1] + got[k * GOT + 2], 0}, inside(cells[k].x); });
    divide(true), stale = false;
}

/* The fluid at the places of the lattice: what the parts near a place say of it, each by the straight line that it has across it, those over it the most. */
void show_plane(double* density, double* u, double* gradient, double* theta)
{
    constexpr double WIDE = 3.6;                // of the Gaussian by which a part speaks, in its own variance
    if (stale) divide(true), stale = false;
    struct One { Vector x; double w, xx, xy, yy, rho, g[2], v[2], K[4], T[3], h[2]; };
    std::vector<One> all(N);
    std::vector<Vector> at_(N);
    double widest = 0;
    each(N, [&](long k)
    {
        const Cell& c = cells[k];
        One& o = all[k];
        const Matrix one = inverse(2, c.S);
        at_[k] = o.x = c.x, o.xx = one[0] / WIDE, o.xy = one[1] / WIDE, o.yy = one[4] / WIDE, o.w = room[k] * std::sqrt(std::max(o.xx * o.yy - o.xy * o.xy, 1e-300)), o.rho = amount / room[k];
        slope_of(k, [&](long i) { return amount / room[i]; }, o.g);
        slope_of(k, [&](long i) { return 0.5 * (cells[i].T[0] + cells[i].T[4]); }, o.h);
        for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) o.K[a * 2 + b] = one[a * 3] * c.C[b] + one[a * 3 + 1] * c.C[3 + b];
        o.v[0] = c.u[0], o.v[1] = c.u[1], o.T[0] = c.T[0], o.T[1] = c.T[1], o.T[2] = c.T[4];
    });
    for (const Cell& c : cells) widest = std::max(widest, std::max(c.S[0], c.S[4]));
    sort(at_, std::min(3.4 * std::sqrt(WIDE * widest), 0.3 * SIDE));
    const long size = lattice();
    each(size, [&](long q)
    {
        const Vector here = {static_cast<double>(q / n) * even, static_cast<double>(q % n) * even, 0};
        double sum = 0, rho = 0, v[2] = {}, vv[3] = {}, L[4] = {}, power_most = 12;
        for (int turn = 0; turn < 2 && !(sum > 0); turn++, power_most = 1e4)        // in something solid there may be none near
            round_about(here, [&](int j)
            {
                const One& o = all[j];
                const double x = apart(0, here[0] - o.x[0]), y = apart(1, here[1] - o.x[1]), power = o.xx * x * x + 2 * o.xy * x * y + o.yy * y * y;
                if (power > power_most) return;
                const double w = o.w * std::exp(-0.5 * std::min(power, 600.0));
                const double some = std::clamp(1 + (o.g[0] * x + o.g[1] * y) / o.rho, 0.3, 3.0) * o.rho, a = o.v[0] + x * o.K[0] + y * o.K[2], b = o.v[1] + x * o.K[1] + y * o.K[3], heat = 0.5 * (o.T[0] + o.T[2]);
                const double warm = std::clamp(1 + (o.h[0] * x + o.h[1] * y) / heat, 0.5, 2.0);
                sum += w, rho += w * some, v[0] += w * a, v[1] += w * b;
                vv[0] += w * (o.T[0] * warm), vv[1] += w * (o.T[2] * warm), vv[2] += w * (o.T[1] * warm);
                for (int a_ = 0; a_ < 2; a_++) for (int b_ = 0; b_ < 2; b_++) L[a_ * 2 + b_] += w * o.K[b_ * 2 + a_];
            });
        const bool wet = sum > 0;
        const double by = wet ? 1 / sum : 0;
        if (density) density[q] = wet ? rho * by : 1;
        for (int a = 0; a < 2; a++) if (u) u[a * size + q] = v[a] * by;
        for (int e = 0; e < 4; e++) if (gradient) gradient[e * size + q] = L[e] * by;
        for (int e = 0; e < 3; e++) if (theta) theta[e * size + q] = wet ? vv[e] * by : e < 2 ? state.law.heat : 0;
    });
}
