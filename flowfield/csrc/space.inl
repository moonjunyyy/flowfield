// Members of Cells::Parts: what plane.inl does in the plane, in space. The parts are bodies with flat faces (solid.h).

static constexpr int SPACE_TILES = 1;           // for a side of a cell
std::vector<Pool> pools;                        // [threads] of the parts, [threads] of the gas under way, and one of what comes in
std::vector<Shape> shapes;                      // the parts, cell after cell, about their sites and before what is solid; the faces are of Beside, or below 0
std::vector<long> shapes_of;                    // [cells + 1]
std::vector<double> load;                       // so much of `amount` every cell has: that near to 1 as they are dealt out, and none is lost

struct Flown                                    // a body of the gas under way: a corner x of the shape is at from + shift + x F
{
    static constexpr int GOT = 29;              // of a part: how much; r [3]; v [3]; r r [6]; r v [9]; v v [6]; the heat within
    static constexpr double EXACTLY = 1e-3;     // to what part of its amount a part is given it
    Shape at;
    int near = 0;                               // a cell that is near
    bool plain = true;                          // F is 1 and shift 0
    double F[9], shift[3];
    Vector from;
    double amount;
    double g0 = 1, g[3];                        // density: as g0 + r.g
    double v[3], B[9];                          // velocity: v_b + r_a B_ab
    double within, slope[3];                    // the heat within a molecule: within + r.slope
};
void unfold(const Flown& m, Solid& s) const     // about its `from`
{
    pools[m.at.pool].get(m.at, s);
    if (m.plain) return;
    for (int i = 0; i < s.corners; i++)
    {
        const double x = s.x[i][0], y = s.x[i][1], z = s.x[i][2];
        for (int b = 0; b < 3; b++) s.x[i][b] = m.shift[b] + x * m.F[b] + y * m.F[3 + b] + z * m.F[6 + b];
    }
}
double squared(const double* r) const { double s = 0; for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) s += r[a] * metric[a * 3 + b] * r[b]; return s; }

bool crop(Solid& p, const Vector& from) const
{
    bool cut = false;
    for (int a = 0; a < 3; a++)
        for (int high = 0; high < 2 && ends[a]; high++)
        {
            double n[3] = {0, 0, 0};
            n[a] = high ? 1 : -1;
            cut |= p.cut(n, n[a] * ((sides[a][high].open ? sides[a][high].at : high ? SIDE : 0.0) - from[a]), -3);
        }
    return cut;
}

void lay_ground_space()
{
    const long many = n * SPACE_TILES;
    ground.assign(bodies.size(), {});
    for (std::size_t b = 0; b < bodies.size(); b++)
    {
        ground[b].resize(many * many * many);
        each(many * many * many, [&](long q)
        {
            double sum = 0;
            about({(q / (many * many)) * even / SPACE_TILES, (q / many % many) * even / SPACE_TILES, (q % many) * even / SPACE_TILES}, n * fine, [&](long at_, double w) { sum += w * bodies[b].depth[at_]; });
            ground[b][q] = std::abs(sum) < 1e-4 ? 1e-4 : sum;       // no corner is on the face
        });
    }
}

/* Tells of p, about `from`, what lies outside of what is solid, in convex pieces, and what does not. What is solid is told by how deep the corners of the tiles are, in each of
the six corners' pyramids of a tile as a straight line: every piece of the fluid that is cut by it is cut by the same faces. Where a block of tiles is all empty, all full or
of one face it is not taken apart. */
template <typename F, typename G>
void carve(const Solid& p, const Vector& from, F&& free, G&& solid) const
{
    std::vector<Solid> list(1, p), next;
    const double far = std::sqrt(p.farthest());
    for (std::size_t body = 0; body < bodies.size() && !list.empty(); body++)
    {
        const Body& b = bodies[body];
        if (deep(b, from) < -std::min(far / even + 1.8, DEEP - 1.0)) continue;
        const bool lies = b.angle == 0 && b.now == b.about;     // where the box ends, it does not go on with what is at the other end
        const double c = std::cos(b.angle), s = std::sin(b.angle);
        double r0[3], m[3];
        for (int a = 0; a < 3; a++) r0[a] = lies && ends[a] ? from[a] - b.now[a] : nearest(from[a] - b.now[a]);
        m[0] = b.about[0] + c * r0[0] + s * r0[1], m[1] = b.about[1] + c * r0[1] - s * r0[0], m[2] = b.about[2] + r0[2];
        const auto turned_ = [&](Solid& q, double sine) { if (b.angle != 0) for (int i = 0; i < q.corners; i++) { const double x = q.x[i][0], y = q.x[i][1]; q.x[i][0] = c * x + sine * y, q.x[i][1] = c * y - sine * x; } };
        const double tile = even / SPACE_TILES, nothing = 1e-12 * even * even * even;
        const int many = n * SPACE_TILES;
        const auto of = [&](int a, int i) -> long { return lies && ends[a] ? std::clamp(i, 0, many - 1) : (i % many + many) % many; };
        const auto deep_at = [&](int i, int j, int k) { return ground[body][(of(0, i) * many + of(1, j)) * many + of(2, k)]; };
        next.clear();
        const auto wet = [&](Solid& q) { turned_(q, -s), next.push_back(q); };
        bool any = false;
        const auto dry = [&](Solid& q) { any = true, turned_(q, -s), solid(q, body); };
        const auto apart_ = [&](Solid& q, const double* way, double off)        // the solid is where way.x > off
        {
            Solid in = q;
            const double back[3] = {-way[0], -way[1], -way[2]};
            in.cut(back, -off, -2);
            if (in.corners && in.volume() > nothing) { q.cut(way, off, -2); dry(in); if (!q.corners || !(q.volume() > nothing)) return; }
            wet(q);
        };
        const std::function<void(Solid&, const int*, const int*)> look = [&](Solid& q, const int* low, const int* high)
        {
            double least = 1e300, most = -1e300;
            for (int i = low[0]; i <= high[0]; i++) for (int j = low[1]; j <= high[1]; j++) for (int k = low[2]; k <= high[2]; k++) { const double e = deep_at(i, j, k); least = std::min(least, e), most = std::max(most, e); }
            if (!(most > 0)) return wet(q);
            if (least > 0) return dry(q);
            // one face through all of it?
            const double d0 = deep_at(low[0], low[1], low[2]), way[3] = {deep_at(low[0] + 1, low[1], low[2]) - d0, deep_at(low[0], low[1] + 1, low[2]) - d0, deep_at(low[0], low[1], low[2] + 1) - d0};
            bool flat = true;
            for (int i = low[0]; i <= high[0] && flat; i++) for (int j = low[1]; j <= high[1] && flat; j++) for (int k = low[2]; k <= high[2] && flat; k++)
                flat = std::abs(deep_at(i, j, k) - d0 - (i - low[0]) * way[0] - (j - low[1]) * way[1] - (k - low[2]) * way[2]) < 1e-9;
            if (flat)
            {
                double off = -d0 * tile;
                for (int a = 0; a < 3; a++) off += way[a] * (low[a] * tile - m[a]);
                return apart_(q, way, off);
            }
            int a = 0;
            for (int e = 1; e < 3; e++) if (high[e] - low[e] > high[a] - low[a]) a = e;
            if (high[a] - low[a] > 1)
            {
                const int middle = (low[a] + high[a]) / 2;
                double n_[3] = {0, 0, 0}, back[3] = {0, 0, 0};
                n_[a] = 1, back[a] = -1;
                Solid other = q;
                int top[3] = {high[0], high[1], high[2]}, bottom[3] = {low[0], low[1], low[2]};
                top[a] = bottom[a] = middle;
                q.cut(n_, middle * tile - m[a], -2), other.cut(back, m[a] - middle * tile, -2);
                if (q.corners && q.volume() > nothing) look(q, low, top);
                if (other.corners && other.volume() > nothing) look(other, bottom, high);
                return;
            }
            static const int orders[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
            for (const int* o : orders)
            {
                Solid t = q;
                double one[3] = {0, 0, 0}, two[3] = {0, 0, 0};      // there x_o0 >= x_o1 >= x_o2
                one[o[0]] = -1, one[o[1]] = 1, two[o[1]] = -1, two[o[2]] = 1;
                const double at_[3] = {low[0] * tile - m[0], low[1] * tile - m[1], low[2] * tile - m[2]};
                t.cut(one, at_[o[1]] - at_[o[0]], -2);
                if (t.corners) t.cut(two, at_[o[2]] - at_[o[1]], -2);
                if (!t.corners || !(t.volume() > nothing)) continue;
                int to[3] = {low[0], low[1], low[2]};
                double before = deep_at(to[0], to[1], to[2]), slope[3], off = -before * tile;
                for (int e = 0; e < 3; e++) { to[o[e]]++; const double after = deep_at(to[0], to[1], to[2]); slope[o[e]] = after - before, before = after; }
                for (int e = 0; e < 3; e++) off += slope[e] * at_[e];
                apart_(t, slope, off);
            }
        };
        for (Solid& q : list)
        {
            const Solid as_it_was = q;
            const std::size_t before = next.size();
            any = false;
            turned_(q, s);
            int low[3], high[3];
            for (int a = 0; a < 3; a++)
            {
                double least = 1e300, most = -1e300;
                for (int i = 0; i < q.corners; i++) least = std::min(least, q.x[i][a]), most = std::max(most, q.x[i][a]);
                low[a] = static_cast<int>(std::floor((m[a] + least) / tile)), high[a] = std::max(low[a] + 1, static_cast<int>(std::ceil((m[a] + most) / tile)));
            }
            look(q, low, high);
            if (!any && next.size() > before + 1) next.resize(before), next.push_back(as_it_was);      // nothing of it is in there: it stays in one piece
        }
        list.swap(next);
    }
    for (Solid& q : list) free(q);
}

void divide_space(bool exact)
{
    bare = bare && !exact;
    constexpr int MANY = 1500, KNOWN = 160;
    const double wide = std::min(5 * even, 0.499 * SIDE);
    bool near_ = nets && exact && !stale && static_cast<long>(besides.size()) == N;     // as divide_near of plane.inl
    if (near_) ring.resize(N * MOST_BESIDE), ring_few = besides, each(N, [&](long k) { for (int s = 0; s < besides[k]; s++) ring[k * MOST_BESIDE + s] = beside[k * MOST_BESIDE + s].which; });
    besides.resize(N), beside.resize(N * MOST_BESIDE);
    if (exact) pools.resize(2 * crew.size + 1);
    sort(site, 1.25 * even);
    reach = std::max(reach, 1.2 * even);
    std::vector<std::vector<Shape>> made(crew.size);
    std::vector<std::array<long, 3>> whose(exact ? N : 0);      // the thread, where in its shapes, how many
    for (int again = 0;; again++)
    {
        const double bin_wide = SIDE / along;
        std::vector<char> lost(crew.size, 0);
        std::vector<double> whole(crew.size, 0.0), farthest(crew.size, 0.0);
        if (exact) for (int t = 0; t < crew.size; t++) pools[t].clear(), made[t].clear();
        runs(N, [&](long, long, int thread) { for (long k = 16 * thread; k < N; k += (k + 1) % 16 ? 1 : 16 * (crew.size - 1) + 1) [&]
        {
            struct One { double nearness; int which; double r[3]; };
            static thread_local std::vector<One> some;
            some.resize(MANY);
            const double low[3] = {-wide, -wide, -wide}, high[3] = {wide, wide, wide};
            Solid p = Solid::box(low, high, -1);
            crop(p, site[k]);
            int c[3], names[KNOWN], known = 0;
            double ways[KNOWN][3], offs[KNOWN], far = p.farthest();
            for (int a = 0; a < 3; a++) c[a] = std::min(static_cast<int>(wrapped(site[k][a]) / SIDE * along), along - 1);
            const auto round = [&](int e) { return static_cast<long>((e % along + along) % along); };
            for (int ring_ = 0; ring_ < 8 && p.corners; ring_++)
            {
                int count = 0;
                const auto one_ = [&](int j)
                {
                    One& o = some[count];
                    o.which = j, o.nearness = -lift[j];
                    for (int x = 0; x < 3; x++) o.r[x] = apart(x, site[j][x] - site[k][x]), o.nearness += 2 * o.r[x] * leans[j][x];
                    o.nearness += squared(o.r);
                    count++;
                };
                const int ring = near_ ? -1 : ring_;
                if (near_)
                {
                    static thread_local std::vector<long> mark;
                    static thread_local long stamp = 0;
                    if (static_cast<long>(mark.size()) < N) mark.assign(N, 0);
                    stamp++;
                    const auto by = [&](int j) { if (j != k && mark[j] != stamp && count < MANY) mark[j] = stamp, one_(j); };
                    const int* const mine_ = this->ring.data() + k * MOST_BESIDE;
                    for (int s = 0; s < ring_few[k]; s++) by(mine_[s]);
                    for (int s = 0; s < ring_few[k]; s++) for (int t = 0; t < ring_few[mine_[s]]; t++) by(this->ring[static_cast<long>(mine_[s]) * MOST_BESIDE + t]);
                }
                for (int a = -ring; a <= ring; a++)
                    for (int b = -ring; b <= ring; b++)
                        for (int e = -ring; e <= ring; e += std::max(std::abs(a), std::abs(b)) == ring || ring == 0 ? 1 : 2 * ring)
                        {
                            if (2 * a > along || 2 * a <= -along || 2 * b > along || 2 * b <= -along || 2 * e > along || 2 * e <= -along) continue;       // each bin once
                            const long bin = (round(c[0] + a) * along + round(c[1] + b)) * along + round(c[2] + e);
                            for (long s = bins[bin]; s < bins[bin + 1] && count < MANY; s++)
                            {
                                const int j = order[s];
                                if (j == k) continue;
                                one_(j);
                            }
                        }
                std::sort(some.begin(), some.begin() + count, [](const One& a, const One& b) { return a.nearness < b.nearness; });
                for (int e = 0; e < count && p.corners && known < KNOWN; e++)
                {
                    const One& o = some[e];
                    const double off = 0.5 * (o.nearness + lift[k]);
                    double w[3];
                    for (int x = 0; x < 3; x++) w[x] = metric[x * 3] * o.r[0] + metric[x * 3 + 1] * o.r[1] + metric[x * 3 + 2] * o.r[2] + leans[o.which][x] - leans[k][x];
                    if (off > 0 && off * off > far * (w[0] * w[0] + w[1] * w[1] + w[2] * w[2])) continue;
                    if (p.cut(w, off, known)) names[known] = o.which, std::copy(w, w + 3, ways[known]), offs[known] = off, known++, far = p.farthest();
                }
                if (near_ || (ring && ring * bin_wide > std::sqrt(far) + reach)) break;
            }
            whole[thread] += p.volume(), farthest[thread] = std::max(farthest[thread], std::sqrt(far));
            int few = 0, slot[KNOWN];
            std::fill(slot, slot + known, -1);
            Beside* mine = beside.data() + k * MOST_BESIDE;
            for (int f = 0; f < p.faces; f++)
                if (p.of[f] >= 0)
                {
                    const int e = p.of[f];
                    if (slot[e] < 0)
                    {
                        if (few == MOST_BESIDE) { lost[thread] = 1; break; }
                        mine[few] = {names[e], ways[e][0], ways[e][1], ways[e][2], 0, offs[e]}, slot[e] = few++;
                    }
                    p.of[f] = slot[e];
                }
            besides[k] = p.corners ? few : 0;
            if (!exact) return;
            double volume = 0;
            long pieces_ = 0;
            const auto keep = [&](const Solid& q)
            {
                const double one = q.volume();
                if (!(one > 1e-9 * even * even * even)) return;
                volume += one, pieces_++;
                for (int f = 0; f < q.faces; f++) if (q.of[f] >= 0) mine[q.of[f]].long_ += q.area(f);
                made[thread].push_back(pools[thread].put(q, thread));
            };
            if (p.corners) { if (bodies.empty()) keep(p); else carve(p, site[k], keep, [](auto&&...) {}); }
            whose[k] = {thread, static_cast<long>(made[thread].size()) - pieces_, pieces_};
            room[k] = std::max(volume, 1e-2 * even * even * even);
        }(); });
        if (std::find(lost.begin(), lost.end(), 1) != lost.end()) throw std::runtime_error("a cell has too many beside it");
        const double all_ = std::accumulate(whole.begin(), whole.end(), 0.0);
        extent = std::min(*std::max_element(farthest.begin(), farthest.end()), 5 * even);
        double box_ = 1;
        for (int a = 0; a < 3; a++) box_ *= !ends[a] ? SIDE : (sides[a][1].open ? sides[a][1].at : SIDE) - (sides[a][0].open ? sides[a][0].at : 0.0);
        fits = all_ / box_ - 1 < 1e-9;                  // where one that is beside is not seen a part is too large; one may be cut off within something solid
        if (near_ && !fits) { near_ = false; continue; }
        if (fits || !exact || again == 5) break;      // else some that are beside each other were not seen
        reach = std::min(1.6 * reach, 9 * even);
    }
    if (!exact) return;
    shapes.clear(), shapes_of.assign(1, 0);
    for (const auto& [t, first, many] : whose) shapes.insert(shapes.end(), made[t].begin() + first, made[t].begin() + first + many), shapes_of.push_back(static_cast<long>(shapes.size()));
}

/* The integrals of what is told of m over a piece of it that is moved by s. */
static void take(const Flown& m, const Contents& i, const double* s, double* o)
{
    double c0 = m.g0, v[3] = {m.v[0], m.v[1], m.v[2]}, within = m.within, X[3], XX[3][3], XV[3][3];
    for (int a = 0; a < 3; a++)
    {
        c0 -= m.g[a] * s[a], within -= m.slope[a] * s[a];
        for (int b = 0; b < 3; b++) v[b] -= s[a] * m.B[a * 3 + b];
    }
    const double M = c0 * i.one() + m.g[0] * i.x(0) + m.g[1] * i.x(1) + m.g[2] * i.x(2);
    for (int a = 0; a < 3; a++)
    {
        X[a] = c0 * i.x(a) + m.g[0] * i.xx(a, 0) + m.g[1] * i.xx(a, 1) + m.g[2] * i.xx(a, 2);
        for (int b = a; b < 3; b++) XX[a][b] = XX[b][a] = c0 * i.xx(a, b) + m.g[0] * i.xxx(a, b, 0) + m.g[1] * i.xxx(a, b, 1) + m.g[2] * i.xxx(a, b, 2);
    }
    o[0] = M;
    for (int a = 0; a < 3; a++) o[1 + a] = X[a], o[4 + a] = v[a] * M + m.B[a] * X[0] + m.B[3 + a] * X[1] + m.B[6 + a] * X[2];
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) XV[a][b] = v[b] * X[a] + m.B[b] * XX[a][0] + m.B[3 + b] * XX[a][1] + m.B[6 + b] * XX[a][2], o[13 + a * 3 + b] = XV[a][b];
    int at_ = 7, to = 22;
    for (int a = 0; a < 3; a++)
        for (int b = a; b < 3; b++) o[at_++] = XX[a][b], o[to++] = v[a] * o[4 + b] + m.B[a] * XV[0][b] + m.B[3 + a] * XV[1][b] + m.B[6 + a] * XV[2][b];
    o[28] = within * M + m.slope[0] * X[0] + m.slope[1] * X[1] + m.slope[2] * X[2];
}

void deal(const std::vector<Flown>& gas, std::vector<double>& got, std::vector<double>& edge)
{
    constexpr int GOT_ = Flown::GOT;
    got.resize(N * GOT_), edge.resize(N * MOST_BESIDE);
    edges.resize(crew.size);
    runs(static_cast<long>(gas.size()), [&](long, long, int thread)
    {
        std::vector<double>&mine = sums[thread], &mine_edge = edges[thread];
        mine.assign(N * GOT_, 0.0), mine_edge.assign(N * MOST_BESIDE, 0.0);
        constexpr int MANY = 64;
        int seen_[MANY];
        double parts_[MANY][GOT_];
        struct Edge { int cell, slot; double w; };
        std::vector<Edge> over;
        Solid whole_, p;
        for (long q = 32 * thread; q < static_cast<long>(gas.size()); q += (q + 1) % 32 ? 1 : 32 * (crew.size - 1) + 1)
        {
            const Flown& m = gas[q];
            if (!m.at.corners || !(m.amount > 0)) continue;
            unfold(m, whole_);
            double mid[3];
            whole_.middle(mid);
            int k = m.near;
            for (int walk = 0; walk < 100000; walk++)       // from one to one that is nearer
            {
                double r[3];
                for (int a = 0; a < 3; a++) r[a] = apart(a, m.from[a] + mid[a] - site[k][a]);
                const Beside* b = beside.data() + static_cast<long>(k) * MOST_BESIDE;
                int next = -1;
                double past = 1e-13;
                for (int s = 0; s < besides[k]; s++) { const double one = b[s].x * r[0] + b[s].y * r[1] + b[s].z * r[2] - b[s].off; if (one > past) past = one, next = b[s].which; }
                if (next < 0) break;
                k = next;
            }
            int many = 0;
            seen_[many++] = k;
            double whole = 0;
            over.clear();
            for (int e = 0; e < many; e++)
            {
                const int one = seen_[e];
                double shift[3];
                for (int a = 0; a < 3; a++) shift[a] = apart(a, m.from[a] - site[one][a]);
                p = whole_;
                std::fill(p.of, p.of + p.faces, -1);
                p.move(shift);
                const Beside* b = beside.data() + static_cast<long>(one) * MOST_BESIDE;
                for (int s = 0; s < besides[one] && p.corners; s++) { const double w[3] = {b[s].x, b[s].y, b[s].z}; p.cut(w, b[s].off, s); }
                parts_[e][0] = 0;
                if (!p.corners) { std::fill(parts_[e], parts_[e] + GOT_, 0.0); continue; }
                for (int f = 0; f < p.faces; f++)
                {
                    if (p.of[f] < 0) continue;
                    const int next = b[p.of[f]].which;
                    bool known = false;
                    for (int s = 0; s < many; s++) known |= seen_[s] == next;
                    if (!known && many < MANY) seen_[many++] = next;
                    double h[3] = {0, 0, 0};
                    const int ends_ = p.start[f + 1] - p.start[f];
                    for (int c = p.start[f]; c < p.start[f + 1]; c++) for (int a = 0; a < 3; a++) h[a] += p.x[p.round[c]][a] / ends_;
                    over.push_back({one, p.of[f], p.area(f) * (m.g0 + m.g[0] * (h[0] - shift[0]) + m.g[1] * (h[1] - shift[1]) + m.g[2] * (h[2] - shift[2]))});
                }
                take(m, Contents(p), shift, parts_[e]);
                whole += parts_[e][0];
            }
            if (!(whole > 0)) continue;         // it is a sheet, of nothing
            const double by = m.amount / whole;
            for (int e = 0; e < many; e++) { double* const o = mine.data() + static_cast<long>(seen_[e]) * GOT_; for (int v = 0; v < GOT_; v++) o[v] += by * parts_[e][v]; }
            for (const Edge& e : over) mine_edge[static_cast<long>(e.cell) * MOST_BESIDE + e.slot] += by * e.w;
        }
    });
    gather(got, edge, GOT_);
}

void pieces_of(const std::vector<Flown>& gas, std::vector<CellsCard::Piece>& all, std::vector<double>& corners, std::vector<short>& round)
{
    std::vector<std::size_t> x_of(1, 0), round_of(1, 0);
    for (const Pool& one : pools) x_of.push_back(x_of.back() + one.x.size()), round_of.push_back(round_of.back() + one.round.size());
    corners.resize(x_of.back()), round.resize(round_of.back());
    each(static_cast<long>(pools.size()), [&](long i) { std::copy(pools[i].x.begin(), pools[i].x.end(), corners.begin() + x_of[i]), std::copy(pools[i].round.begin(), pools[i].round.end(), round.begin() + round_of[i]); });
    each(static_cast<long>(gas.size()), [&](long q)
    {
        const Flown& m = gas[q];
        CellsCard::Piece& o = all[q];
        if (!m.at.corners || !(m.amount > 0)) return;
        Solid s;
        double mid[3];
        unfold(m, s), s.middle(mid);
        o.there = true, o.middle = {m.from[0] + mid[0], m.from[1] + mid[1], m.from[2] + mid[2]};
        o.from = static_cast<int>((x_of[m.at.pool] + m.at.x) / 3), o.count = m.at.corners, o.round = static_cast<int>(round_of[m.at.pool] + m.at.round), o.faces = m.at.faces;
        for (int i = 0; i < s.corners; i++) o.far = std::max(o.far, std::hypot(s.x[i][0] - mid[0], s.x[i][1] - mid[1], s.x[i][2] - mid[2]));
        double* const t = o.tells;
        t[0] = m.amount, t[1] = m.g0, t[17] = m.within, t[21] = o.far;      // the card itself finds what its density makes of it
        for (int a = 0; a < 3; a++)
        {
            t[1] += m.g[a] * mid[a], t[2 + a] = m.g[a], t[17] += m.slope[a] * mid[a], t[18 + a] = m.slope[a], t[5 + a] = m.v[a], t[22 + a] = (m.plain ? 0 : m.shift[a]) - mid[a];
            for (int b = 0; b < 3; b++) t[5 + a] += mid[b] * m.B[b * 3 + a], t[8 + a * 3 + b] = m.B[a * 3 + b], t[25 + a * 3 + b] = m.plain ? a == b : m.F[a * 3 + b];
        }
    });
}

/* A wall is closed: as in the plane. */
void throw_back(const Flown& m, const Flown& was, const double* way, const Matrix& G, const Vector& stream, const Matrix& K, double time, int pool, std::vector<Flown>& all, Vector& took)
{
    Solid whole;
    unfold(m, whole);
    const double zero[3] = {0, 0, 0};
    double full[Flown::GOT];
    take(m, Contents(whole), zero, full);
    if (!(full[0] > 0)) return;
    const std::size_t before = all.size();
    double given_ = 0;
    const auto free = [&](const Solid& p)
    {
        double here[Flown::GOT];
        take(m, Contents(p), zero, here);
        if (!(here[0] > 1e-12 * full[0])) return;
        all.push_back(m);
        Flown& n = all.back();
        n.at = pools[pool].put(p, pool), n.plain = true, n.amount = m.amount * here[0] / full[0], given_ += n.amount;
    };
    const auto solid = [&](const Solid& in, std::size_t body)
    {
        const Body& b = bodies[body];
        double here[Flown::GOT], after[Flown::GOT], mid[3];
        take(m, Contents(in), zero, here);
        if (!(here[0] > 1e-12 * full[0])) return;
        Flown n = was;
        n.plain = true, n.amount = m.amount * here[0] / full[0], given_ += n.amount;
        in.middle(mid);
        const Vector w = surface(b, {m.from[0] + mid[0], m.from[1] + mid[1], m.from[2] + mid[2]});
        Solid back = in;
        for (int i = 0; i < in.corners; i++)
            for (int e = 0; e < 3; e++) { back.x[i][e] = 0; for (int a = 0; a < 3; a++) back.x[i][e] += (in.x[i][a] - way[a]) * G[a * 3 + e]; }
        for (int e = 0; e < 3; e++) n.from[e] += time * w[e], n.v[e] = 2 * w[e] - n.v[e];
        for (double& e : n.B) e = -e;
        if (!std::isnan(b.heat))                // and as warm as the wall
        {
            for (int e = 0; e < 3; e++) n.v[e] = 2 * w[e] - stream[e];
            // its velocities are those of the way that it came, as fast as the wall is warm
            double fast = 0;
            for (int e = 0; e < 3; e++) fast += std::pow(was.v[e] - stream[e], 2);
            for (int e = 0; e < 3; e++) n.v[e] -= (was.v[e] - stream[e]) * std::sqrt(3 * b.heat / std::max(fast, 1e-300));
            for (int e = 0; e < 9; e++) n.B[e] = -K[e];
            n.within = b.heat, n.slope[0] = n.slope[1] = n.slope[2] = 0;
        }
        const bool goes = std::any_of(bodies.begin(), bodies.end(), [](const Body& o) { return o.spin != 0 || o.v[0] != 0 || o.v[1] != 0 || o.v[2] != 0; });
        for (int turn_ = 0; goes && turn_ < 4; turn_++)     // where a wall comes round, or two close, what was before it may lie in it: out by the nearest way
        {
            back.middle(mid);
            const Vector middle_ = {n.from[0] + mid[0], n.from[1] + mid[1], n.from[2] + mid[2]};
            Vector up{};
            const Body* in_ = nullptr;
            double lies = 0.05;
            for (const Body& o : bodies) if (const double one = deep(o, middle_); one > lies) lies = one, in_ = &o;
            if (!in_) break;
            deep(*in_, middle_, &up);
            for (int e = 0; e < 3; e++) n.from[e] -= (lies + 0.1) * even * up[e];
        }
        take(n, Contents(back), zero, after);
        for (int e = 0; e < 3; e++) took[e] += amount * n.amount * (here[4 + e] / here[0] - after[4 + e] / after[0]);
        n.at = pools[pool].put(back, pool);
        all.push_back(n);
    };
    carve(whole, m.from, free, solid);
    for (std::size_t i = before; i < all.size() && given_ > 0; i++) all[i].amount *= m.amount / given_;
}

/* The six ways of the velocities: along three axes at right angles, which are one after the other those of the five octahedra that make an icosidodecahedron, so that after five
steps no direction is before another. */
static const std::array<Matrix, 5>& axes()
{
    static const std::array<Matrix, 5> all = []
    {
        std::array<Matrix, 5> made{};
        const double golden = 0.5 * (1 + std::sqrt(5.0)), size = std::hypot(1.0, golden), n_[3] = {0, 1 / size, golden / size};
        for (int k = 0; k < 5; k++)
        {
            const double c = std::cos(2 * M_PI * k / 5), s = std::sin(2 * M_PI * k / 5);
            const double cross[9] = {0, -n_[2], n_[1], n_[2], 0, -n_[0], -n_[1], n_[0], 0};
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) made[k][a * 3 + b] = c * (a == b) + (1 - c) * n_[a] * n_[b] + s * cross[a * 3 + b];
        }
        return made;
    }();
    return all;
}

void come_and_go(std::vector<Flown>& gas, const std::vector<int>& left, double time, const Matrix& ways)
{
    const double zero[3] = {0, 0, 0};
    std::vector<std::vector<std::pair<long, Solid>>> cropped(crew.size);
    each(static_cast<long>(gas.size()), [&](long q, int thread)
    {
        Flown& m = gas[q];
        Solid whole, p;
        unfold(m, whole), p = whole;
        if (!crop(p, m.from)) return;
        double here[Flown::GOT], full[Flown::GOT];
        if (!p.corners) { m.at.corners = 0, m.amount = 0; return; }
        take(m, Contents(p), zero, here), take(m, Contents(whole), zero, full);
        m.amount *= std::max(here[0], 0.0) / full[0];
        cropped[thread].emplace_back(q, p);
    });
    const int pool = 2 * crew.size;
    pools[pool].clear();
    for (const auto& one : cropped) for (const auto& [q, p] : one) gas[q].at = pools[pool].put(p, pool), gas[q].plain = true;
    double stays = 0, comes = 0, given_ = 0;
    for (const Flown& m : gas) stays += m.amount;
    std::vector<char> same;
    std::vector<Vector> doors;                  // where it comes in
    const std::size_t first = gas.size();
    for (int a = 0; a < 3; a++)
        for (int high = 0; high < 2; high++)
        {
            const Side& s = sides[a][high];
            if (!s.open) continue;
            const int b = a == 0 ? 1 : 0, c = 3 - a - b;
            for (const Door& w : s.doors)
            {
                const int parts_[2] = {std::max(1, static_cast<int>(std::nearbyint((w.to - w.from) / even))), n};
                const double long_[2] = {(w.to - w.from) / parts_[0], SIDE / n};
                for (int node = 0; node < 6; node++)
                {
                    double v[3];
                    for (int e = 0; e < 3; e++) v[e] = w.v[e] + (node % 2 ? -1 : 1) * std::sqrt(3 * w.heat) * ways[node / 2 * 3 + e];
                    const double in = (high ? -v[a] : v[a]) * time;
                    if (!(in > 0)) continue;
                    for (int j = 0; j < parts_[0]; j++)
                        for (int i = 0; i < parts_[1]; i++)
                        {
                            Flown o{};
                            const double at_[2] = {w.from + (j + 0.5) * long_[0], (i + 0.5) * long_[1]};
                            o.from[a] = s.at + (high ? -0.5 : 0.5) * in, o.from[b] = at_[0] + time * v[b], o.from[c] = at_[1] + time * v[c];
                            double half[3];
                            half[a] = 0.5 * in, half[b] = 0.5 * long_[0], half[c] = 0.5 * long_[1];
                            const double low[3] = {-half[0], -half[1], -half[2]};
                            Solid whole = Solid::box(low, half, -1);
                            crop(whole, o.from);
                            Vector door;
                            door[a] = s.at + (high ? -0.3 : 0.3) * even, door[b] = at_[0], door[c] = at_[1];
                            if ((node == 0 || in > 0.1 * even) && (bodies.empty() || deepest(door) < -0.2)) doors.push_back(door);
                            if (!whole.corners) continue;
                            for (int e = 0; e < 3; e++) o.v[e] = v[e];
                            o.within = w.heat, o.plain = true, o.g0 = 1;
                            carve(whole, o.from, [&](const Solid& p)
                            {
                                o.at = pools[pool].put(p, pool), o.amount = w.rho * p.volume() / (6 * amount);
                                gas.push_back(o), same.push_back(w.same);
                                (w.same ? comes : given_) += o.amount;
                            }, [](auto&&...) {});
                        }
                }
            }
        }
    double had = 0;
    for (const double one : load) had += one;
    const double goes = had - stays, by = comes > 0 ? std::clamp(goes / comes, 0.0, 4.0) : 0;
    double all = stays;
    for (std::size_t i = first; i < gas.size(); i++) { if (same[i - first] && given_ == 0) gas[i].amount *= by; all += gas[i].amount; }
    for (Flown& m : gas) m.amount *= N / all;       // every cell keeps the same amount as any other
    amount *= all / N;
    settle(doors, left);
}

void go_space(double time)
{
    if (stale || bare) divide_all();
    pools.resize(2 * crew.size + 1);
    std::vector<std::vector<Flown>> made(crew.size);
    std::vector<Vector> took(crew.size, {0, 0, 0});
    const Matrix& ways = axes()[turned++ % 5];
    std::vector<std::array<double, 3>> warmer(N), inside_(N);
    each(N, [&](long k)
    {
        slope_of(k, [&](long i) { return (cells[i].T[0] + cells[i].T[4] + cells[i].T[8]) / 3; }, warmer[k].data());
        slope_of(k, [&](long i) { return cells[i].within; }, inside_[k].data());
    });
    lean(warmer);
    turn(time);
    for (int t = 0; t < crew.size; t++) pools[crew.size + t].clear();
    runs(N, [&](long, long, int thread)
    {
        std::vector<Solid> all_;
        std::vector<Shape> laid;
        std::vector<double> share_;
        for (long i = 16 * thread; i < N; i += (i + 1) % 16 ? 1 : 16 * (crew.size - 1) + 1)       // those near a wall have more to do: every thread gets some
        {
            const Cell& c = cells[i];
            all_.resize(shapes_of[i + 1] - shapes_of[i]), laid.assign(shapes.begin() + shapes_of[i], shapes.begin() + shapes_of[i + 1]);
            for (std::size_t s = 0; s < all_.size(); s++) pools[laid[s].pool].get(laid[s], all_[s]);
            double off[3];
            for (int a = 0; a < 3; a++) off[a] = apart(a, c.x[a] - site[i][a]);
            Contents raw;
            for (const Solid& s : all_) raw.add(s);
            if (!(raw.one() > 1e-4 * even * even * even))       // there was no room for it: a little, where it is
            {
                double low[3], high[3];
                for (int a = 0; a < 3; a++) low[a] = off[a] - 0.2 * even, high[a] = off[a] + 0.2 * even;
                all_.assign(1, Solid::box(low, high, -1)), laid.assign(1, pools[crew.size + thread].put(all_[0], crew.size + thread));
                raw = Contents(all_[0]);
            }
            const double V = raw.one();
            double m[3], E3[3][3][3];
            Matrix E2{};
            for (int a = 0; a < 3; a++) m[a] = raw.x(a) / V;
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) E2[a * 3 + b] = raw.xx(a, b) / V - m[a] * m[b];
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) for (int e = 0; e < 3; e++)
                E3[a][b][e] = (raw.xxx(a, b, e) - m[a] * raw.xx(b, e) - m[b] * raw.xx(a, e) - m[e] * raw.xx(a, b)) / V + 2 * m[a] * m[b] * m[e];
            const auto least_of_all = [&](const double* g, const double* about_, double most)      // so much of a slope keeps what it changes below `most`
            {
                double far = 0;
                for (const Solid& s : all_) for (int e = 0; e < s.corners; e++) far = std::max(far, std::abs(g[0] * (s.x[e][0] - about_[0]) + g[1] * (s.x[e][1] - about_[1]) + g[2] * (s.x[e][2] - about_[2])));
                return far > most ? most / far : 1;
            };
            // it lies so that its mean is where it is: that is how its density changes
            const Matrix lies = inverse(3, E2);
            double g[3] = {0, 0, 0}, mean[3] = {0, 0, 0}, about_[3];
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) g[a] += lies[a * 3 + b] * (off[b] - m[b]);
            const double some = least_of_all(g, m, 0.9);
            for (double& e : g) e *= some;
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) mean[a] += E2[a * 3 + b] * g[b];
            Matrix S{};
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) S[a * 3 + b] = E2[a * 3 + b] + g[0] * E3[a][b][0] + g[1] * E3[a][b][1] + g[2] * E3[a][b][2] - mean[a] * mean[b];
            double c0 = 1;
            for (int a = 0; a < 3; a++) about_[a] = m[a] + mean[a], c0 += g[a] * mean[a];
            for (double& e : g) e /= c0;
            // the velocity across it, and what heat is left when that is told apart
            const Matrix one = inverse(3, c.S);
            Matrix K{}, T = c.T, t{};
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) for (int e = 0; e < 3; e++) K[a * 3 + b] += one[a * 3 + e] * c.C[e * 3 + b];
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) for (int e = 0; e < 3; e++) T[a * 3 + b] += c.C[e * 3 + a] * K[e * 3 + b];
            for (int turn = 0;; turn++)
            {
                t = T;
                for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) for (int e = 0; e < 3; e++) for (int f = 0; f < 3; f++) t[a * 3 + b] -= K[e * 3 + a] * S[e * 3 + f] * K[f * 3 + b];
                if (turn == 12 || (t[0] + t[4] + t[8] > 0.2 * (T[0] + T[4] + T[8]) && above(3, t, 1e-6))) break;
                for (double& e : K) e *= turn == 11 ? 0 : 0.7;
            }
            const double heat = (t[0] + t[4] + t[8]) / 3;
            double h[3], w[3];
            for (int a = 0; a < 3; a++) h[a] = 0.5 * warmer[i][a] / heat, w[a] = inside_[i][a];
            const double few = least_of_all(h, about_, 0.5), fewer = least_of_all(w, about_, 0.7 * c.within);
            double spread = 1;
            for (int a = 0; a < 3; a++) h[a] *= few, w[a] *= fewer;
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) spread += h[a] * S[a * 3 + b] * h[b];
            for (double& e : t) e /= spread;
            const Matrix L = root(3, t);
            share_.assign(all_.size(), 1.0 / 6);
            if (all_.size() > 1)
                for (std::size_t s = 0; s < all_.size(); s++)
                {
                    const Contents its(all_[s]);
                    double sum = its.one();         // as 1 + g.(x - about)
                    for (int a = 0; a < 3; a++) sum += g[a] * (its.x(a) - about_[a] * its.one());
                    share_[s] = std::max(sum, 0.0) / (6 * V);
                }
            double farthest = 0;
            for (const Solid& s : all_) farthest = std::max(farthest, s.farthest());
            const bool walled = !bodies.empty() && deepest(site[i]) > -std::min((std::sqrt(farthest) + time * (std::sqrt(3 * (t[0] + t[4] + t[8])) + std::hypot(c.u[0], c.u[1], c.u[2]))) / even * 1.3 + 1.8, DEEP - 0.5);
            for (int node = 0; node < 6; node++)
            {
                double v[3] = {0, 0, 0};
                for (int b = 0; b < 3; b++) for (int a = 0; a <= b; a++) v[b] += L[b * 3 + a] * (node % 2 ? -1 : 1) * std::sqrt(3.0) * ways[node / 2 * 3 + a];
                Matrix A, F;
                for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) A[a * 3 + b] = K[a * 3 + b] + h[a] * v[b], F[a * 3 + b] = (a == b) + time * A[a * 3 + b];
                const double whole = determinant(3, F);
                Matrix G;
                for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) { const int a1 = (a + 1) % 3, a2 = (a + 2) % 3, b1 = (b + 1) % 3, b2 = (b + 2) % 3; G[b * 3 + a] = (F[a1 * 3 + b1] * F[a2 * 3 + b2] - F[a1 * 3 + b2] * F[a2 * 3 + b1]) / whole; }
                Flown o{};
                o.plain = false, o.near = static_cast<int>(i);
                double way[3];
                for (int b = 0; b < 3; b++)
                {
                    way[b] = time * v[b], o.shift[b] = way[b], o.from[b] = site[i][b] + about_[b] + time * c.u[b];
                    for (int a = 0; a < 3; a++) o.shift[b] -= about_[a] * F[a * 3 + b];
                }
                std::copy(F.begin(), F.end(), o.F);
                // a way.s of before is now X.(G s) - t v.(G s)
                const auto moved_ = [&](const double* s, double* to_) { double all = 0; for (int a = 0; a < 3; a++) { to_[a] = G[a * 3] * s[0] + G[a * 3 + 1] * s[1] + G[a * 3 + 2] * s[2]; all -= way[a] * to_[a]; } return all; };
                double s[3];
                o.g0 = 1 + moved_(g, o.g);
                for (int b = 0; b < 3; b++)
                {
                    const double of_v[3] = {A[b], A[3 + b], A[6 + b]};
                    o.v[b] = c.u[b] + v[b] + moved_(of_v, s);
                    for (int a = 0; a < 3; a++) o.B[a * 3 + b] = s[a];
                }
                o.within = c.within + moved_(w, o.slope);
                for (std::size_t e = 0; e < all_.size(); e++)
                {
                    o.at = laid[e], o.amount = share_[e] * load[i];
                    if (!walled) { made[thread].push_back(o); continue; }
                    Flown was{};
                    was.near = o.near, was.g0 = 1, was.within = c.within;
                    for (int b = 0; b < 3; b++) was.from[b] = site[i][b] + about_[b], was.g[b] = g[b], was.v[b] = c.u[b] + v[b], was.slope[b] = w[b];
                    std::copy(A.begin(), A.end(), was.B);
                    throw_back(o, was, way, G, c.u, K, time, crew.size + thread, made[thread], took[thread]);
                }
            }
        }
    });
    std::vector<Flown> gas;
    for (auto& one : made) gas.insert(gas.end(), one.begin(), one.end()), one = {};
    const std::vector<int> left = go_on(time);
    lift_with();
    if (ends[0] || ends[1] || ends[2]) come_and_go(gas, left, time, ways);
    std::vector<double> got;
    share_out(gas, got);
    each(N, [&](long k) { hear_space(k, got.data() + k * Flown::GOT), inside(cells[k].x); });
    for (const Vector& one : took) for (int a = 0; a < 3; a++) pushed[0][a] += one[a];
    divide_space(true);
}

void hear_space(long k, const double* o)
{
    Cell& c = cells[k];
    const double by = 1 / std::max(o[0], 1e-12);
    load[k] = o[0];
    Matrix T{};
    double w[3];
    int at_ = 0;
    for (int a = 0; a < 3; a++) w[a] = by * o[1 + a], c.x[a] = site[k][a] + w[a], c.u[a] = by * o[4 + a];
    for (int a = 0; a < 3; a++)
        for (int b = a; b < 3; b++, at_++) c.S[a * 3 + b] = c.S[b * 3 + a] = by * o[7 + at_] - w[a] * w[b], T[a * 3 + b] = T[b * 3 + a] = by * o[22 + at_] - c.u[a] * c.u[b];
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) c.C[a * 3 + b] = by * o[13 + a * 3 + b] - w[a] * c.u[b];
    c.within = by * o[28];
    tell_apart(c, T);
}

/* The parts of what lies on a lattice; the middles are drawn into them. */
void lay_space(const std::vector<double>& rho)
{
    pools.resize(2 * crew.size + 1);
    for (int t = 0; t < crew.size; t++) pools[crew.size + t].clear();
    std::vector<std::vector<Flown>> made(crew.size);
    std::vector<std::vector<double>> amounts(crew.size);
    site.resize(N);
    each(N, [&](long i) { site[i] = cells[i].x, inside(site[i]); });
    runs(lattice(), [&](long from, long to, int thread)
    {
        const double low[3] = {-0.5 * even, -0.5 * even, -0.5 * even}, high[3] = {0.5 * even, 0.5 * even, 0.5 * even};
        for (long q = from; q < to; q++)
        {
            Flown o{};
            o.from = {static_cast<double>(q / (static_cast<long>(n) * n)) * even, static_cast<double>(q / n % n) * even, static_cast<double>(q % n) * even}, o.g0 = 1;
            for (int other = 0; other < 8; other++)     // and the parts of it that are seen at the other ends
            {
                Flown two = o;
                bool there = true;
                for (int a = 0; a < 3; a++) if (other >> a & 1) there &= ends[a] && o.from[a] < 0.5 * even, two.from[a] += SIDE;
                if (!there) continue;
                Solid p = Solid::box(low, high, -1);
                crop(p, two.from);
                if (p.corners) carve(p, two.from, [&](const Solid& s) { two.at = pools[crew.size + thread].put(s, crew.size + thread), two.amount = rho[q] * s.volume(), made[thread].push_back(two); }, [](auto&&...) {});
            }
        }
    });
    std::vector<Flown> gas;
    for (const auto& one : made) gas.insert(gas.end(), one.begin(), one.end());
    double all = 0;
    for (const Flown& m : gas) all += m.amount;
    amount = all / N;
    for (Flown& m : gas) m.amount /= amount;
    load.assign(N, 1.0), lift.assign(N, 0.0), leans.assign(N, Vector{0, 0, 0}), ups = leans, metric = PLAIN;
    std::vector<double> got;
    const int most = bodies.empty() ? 3 : 6;
    for (int turn = 0; turn < most; turn++)
    {
        share_out(gas, got);
        double square = 0;
        for (long k = 0; k < N; k++) for (int a = 1; a < 4; a++) square += std::pow(got[k * Flown::GOT + a] / got[k * Flown::GOT], 2) / N;
        if (square < 4e-4 * even * even || turn == most - 1) break;
        each(N, [&](long k) { for (int a = 0; a < 3; a++) site[k][a] += got[k * Flown::GOT + 1 + a] / got[k * Flown::GOT]; inside(site[k]); });
    }
    each(N, [&](long k) { load[k] = got[k * Flown::GOT]; for (int a = 0; a < 3; a++) cells[k].x[a] = site[k][a] + got[k * Flown::GOT + 1 + a] / load[k]; inside(cells[k].x); });
    divide_space(true), stale = false;
}

/* Where the parts are cut by the plane in the middle: x0 y0 x1 y1 each. */
void lines_space(std::vector<double>& edges_) const
{
    Solid s;
    for (long k = 0; k < N; k++)
    {
        const double at_ = 0.5 * SIDE - (ends[2] ? site[k][2] : wrapped(site[k][2]));
        if (std::abs(at_) > extent) continue;
        for (long e = shapes_of[k]; e < shapes_of[k + 1]; e++)
        {
            pools[shapes[e].pool].get(shapes[e], s);
            for (int f = 0; f < s.faces; f++)
            {
                if (s.of[f] == -2 && shapes_of[k + 1] - shapes_of[k] > 1) continue;         // where only the pieces of one part meet, or a wall is, which is drawn
                if (s.of[f] >= 0 && beside[k * MOST_BESIDE + s.of[f]].which < k) continue;  // the other one has it
                double found[2][2];
                int many = 0;
                for (int c = s.start[f]; c < s.start[f + 1] && many < 2; c++)
                {
                    const double *const p = s.x[s.round[c]], *const q = s.x[s.round[c + 1 < s.start[f + 1] ? c + 1 : s.start[f]]];
                    if ((p[2] > at_) == (q[2] > at_)) continue;
                    const double t = (at_ - p[2]) / (q[2] - p[2]);
                    found[many][0] = p[0] + t * (q[0] - p[0]), found[many++][1] = p[1] + t * (q[1] - p[1]);
                }
                if (many == 2) for (const auto& one : found) edges_.push_back(site[k][0] + one[0]), edges_.push_back(site[k][1] + one[1]);
            }
        }
    }
}
