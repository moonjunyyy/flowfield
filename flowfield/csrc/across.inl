// Members of Cells::Parts: a step over the net of the parts. Nothing is cut up: what the cells have to do with each other goes over the edges between them.

/* The parts move with the fluid, as `site` and `lift` move. What goes over an edge that moves at w along its normal n is, of a moment m_I of the velocities,

    rho < (v.n - w) v_I > ,

out of the one and into the other. How fast the edges move besides is the one thing that is free: so that as much goes out of every cell as comes in. An edge goes by
(z_k - z_j) / 2 |N| when the lifts change by z, so that is one equation on the net, and what it leaves for the cells to give each other is rho Theta.n: that is the pressure. */
struct Edge { double long_ = 0; Vector at{}; int twin = -1; };          // by the same number as `beside`: its middle from the site; the number of it from the other side
struct Wall { double long_; Vector at, n; int body; };                  // what is solid beside a cell; body -1: a side of the box
std::vector<Edge> across;
std::vector<std::vector<Wall>> walled;
struct Lay { std::vector<Vector> site, leans; std::vector<double> lift; Matrix metric; };      // where the edges are
std::vector<double> beyond;                     // [cells][..]: the cumulants after the second
std::vector<double> kept, first_, second_, prime, slopes_, over_, drop_;
static constexpr double CALM = 0.1;            // of what evens out a jump, where the fluid is smooth

int thirds() const { return state.ladder.order > 2 ? state.ladder.fields - state.ladder.first[3] : 0; }

/* How far the edge between k and j has gone outward from a place x about the site of k now, as `lay` has it. */
double gone(const Lay& lay, long k, int j, const Vector& x, double& steep) const
{
    double r[3] = {0, 0, 0}, N_[3] = {0, 0, 0}, far = 0, over = 0, size = 0;
    for (int a = 0; a < d; a++) r[a] = apart(a, lay.site[j][a] - lay.site[k][a]);
    for (int a = 0; a < d; a++)
    {
        double sum = 0;
        for (int b = 0; b < d; b++) sum += lay.metric[a * 3 + b] * r[b];
        far += sum * r[a] + 2 * r[a] * lay.leans[j][a], N_[a] = sum + lay.leans[j][a] - lay.leans[k][a];
    }
    for (int a = 0; a < d; a++) over += N_[a] * apart(a, site[k][a] + x[a] - lay.site[k][a]), size += N_[a] * N_[a];
    size = std::max(std::sqrt(size), 1e-6 * even), steep = size;
    return (0.5 * (far - lay.lift[j] + lay.lift[k]) - over) / size;
}

/* The edges of the parts of the plane, each with its other side, and what is solid. */
void edge_plane()
{
    across.assign(N * MOST_BESIDE, {}), walled.resize(N);
    std::vector<Vector> left_(N);
    each(N, [&](long k)
    {
        walled[k].clear();
        double open_[2] = {0, 0};
        const auto round = [&](const Polygon& q)
        {
            for (int i = 0; i < q.count; i++)
            {
                const int j = i + 1 < q.count ? i + 1 : 0;
                const double ex = q.x[j] - q.x[i], ey = q.y[j] - q.y[i], long_ = std::hypot(ex, ey), mx = 0.5 * (q.x[i] + q.x[j]), my = 0.5 * (q.y[i] + q.y[j]);
                if (!(long_ > 1e-12 * even)) continue;
                if (q.of[i] >= 0) { Edge& e = across[k * MOST_BESIDE + q.of[i]]; e.long_ += long_, e.at[0] += long_ * mx, e.at[1] += long_ * my; open_[0] += ey, open_[1] -= ex; continue; }
                const Vector n_ = {ey / long_, -ex / long_, 0};
                int body = -1;
                if (q.of[i] == -2)
                {
                    double most = -1e9;
                    const Vector there = {site[k][0] + mx + 0.02 * even * n_[0], site[k][1] + my + 0.02 * even * n_[1], 0};
                    for (std::size_t b = 0; b < bodies.size(); b++) if (const double one = deep(bodies[b], there); one > most) most = one, body = static_cast<int>(b);
                    if (most < -0.02) continue; // between two pieces of the same cell
                }
                walled[k].push_back({long_, {mx, my, 0}, n_, body}), open_[0] += ey, open_[1] -= ex;
            }
        };
        round(part[k]);
        for (const Polygon& q : more[k]) round(q);
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) if (Edge& e = across[s]; e.long_ > 0) for (int a = 0; a < 2; a++) e.at[a] /= e.long_;
        // round it all is closed, to the last digit
        const double left = std::hypot(open_[0], open_[1]);
        left_[k] = {open_[0], open_[1], 0};
    });
    twins();
    each(N, [&](long k)
    {
        Vector open_ = left_[k];
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++)      // by the length that both go by
        {
            const Edge& e = across[s];
            if (!(e.long_ > 0)) continue;
            const double size = std::hypot(beside[s].x, beside[s].y), by = (e.twin < 0 ? 0 : across[std::min<long>(s, e.twin)].long_) - e.long_;
            open_[0] += by * beside[s].x / size, open_[1] += by * beside[s].y / size;
        }
        const double left = std::hypot(open_[0], open_[1]);
        if (left < 1e-14 * even) return;
        int body = -1;
        double most = -1e9;
        for (std::size_t b = 0; b < bodies.size(); b++) if (const double one = deep(bodies[b], site[k]); one > most) most = one, body = static_cast<int>(b);
        if (!walled[k].empty()) body = walled[k][0].body;
        walled[k].push_back({left, walled[k].empty() ? Vector{0, 0, 0} : walled[k][0].at, {-open_[0] / left, -open_[1] / left, 0}, body});
    });
}
void twins()
{
    each(N, [&](long k)
    {
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++)
        {
            const long j = beside[s].which;
            if (!(across[s].long_ > 0)) continue;
            for (long t = j * MOST_BESIDE; t < j * MOST_BESIDE + besides[j]; t++) if (beside[t].which == k && across[t].long_ > 0) { across[s].twin = static_cast<int>(t); break; }
        }
    });
}

/* What the fluid is in the middle of every part, as State has it, and its slopes. */
void read_all(const std::vector<double>& q, const std::vector<double>& has)
{
    const int V = state.values;
    prime.resize(N * V), slopes_.resize(N * V * d), middle_.resize(N);
    each(N, [&](long k)
    {
        double* const is = prime.data() + k * V;
        state.read(q.data() + k * V, is);
        is[0] *= amount / has[k];
        if (d == 2) { Integrals m; m.add(part[k]); for (const Polygon& p : more[k]) m.add(p); middle_[k] = m.one > 0 ? Vector{m.x / m.one, m.y / m.one, 0} : Vector{0, 0, 0}; }
    });
    each(N, [&](long k)
    {
        Matrix m{};
        double p[MOST_VALUES][3] = {}, low[MOST_VALUES], high[MOST_VALUES];
        const double* const mine = prime.data() + k * V;
        std::copy(mine, mine + V, low), std::copy(mine, mine + V, high);
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++)
        {
            if (across[s].twin < 0) continue;
            const long j = beside[s].which;
            double r[3] = {0, 0, 0};
            for (int a = 0; a < d; a++) r[a] = apart(a, site[j][a] - site[k][a]) + middle_[j][a] - middle_[k][a];
            const double w = across[s].long_ / std::max(r[0] * r[0] + r[1] * r[1] + r[2] * r[2], 1e-6 * even * even), *const other = prime.data() + j * V;
            for (int a = 0; a < d; a++) for (int b = 0; b < d; b++) m[a * 3 + b] += w * r[a] * r[b];
            for (int v = 0; v < V; v++)
            {
                const double by = w * (other[v] - mine[v]);
                for (int a = 0; a < d; a++) p[v][a] += by * r[a];
                low[v] = std::min(low[v], other[v]), high[v] = std::max(high[v], other[v]);
            }
        }
        double* const to = slopes_.data() + k * V * d;
        std::fill(to, to + V * d, 0.0);
        if (plain_ || !above(d, m, 4e-3)) return;
        const Matrix one = inverse(d, m);
        double heat = 0;
        for (int a = 0; a < d; a++) heat += mine[1 + d + a] / d;
        for (int v = 0; v < V; v++)
        {
            double* const g = to + v * d;
            for (int a = 0; a < d; a++) for (int b = 0; b < d; b++) g[a] += one[a * 3 + b] * p[v][b];
            // no new extreme, where it is more than a ripple
            double least = 1;
            for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++)
            {
                if (across[s].twin < 0) continue;
                double step = 0;
                for (int a = 0; a < d; a++) step += g[a] * (across[s].at[a] - middle_[k][a]);
                const double room_ = step > 0 ? high[v] - mine[v] : low[v] - mine[v];
                if (std::abs(step) > std::abs(room_)) least = std::min(least, room_ / step);
            }
            const double size = scale(v, mine[0], heat), range = (high[v] - low[v]) / (0.3 * size), t = range * range / (1 + range * range);
            least = 1 - t * (1 - least);
            for (int a = 0; a < d; a++) g[a] *= least;
        }
    });
}
std::vector<Vector> middle_;                    // of every part, from its site
double scale(int v, double rho, double heat) const
{
    if (v == 0) return rho;
    if (inner && v == state.values - 1) return heat;
    return std::pow(heat, 0.5 * static_cast<double>(state.ladder.directions[v - 1].size()));
}

/* What goes over a unit of an edge of the normal n that moves at w along it, from a to b. */
void flux(const double* a, const double* b, const double* n_, double w, double rough, double* out) const
{
    const int V = state.values, F = state.ladder.fields;
    double U[2][MOST_VALUES], G[2][MOST_VALUES], fast = 0;
    const double* const is[2] = {a, b};
    for (int s = 0; s < 2; s++)
    {
        const double* const q = is[s];
        double go = -w, hot = 0;
        for (int i = 0; i < d; i++) { go += n_[i] * q[1 + i]; for (int j = 0; j < d; j++) hot += n_[i] * n_[j] * q[1 + d + at(d, std::min(i, j), std::max(i, j))]; }
        fast = std::max(fast, std::abs(go) + state.farthest() * std::sqrt(std::max(hot, 0.0)));
        const double rho = q[0];
        U[s][0] = rho, G[s][0] = rho * go;
        if (state.ladder.order == 2)
        {
            double tn[3] = {0, 0, 0};
            for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) tn[i] += n_[j] * q[1 + d + at(d, std::min(i, j), std::max(i, j))];
            for (int i = 0; i < d; i++) U[s][1 + i] = rho * q[1 + i], G[s][1 + i] = go * U[s][1 + i] + rho * tn[i];
            for (int i = 0; i < d; i++)
                for (int j = i; j < d; j++)
                {
                    const int v = 1 + d + at(d, i, j);
                    U[s][v] = rho * (q[1 + i] * q[1 + j] + q[v]), G[s][v] = go * U[s][v] + rho * (q[1 + i] * tn[j] + q[1 + j] * tn[i]);
                }
        }
        else
        {
            double m[MOST_VALUES], over[MOST_VALUES] = {};
            state.raise(q, m);
            for (int l = 0; l < d; l++)
                for (const Moments::Term& term : state.moments.over[l]) over[term.to] += n_[l] * term.share * q[1 + term.cumulant] * (term.moment < 0 ? 1.0 : m[term.moment]);
            for (int f = 0; f < F; f++) U[s][1 + f] = rho * m[f], G[s][1 + f] = rho * (over[f] - w * m[f]);
        }
        if (inner) U[s][V - 1] = rho * q[V - 1], G[s][V - 1] = go * U[s][V - 1];
    }
    for (int v = 0; v < V; v++) out[v] = 0.5 * (G[0][v] + G[1][v]) - 0.5 * fast * rough * (U[1][v] - U[0][v]);
}
void at_edge(long k, const Vector& x, double* is) const
{
    const int V = state.values;
    const double *const mine = prime.data() + k * V, *const g = slopes_.data() + k * V * d;
    for (int v = 0; v < V; v++) { is[v] = mine[v]; for (int a = 0; a < d; a++) is[v] += g[v * d + a] * (x[a] - middle_[k][a]); }
    if (!(is[0] > 0.2 * mine[0]) || !(least_of(d, is + 1 + d) > 0.02 * least_of(d, mine + 1 + d)) || (inner && !(is[V - 1] > 0.1 * mine[V - 1]))) std::copy(mine, mine + V, is);
}
/* How rough it is there: 1 where the two sides do not agree on what is between them. */
double rough_(const double* a, const double* b, long k, long j) const
{
    double most = 0;
    const double *const p = prime.data() + k * state.values, *const q = prime.data() + j * state.values, heat = 0.5 * (p[1 + d] + q[1 + d]);
    for (int v = 0; v <= d; v++)
        if (const double size = scale(v, 0.5 * (p[0] + q[0]), heat), one = std::abs(a[v] - b[v]) / (std::abs(p[v] - q[v]) + 0.05 * size); one > most) most = one;
    if (plain_) return 1;
    return CALM + (1 - CALM) * std::min(1.0, 2 * most * most / (most * most + 0.25));
}

/* What goes out of every cell in `time`, of each value, in amounts of a cell: over the edges that go `way(s)`, where they are. */
template <typename F>
void give(double time, F&& way, std::vector<double>& out, std::vector<Vector>* took)
{
    const int V = state.values;
    over_.resize(N * MOST_BESIDE * V), out.assign(N * V, 0.0);
    each(N, [&](long k)
    {
        double a[MOST_VALUES], b[MOST_VALUES];
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++)
        {
            const long j = beside[s].which;
            if (across[s].twin < 0 || j < k) continue;
            at_edge(k, across[s].at, a);
            Vector there = {0, 0, 0};
            for (int e = 0; e < d; e++) there[e] = apart(e, site[k][e] + across[s].at[e] - site[j][e]);
            at_edge(j, there, b);
            const double size = std::hypot(beside[s].x, beside[s].y, beside[s].z), n_[3] = {beside[s].x / size, beside[s].y / size, beside[s].z / size}, by = time * across[std::min<long>(s, across[s].twin)].long_ / amount;
            double* const to = over_.data() + s * V;
            flux(a, b, n_, way(k, s) / time, rough_(a, b, k, j), to);
            for (int v = 0; v < V; v++) to[v] *= by;
        }
    });
    each(N, [&](long k, int thread)
    {
        double* const sum = out.data() + k * V;
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++)
        {
            if (across[s].twin < 0) continue;
            const bool mine = beside[s].which > k;
            const double* const from = over_.data() + (mine ? s : across[s].twin) * V;
            for (int v = 0; v < V; v++) sum[v] += mine ? from[v] : -from[v];
        }
        double a[MOST_VALUES], b[MOST_VALUES], f[MOST_VALUES];
        for (const Wall& w : walled[k])
        {
            at_edge(k, w.at, a);
            Vector v_ = {0, 0, 0};
            std::copy(a, a + V, b);
            double in = 0;
            if (w.body >= 0)
            {
                v_ = surface(bodies[w.body], {site[k][0] + w.at[0], site[k][1] + w.at[1], site[k][2] + w.at[2]});
                if (const double heat = bodies[w.body].heat; !std::isnan(heat)) { for (int e = 0; e < pairs_(); e++) b[1 + d + e] = e < d ? heat : 0; if (inner) b[V - 1] = heat; }
            }
            for (int e = 0; e < d; e++) b[1 + e] = 2 * v_[e] - a[1 + e], in += v_[e] * w.n[e];
            for (int e = 0; e < state.ladder.fields; e++) if (state.ladder.directions[e].size() == 3) b[1 + e] = -a[1 + e];
            bool passes = false;
            if (w.body < 0)                     // a side of the box, and what is beyond it
            {
                const int axis = std::abs(w.n[0]) > 0.5 ? 0 : d == 2 || std::abs(w.n[1]) > 0.5 ? 1 : 2, other = axis == 0 ? 1 : 0;
                const double along_ = wrapped(site[k][other] + w.at[other]);
                for (const Door& door : sides[axis][w.n[axis] > 0].doors)
                    if (along_ >= door.from && along_ <= door.to)
                    {
                        passes = true;
                        std::fill(b, b + V, 0.0), b[0] = door.same ? a[0] : door.rho;
                        for (int e = 0; e < d; e++) b[1 + e] = door.v[e], b[1 + d + e] = door.heat;
                        if (inner) b[V - 1] = door.heat;
                        break;
                    }
            }
            flux(a, b, w.n.data(), in, 1, f);
            const double by = time * w.long_ / amount;
            if (!passes) f[0] = 0;
            for (int v = 0; v < V; v++) sum[v] += by * f[v];
            if (took && w.body >= 0) for (int e = 0; e < d; e++) (*took)[thread][e] += 0.5 * amount * by * f[1 + e];
        }
    });
}
int pairs_() const { return d * (d + 1) / 2; }

/* Where a step would leave something that no velocities have, it is gone in halves, and as smooth as it can be. */
void go_across(double time, int deep_ = 0)
{
    const std::vector<Cell> cells_ = cells;
    const std::vector<Body> bodies_ = bodies.empty() ? bodies : light_bodies();
    const std::vector<double> load_ = load, beyond_ = beyond, lift_ = lift;
    const std::vector<Vector> site_ = site, leans_ = leans, ups_ = ups, pushed_ = pushed;
    const std::vector<Matrix> longs_ = longs;
    const Matrix metric_ = metric;
    plain_ = deep_ > 0;
    if (try_across(time)) return;
    if (deep_ == 8) throw std::runtime_error("the fluid is too hot for its cells");
    cells = cells_, load = load_, beyond = beyond_, lift = lift_, site = site_, leans = leans_, ups = ups_, pushed = pushed_, longs = longs_, metric = metric_, stale = true;
    for (std::size_t b = 0; b < bodies.size(); b++) bodies[b].now = bodies_[b].now, bodies[b].v = bodies_[b].v, bodies[b].angle = bodies_[b].angle;
    for (int half = 0; half < 2; half++) go_across(0.5 * time, deep_ + 1);
    plain_ = false;
}
/* Where the fluid goes through the box the parts stay in it, and it goes through them. */
bool stands() const { return ends[0] || ends[1] || ends[2]; }
bool plain_ = false;
std::vector<Body> light_bodies() const { std::vector<Body> all; for (const Body& b : bodies) { Body one; one.about = b.about, one.now = b.now, one.v = b.v, one.angle = b.angle; all.push_back(one); } return all; }

bool try_across(double time)
{
    const int V = state.values, more_ = thirds();
    if (stale) divide(true), stale = false, edge_plane();
    if (static_cast<long>(across.size()) != N * MOST_BESIDE) edge_plane();
    if (static_cast<long>(load.size()) != N) load.assign(N, 1.0);
    beyond.resize(N * more_), kept.resize(N * V);
    each(N, [&](long k)
    {
        const Cell& c = cells[k];
        double is[MOST_VALUES] = {};
        const Matrix one = inverse(d, c.S);
        is[0] = load[k];
        for (int a = 0; a < d; a++)
        {
            is[1 + a] = c.u[a];
            for (int b = a; b < d; b++)
            {
                double sum = c.T[a * 3 + b];
                for (int e = 0; e < d; e++) for (int f = 0; f < d; f++) sum += c.C[e * 3 + a] * one[e * 3 + f] * c.C[f * 3 + b];
                is[1 + d + at(d, a, b)] = sum;
            }
        }
        for (int e = 0; e < more_; e++) is[1 + state.ladder.first[3] + e] = beyond[k * more_ + e];
        if (inner) is[V - 1] = c.within;
        state.keep(is, kept.data() + k * V, 1);
    });
    read_all(kept, room);
    std::vector<std::array<double, 3>> warmer(N);
    each(N, [&](long k) { warmer[k] = {0, 0, 0}; for (int a = 0; a < d; a++) for (int e = 0; e < d; e++) warmer[k][e] += slopes_[(k * V + 1 + d + a) * d + e] / d; });
    // where the parts go: with the fluid, and a little to their middles
    Lay was{site, leans, lift, metric}, next;
    if (!plain_) lean(warmer);
    each(N, [&](long k) { for (int a = 0; a < d; a++) site[k][a] += (stands() ? 0 : time * cells[k].u[a]) + (plain_ ? 0 : FOLLOW) * middle_[k][a]; });
    if (!plain_) lift_with();
    next = {site, leans, lift, metric};
    site = was.site;
    weigh.resize(N * MOST_BESIDE);
    std::vector<double> off_(N), steep(N * MOST_BESIDE), way(N * MOST_BESIDE), z(N, 0.0);
    each(N, [&](long k) { for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) if (across[s].twin >= 0 && beside[s].which > k) way[s] = gone(next, k, beside[s].which, across[s].at, steep[s]); });
    for (int turn_ = 0; turn_ < 1; turn_++)
    {
        give(time, [&](long, long s) { return way[s]; }, first_, nullptr);
        each(N, [&](long k)
        {
            for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++)
            {
                if (across[s].twin < 0) { weigh[s] = 0; continue; }
                const long j = beside[s].which;
                weigh[s] = 0.5 * (prime[k * V] + prime[j * V]) * across[std::min<long>(s, across[s].twin)].long_ / (2 * steep[j > k ? s : across[s].twin] * amount);
            }
        });
        each(N, [&](long k) { off_[k] = first_[k * V] - load[k]; });
        level(off_, z);
        each(N, [&](long k) { for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) if (across[s].twin >= 0 && beside[s].which > k) way[s] += (z[k] - z[beside[s].which]) / (2 * steep[s]); });
    }
    each(N, [&](long k) { next.lift[k] += z[k]; });
    give(time, [&](long, long s) { return way[s]; }, first_, &pushed);
    std::vector<double> swept(N), had = room;
    sweep(time, way, swept);
    turn(time);
    site = next.site, lift = next.lift, leans = next.leans, metric = next.metric;
    each(N, [&](long k) { if (!bodies.empty()) out(site[k], 0.1); inside(site[k]); });
    std::vector<double> wanted(N);
    each(N, [&](long k) { wanted[k] = had[k] + swept[k]; });
    make_room(wanted);
    second_.resize(N * V);
    each(N * V, [&](long q) { second_[q] = kept[q] - first_[q]; });
    // what an edge has swept is what one part is larger and the other smaller for: with that to the last digit what is even stays so
    each(N, [&](long k) { had[k] += swept[k], off_[k] = 2 * (room[k] - had[k]) + swept[k]; if (!(had[k] > 0.2 * room[k])) had[k] = room[k]; });
    each(N, [&](long k) { for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) if (across[s].twin >= 0 && beside[s].which > k) way[s] = -gone(was, k, beside[s].which, across[s].at, steep[s]); });
    sweep(time, way, swept);
    each(N, [&](long k)
    {
        off_[k] -= swept[k];
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) weigh[s] = across[s].twin >= 0 ? across[std::min<long>(s, across[s].twin)].long_ / even : 0;
    });
    level(off_, z);
    each(N, [&](long k) { for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) if (across[s].twin >= 0 && beside[s].which > k) way[s] += (z[k] - z[beside[s].which]) / even; });
    read_all(second_, had);
    give(time, [&](long, long s) { return way[s]; }, second_, &pushed);
    each(N * V, [&](long q) { kept[q] -= 0.5 * (first_[q] + second_[q]); });
    return settle_across();
}
std::vector<double> weigh;

/* The lifts for the room that every part is to have: about that, by Newton, no farther than every one keeps some. */
void make_room(const std::vector<double>& wanted)
{
    std::vector<double> off(N), old, way_(N);
    double before = 1e300, step = 1, least_before = 1;
    bool eased = false;
    trust = std::min(1.0, trust + 0.01);
    for (int turn_ = 0;; turn_++)
    {
        divide(true);
        double most = 0, square = 0, least = 1e300;
        for (long k = 0; k < N; k++) { const double e = (room[k] - wanted[k]) / wanted[k]; most = std::max(most, std::abs(e)), square += e * e, least = std::min(least, 1 + e); }
        if (fits && (most < CLOSE || turn_ > 40)) break;
        if (!fits) square = 1e300, least = 0;
        if (leaning && !eased && (turn_ > 5 || !fits || step < 0.3 || (old.empty() && least < 0.3)))      // they lean too far for there to be room for every one
        {
            eased = true, trust *= 0.3, metric = PLAIN;
            each(N, [&](long k) { leans[k] = {0, 0, 0}; if (static_cast<long>(longs.size()) == N) longs[k] = Matrix{}; });
            if (!old.empty()) lift = old;
            lift_with();
            old.clear(), step = 1, before = 1e300, least_before = 1;
            continue;
        }
        if (!fits && (old.empty() || step < 2e-3))      // the lifts of before say nothing of where they are now: from none, by which each has some room
        {
            if (turn_ > 80) throw std::runtime_error("there is no room for the cells");
            old.clear(), step = 1, before = 1e300, least_before = 1, metric = PLAIN;
            each(N, [&](long k) { lift[k] = 0, leans[k] = ups[k] = {0, 0, 0}; });
            continue;
        }
        if (!old.empty() && (!(square < before) || least < 0.2 * std::min(1.0, least_before)))
        {
            if (fits && step < 1e-3) break;
            step *= 0.5;
            each(N, [&](long k) { lift[k] = old[k] + step * way_[k]; });
            continue;
        }
        before = square, least_before = least, step = 1, old = lift;
        weigh.resize(N * MOST_BESIDE), held_.assign(N, 0.0);
        each(N, [&](long k)
        {
            off[k] = wanted[k] - room[k];
            for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) weigh[s] = beside[s].long_ / (2 * std::max(std::hypot(beside[s].x, beside[s].y, beside[s].z), 1e-6 * even));
            held_[k] = room[k] < 0.1 * wanted[k] ? 2.0 : 0.0;
        });
        level(off, way_);
        held_.clear();
        each(N, [&](long k) { lift[k] += way_[k]; });
    }
    edge_plane();
}
static constexpr double CLOSE = 2e-3;
std::vector<double> held_;                      // what hardly has an edge to be moved by goes so far and no farther

/* So much larger the parts get when their edges go `way` and the walls as they go. */
void sweep(double time, const std::vector<double>& way, std::vector<double>& out)
{
    each(N, [&](long k)
    {
        double sum = 0;
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++)
            if (across[s].twin >= 0) { const bool mine = beside[s].which > k; const long t = mine ? s : across[s].twin; sum += (mine ? 1 : -1) * across[std::min<long>(s, across[s].twin)].long_ * way[t]; }
        for (const Wall& w : walled[k])
            if (w.body >= 0) { const Vector v_ = surface(bodies[w.body], {site[k][0] + w.at[0], site[k][1] + w.at[1], site[k][2] + w.at[2]}); for (int e = 0; e < d; e++) sum += time * w.long_ * v_[e] * w.n[e]; }
        out[k] = sum;
    });
}

/* z, so that sum over the edges of weigh (z_k - z_j) is `wanted`, but for its mean. */
void level(const std::vector<double>& wanted, std::vector<double>& z)
{
    const Lightly alone(*this);
    std::vector<double> off(N), at_(N), to(N), Hto(N), one(N);
    knit([&](long s) { return weigh[s]; });
    const double over = summed([&](long k) { return wanted[k]; }) / N;
    each(N, [&](long k)
    {
        one[k] = held_.empty() ? 0 : held_[k];
        for (int s = net.from[k]; s < net.from[k + 1]; s++) one[k] += net.w[s];
        off[k] = wanted[k] - over, z[k] = 0, one[k] = one[k] > 1e-12 ? 1 / one[k] : 0, to[k] = at_[k] = one[k] * off[k];
    });
    double rz = product(off, at_);
    const double enough = 1e-10 * rz + 1e-26 * N;
    for (int turn_ = 0; turn_ < 300 && rz > enough; turn_++)
    {
        const double curve = summed([&](long k) { double sum = held_.empty() ? 0 : held_[k] * to[k]; for (int s = net.from[k]; s < net.from[k + 1]; s++) sum += net.w[s] * (to[k] - to[net.who[s]]); Hto[k] = sum; return sum * to[k]; });
        if (!(curve > 0)) break;
        const double a = rz / curve, next = summed([&](long k) { z[k] += a * to[k], off[k] -= a * Hto[k], at_[k] = one[k] * off[k]; return off[k] * at_[k]; }), b = next / rz;
        rz = next;
        each(N, [&](long k) { to[k] = at_[k] + b * to[k]; });
    }
    const double low = summed([&](long k) { return z[k]; }) / N;
    each(N, [&](long k) { z[k] -= low; });
}

/* The cells of what is kept. */
bool settle_across()
{
    const int V = state.values, more_ = thirds();
    uneven = 0;
    std::vector<char> bad(crew.size, 0);
    each(N, [&](long k, int thread)
    {
        double is[MOST_VALUES];
        state.read(kept.data() + k * V, is);
        if (!(is[0] > 0) || !(is[1 + d] > 0) || !(least_of(d, is + 1 + d) > 0) || (inner && !(is[V - 1] > 0))) bad[thread] = 1;
    });
    if (std::find(bad.begin(), bad.end(), 1) != bad.end()) return false;
    read_all(kept, room);
    each(N, [&](long k)
    {
        Cell& c = cells[k];
        double is[MOST_VALUES];
        state.read(kept.data() + k * V, is);
        load[k] = is[0];
        Integrals m;
        m.add(part[k]);
        for (const Polygon& p : more[k]) m.add(p);
        for (int a = 0; a < d; a++) c.x[a] = site[k][a] + middle_[k][a], c.u[a] = is[1 + a];
        if (m.one > 0) { const double x = m.x / m.one, y = m.y / m.one; c.S = {m.xx / m.one - x * x, m.xy / m.one - x * y, 0, m.xy / m.one - x * y, m.yy / m.one - y * y, 0, 0, 0, 0}; }
        Matrix T{};
        for (int a = 0; a < d; a++)
            for (int b = 0; b < d; b++)
            {
                T[a * 3 + b] = is[1 + d + at(d, std::min(a, b), std::max(a, b))], c.C[a * 3 + b] = 0;
                for (int e = 0; e < d; e++) c.C[a * 3 + b] += c.S[a * 3 + e] * slopes_[(k * V + 1 + b) * d + e];
            }
        tell_apart(c, T);
        for (int e = 0; e < more_; e++) beyond[k * more_ + e] = is[1 + state.ladder.first[3] + e];
        if (inner) c.within = is[V - 1];
        inside(c.x);
    });
    for (long k = 0; k < N; k++) uneven = std::max(uneven, std::abs(load[k] - 1));
    return true;
}
