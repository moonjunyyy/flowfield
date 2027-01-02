// Members of Cells::Parts: a step over the net of the parts. Nothing is cut up: what the cells have to do with each other goes over the edges between them.

/* The parts move with the fluid, as `site` and `lift` move. What goes over an edge that moves at w along its normal n is, of a moment m_I of the velocities,

    rho < (v.n - w) v_I > ,

out of the one and into the other. How fast the edges move besides is the one thing that is free: so that as much goes out of every cell as comes in. An edge goes by
(z_k - z_j) / 2 |N| when the lifts change by z, so that is one equation on the net, and what it leaves for the cells to give each other is rho Theta.n: that is the pressure. */
struct Edge { double long_ = 0; Vector at{}; int twin = -1; std::array<double, 6> lies{}; };      // by the same number as `beside`: its middle from the site; the number of it from the other side; in space its variance, as Theta is written
struct Wall { double long_; Vector at, n; int body; Vector to{}; };                  // what is solid beside a cell; body -1: a side of the box
std::vector<Edge> across;
std::vector<std::vector<Wall>> walled;
struct Lay { std::vector<Vector> site, leans; std::vector<double> lift; Matrix metric; };      // where the edges are
std::vector<double> beyond;                     // [cells][..]: the cumulants after the second
std::vector<double> kept, first_, second_, prime, slopes_, over_, drop_;
static constexpr double CALM = 0.05;            // of what evens out a jump, where the fluid is smooth

int thirds() const { return state.ladder.order > 2 ? state.ladder.fields - state.ladder.first[3] : 0; }

/* How far the edge between k and j has gone outward from a place x about the site of k now, as `lay` has it, and its normal there. */
double gone(const Lay& lay, long k, int j, const Vector& x, double& steep, double* way_) const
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
    for (int a = 0; a < 3; a++) way_[a] = N_[a] / size;
    return (0.5 * (far - lay.lift[j] + lay.lift[k]) - over) / size;
}

void edge_space(long k, Vector& left)
{
    Solid q;
    double open_[3] = {0, 0, 0};
    for (long e = shapes_of[k]; e < shapes_of[k + 1]; e++)
    {
        pools[shapes[e].pool].get(shapes[e], q);
        for (int f = 0; f < q.faces; f++)
        {
            double n_[3], mid[3] = {0, 0, 0}, all = 0, xx[6] = {};
            q.out(f, n_);
            const double twice = std::sqrt(n_[0] * n_[0] + n_[1] * n_[1] + n_[2] * n_[2]);
            if (!(twice > 1e-12 * even * even)) continue;
            const double* const o = q.x[q.round[q.start[f]]];
            for (int c = q.start[f] + 1; c + 1 < q.start[f + 1]; c++)
            {
                const double *const a = q.x[q.round[c]], *const b = q.x[q.round[c + 1]], u[3] = {a[0] - o[0], a[1] - o[1], a[2] - o[2]}, w[3] = {b[0] - o[0], b[1] - o[1], b[2] - o[2]};
                const double one = ((u[1] * w[2] - u[2] * w[1]) * n_[0] + (u[2] * w[0] - u[0] * w[2]) * n_[1] + (u[0] * w[1] - u[1] * w[0]) * n_[2]) / twice;
                all += one;
                for (int x = 0; x < 3; x++) mid[x] += one * (o[x] + a[x] + b[x]) / 3;
                for (int x = 0; x < 3; x++) for (int y = x; y < 3; y++) xx[at(3, x, y)] += one * (o[x] * o[y] + a[x] * a[y] + b[x] * b[y] + (o[x] + a[x] + b[x]) * (o[y] + a[y] + b[y])) / 12;
            }
            for (int x = 0; x < 3; x++) mid[x] /= all;
            const double size = 0.5 * twice;
            int body = -1;
            if (q.of[f] >= 0) { Edge& e_ = across[k * MOST_BESIDE + q.of[f]]; e_.long_ += size; for (int x = 0; x < 3; x++) e_.at[x] += size * mid[x]; for (int x = 0; x < 6; x++) e_.lies[x] += size * xx[x] / all; }
            else
            {
                if (q.of[f] == -2)
                {
                    double most = -1e9;
                    Vector there;
                    for (int x = 0; x < 3; x++) there[x] = site[k][x] + mid[x] + 0.02 * even * n_[x] / twice;
                    for (std::size_t b = 0; b < bodies.size(); b++) if (const double one = deep(bodies[b], there); one > most) most = one, body = static_cast<int>(b);
                    if (most < -0.02) continue;         // between two pieces of the same cell
                }
                walled[k].push_back({size, {mid[0], mid[1], mid[2]}, {n_[0] / twice, n_[1] / twice, n_[2] / twice}, body});
            }
            for (int x = 0; x < 3; x++) open_[x] += 0.5 * n_[x];
        }
    }
    for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) if (Edge& e = across[s]; e.long_ > 0) { for (int a = 0; a < 3; a++) e.at[a] /= e.long_; for (int a = 0; a < 3; a++) for (int b = a; b < 3; b++) e.lies[at(3, a, b)] = e.lies[at(3, a, b)] / e.long_ - e.at[a] * e.at[b]; }
    left = {open_[0], open_[1], open_[2]};
}
/* The edges of the parts, in space the faces, each with its other side, and what is solid. */
void edge_all()
{
    across.resize(N * MOST_BESIDE), walled.resize(N);
    std::vector<Vector> left_(N, Vector{0, 0, 0});
    each(N, [&](long k)
    {
        walled[k].clear();
        if (told(k))
        {
            for (int s = 0; s < besides[k]; s++)
            {
                const double* const t = over_card->tells.data() + (k * MOST_BESIDE + s) * NetCard::TELLS + 4;
                Edge& e = across[k * MOST_BESIDE + s] = Edge{t[0], {t[1], t[2], t[3]}, -1, {t[4], t[5], t[6], t[7], t[8], t[9]}};
                const double size = length_of(beside[k * MOST_BESIDE + s].x, beside[k * MOST_BESIDE + s].y, beside[k * MOST_BESIDE + s].z);
                left_[k][0] += e.long_ * beside[k * MOST_BESIDE + s].x / size, left_[k][1] += e.long_ * beside[k * MOST_BESIDE + s].y / size, left_[k][2] += e.long_ * beside[k * MOST_BESIDE + s].z / size;
            }
            return;
        }
        std::fill(across.begin() + k * MOST_BESIDE, across.begin() + k * MOST_BESIDE + besides[k], Edge{});
        if (d == 3) return edge_space(k, left_[k]);
        double open_[2] = {0, 0};
        const auto round = [&](const Polygon& q)
        {
            for (int i = 0; i < q.count; i++)
            {
                const int j = i + 1 < q.count ? i + 1 : 0;
                const double ex = q.x[j] - q.x[i], ey = q.y[j] - q.y[i], long_ = length_of(ex, ey), mx = 0.5 * (q.x[i] + q.x[j]), my = 0.5 * (q.y[i] + q.y[j]);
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
        const double left = length_of(open_[0], open_[1]);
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
            const double size = length_of(beside[s].x, beside[s].y, beside[s].z), by = (e.twin < 0 ? 0 : across[std::min<long>(s, e.twin)].long_) - e.long_;
            open_[0] += by * beside[s].x / size, open_[1] += by * beside[s].y / size, open_[2] += by * beside[s].z / size;
        }
        const double left = length_of(open_[0], open_[1], open_[2]);
        if (left < (over_card && over_card->single ? 1e-5 : 1e-14) * (d == 2 ? even : even * even)) return;
        int body = -1;
        double most = -1e9;
        for (std::size_t b = 0; b < bodies.size(); b++) if (const double one = deep(bodies[b], site[k]); one > most) most = one, body = static_cast<int>(b);
        if (!walled[k].empty()) body = walled[k][0].body;
        walled[k].push_back({left, walled[k].empty() ? Vector{0, 0, 0} : walled[k][0].at, {-open_[0] / left, -open_[1] / left, -open_[2] / left}, body});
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

/* The edges as a list, each once, and what of the parts goes into slopes: all that is the same as long as the parts are. */
struct Line { int k, j; double long_, n[3], to[2][3], wide[2][3]; };    // to: from the middle of the part on each side to that of the edge; wide: how far the edge reaches about it
std::vector<Line> lines;
std::vector<int> line_of, threads_from;         // by the number of `beside`: that of the line, +1, below 0 from the other side; 0: none
std::vector<double> lean_to;                    // [cells][MOST_BESIDE][d]: so much of the difference to that one is a slope
std::vector<Vector> middle_;                    // of every part, from its site
std::vector<Matrix> lies;                       // and its variance
bool strung = false;                            // whether all of this is of the parts as they are
/* The roots r of a variance that lies in `many` directions: V = sum of r r^T. */
static void roots(int many, const double* V, double (*r)[3])
{
    double left[9];
    std::copy(V, V + 9, left);
    for (int q = 0; q < many; q++)
    {
        int most = 0;
        for (int a = 1; a < 3; a++) if (left[a * 4] > left[most * 4]) most = a;
        const double root = std::sqrt(std::max(left[most * 4], 0.0));
        for (int a = 0; a < 3; a++) r[q][a] = root > 0 ? left[a * 3 + most] / root : 0;
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) left[a * 3 + b] -= r[q][a] * r[q][b];
    }
}
/* What is random and what goes one way are together what is kept, and how much of it is which depends on how large a place is: over one in which the fluid changes, its means differ by r.grad,
and that is random to the whole. So of a place that lies as the roots r do, with the cumulants k_I of the fluid in its middle, the whole has

    k_I + sum over the ways to part I into A and B of (r.grad k_A) (r.grad k_B) + (r.grad ln rho) (r.grad k_I) .

A cell has that in it; what goes over an edge has what lies along the edge. */
/* From the whole of a cell to what the fluid is in its middle. */
void in_the_middle(long k)
{
    const int V = state.values;
    double r[3][3], more_[MOST_VALUES] = {}, by[MOST_VALUES];
    double* const is = prime.data() + k * V;
    const double* const g = slopes_.data() + k * d * V;
    roots(d, lies[k].data(), r);
    for (int q = 0; q < d; q++)
    {
        for (int v = 0; v < V; v++) { by[v] = 0; for (int a = 0; a < d; a++) by[v] += r[q][a] * g[a * V + v]; }
        const double thick = by[0] / is[0];
        for (const Ladder::Parting& h : state.ladder.halves) more_[1 + h.to] += by[1 + h.parts[0]] * by[1 + h.parts[1]];
        for (int v = 1; v < V; v++) more_[v] += thick * by[v];
    }
    for (double part_ = 1; part_ > 0.1; part_ *= 0.5)
    {
        double to[MOST_VALUES];
        for (int v = 0; v < V; v++) to[v] = is[v] - part_ * more_[v];
        if (!(to[1 + d] > 0.2 * is[1 + d]) || !(least_of(d, to + 1 + d) > 0.2 * least_of(d, is + 1 + d)) || (inner && !(to[V - 1] > 0.2 * is[V - 1]))) continue;
        std::copy(to, to + V, is);
        return;
    }
}
void net_up()
{

    strung = true;
    middle_.resize(N), lies.resize(N), line_of.assign(N * MOST_BESIDE, 0), lean_to.resize(N * MOST_BESIDE * d);
    std::vector<int> from(N + 1, 0);
    each(N, [&](long k)
    {
        int count = 0;
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) count += across[s].twin >= 0 && beside[s].which > k;
        from[k + 1] = count, middle_[k] = {0, 0, 0}, lies[k] = Matrix{};
        if (told(k))
        {
            const double* const w = over_card->whole.data() + k * NetCard::WHOLE;
            middle_[k] = {w[1], w[2], w[3]}, lies[k] = {w[4], w[7], w[8], w[7], w[5], w[9], w[8], w[9], w[6]};
            return;
        }
        if (d == 3)
        {
            Contents m;
            Solid body;
            for (long e = shapes_of[k]; e < shapes_of[k + 1]; e++) pools[shapes[e].pool].get(shapes[e], body), m.add(body);
            if (!(m.one() > 0)) return;
            for (int a = 0; a < 3; a++) middle_[k][a] = m.x(a) / m.one();
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) lies[k][a * 3 + b] = m.xx(a, b) / m.one() - middle_[k][a] * middle_[k][b];
            return;
        }
        Integrals m;
        m.add(part[k]);
        for (const Polygon& p : more[k]) m.add(p);
        const double x = m.one > 0 ? m.x / m.one : 0, y = m.one > 0 ? m.y / m.one : 0;
        middle_[k] = {x, y, 0};
        if (m.one > 0) lies[k] = {m.xx / m.one - x * x, m.xy / m.one - x * y, 0, m.xy / m.one - x * y, m.yy / m.one - y * y, 0, 0, 0, 0};
    });
    for (long k = 0; k < N; k++) from[k + 1] += from[k];
    lines.resize(from[N]);
    each(N, [&](long k)
    {
        int e = from[k];
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++)
        {
            const int j = beside[s].which;
            if (across[s].twin < 0 || j < k) continue;
            Line& o = lines[e];
            const double size = length_of(beside[s].x, beside[s].y, beside[s].z);
            o.k = static_cast<int>(k), o.j = j, o.long_ = across[s].long_, o.n[0] = beside[s].x / size, o.n[1] = beside[s].y / size, o.n[2] = beside[s].z / size;
            for (int a = 0; a < 3; a++) o.to[0][a] = a < d ? across[s].at[a] - middle_[k][a] : 0, o.to[1][a] = a < d ? apart(a, site[k][a] + across[s].at[a] - site[j][a]) - middle_[j][a] : 0;
            if (d == 2) { const double half = o.long_ / std::sqrt(12.0); o.wide[0][0] = -half * o.n[1], o.wide[0][1] = half * o.n[0], o.wide[0][2] = 0; }
            else
            {
                const std::array<double, 6>& v = across[s].lies;
                const double whole[9] = {v[0], v[3], v[4], v[3], v[1], v[5], v[4], v[5], v[2]};
                roots(2, whole, o.wide);
            }
            line_of[s] = e + 1, line_of[across[s].twin] = -(e + 1), e++;
        }
    });
    each(N, [&](long k)
    {
        Matrix m{};
        double* const to = lean_to.data() + k * MOST_BESIDE * d;
        for (int s = 0; s < besides[k]; s++)
        {
            const int e = line_of[k * MOST_BESIDE + s];
            if (!e) continue;
            const Line& o = lines[std::abs(e) - 1];
            const double sign = e > 0 ? 1 : -1;
            double r[3] = {0, 0, 0}, square = 0;
            for (int a = 0; a < d; a++) r[a] = sign * (o.to[0][a] - o.to[1][a]), square += r[a] * r[a];
            const double w = o.long_ / std::max(square, 1e-6 * even * even);
            for (int a = 0; a < d; a++) { to[s * d + a] = w * r[a]; for (int b = 0; b < d; b++) m[a * 3 + b] += w * r[a] * r[b]; }
        }
        for (Wall& w : walled[k])               // at a wall the fluid goes as that does, and nothing else of it changes toward it
        {
            w.to = {0, 0, 0};
            if (w.body < 0) continue;
            double way_ = 0;
            for (int a = 0; a < d; a++) way_ += w.n[a] * (w.at[a] - middle_[k][a]);
            if (!(way_ > 0.05 * even)) continue;
            const double weight_ = w.long_ / (way_ * way_);
            for (int a = 0; a < d; a++) { w.to[a] = weight_ * way_ * w.n[a]; for (int b = 0; b < d; b++) m[a * 3 + b] += w.to[a] * way_ * w.n[b]; }
        }
        const bool fine_ = above(d, m, 4e-3);
        const Matrix one = fine_ ? inverse(d, m) : Matrix{};
        for (int s = 0; s < besides[k]; s++)
        {
            double r[3] = {0, 0, 0};
            for (int a = 0; a < d; a++) for (int b = 0; b < d; b++) r[a] += one[a * 3 + b] * to[s * d + b];
            for (int a = 0; a < d; a++) to[s * d + a] = r[a];
        }
        for (Wall& w : walled[k])
        {
            Vector r = {0, 0, 0};
            for (int a = 0; a < d; a++) for (int b = 0; b < d; b++) r[a] += one[a * 3 + b] * w.to[b];
            w.to = r;
        }
    });
    if (over_card) lay_net();
}
/* Whether the card has told what the part of a cell is: of all that are not beside what is solid. */
bool told(long k) const { return bare && !close_[k]; }
bool bare = false;                              // `part` and `shapes` have only the cells that are beside what is solid
std::vector<char> close_;
std::vector<double> masses, means, walls_to;    // what the edges give each other of the amount, where the rest of it is on the card
std::vector<long> walls_from;
/* The parts as divide(true) makes them, on the card; those beside what is solid are cut out of the same planes here. */
void divide_on_net()
{
    reach = std::max(reach, 1.2 * even);
    double low[3] = {0, 0, 0}, high[3] = {SIDE, SIDE, SIDE}, box_ = 1;
    for (int a = 0; a < d; a++)
    {
        if (ends[a]) low[a] = sides[a][0].open ? sides[a][0].at : 0.0, high[a] = sides[a][1].open ? sides[a][1].at : SIDE;
        box_ *= high[a] - low[a];
    }
    NetCard& c = *over_card;
    sort(site, 1.25 * even);
    c.sites(site, order, bins, along, ends);
    const double wide = std::min((d == 2 ? 7 : 5) * even, 0.499 * SIDE), nothing = std::pow(even, d);
    for (int again = 0;; again++)
    {
        c.divide(lift, leans, metric, reach, wide, low, high);
        double all = 0;
        extent = 0;
        for (long k = 0; k < N; k++) all += c.whole[k * NetCard::WHOLE], extent = std::max(extent, std::abs(c.whole[k * NetCard::WHOLE + 10]));
        extent = std::min(extent, (d == 2 ? 7 : 5) * even);
        fits = all / box_ - 1 < c.tolerance;
        if (fits || again == 5) break;
        reach = std::min(1.6 * reach, 9 * even);
    }
    besides.resize(N), beside.resize(N * MOST_BESIDE), close_.assign(N, 0), room.resize(N);
    bare = true;
    std::vector<std::vector<Shape>> made(d == 3 ? N : 0);
    if (d == 2) part.resize(N), more.resize(N);
    else { pools.resize(2 * crew.size + 1); for (int t = 0; t < crew.size; t++) pools[t].clear(); }
    std::vector<char> lost(crew.size, 0);
    each(N, [&](long k, int thread)
    {
        const double* const w = c.whole.data() + k * NetCard::WHOLE;
        Beside* const mine = beside.data() + k * MOST_BESIDE;
        besides[k] = c.few[k], room[k] = std::max(w[0], 1e-2 * nothing);
        for (int s = 0; s < besides[k]; s++) { const double* const t = c.tells.data() + (k * MOST_BESIDE + s) * NetCard::TELLS; mine[s] = {c.who[k * MOST_BESIDE + s], t[0], t[1], t[2], t[4], t[3]}; }
        bool near_ = w[10] < 0 || !besides[k];
        for (const Body& b : bodies) near_ = near_ || deep(b, site[k]) > -std::abs(w[10]) / even - 1.5;
        if (d == 2) part[k].count = 0, more[k].clear();
        if (!near_) return;
        close_[k] = 1;
        const int known = besides[k];
        if (d == 2)
        {
            Cut_ cuts[MOST_BESIDE];
            Polygon p = Polygon::square(wide, -1);
            crop(p, site[k]);
            for (int s = 0; s < known; s++) cuts[s] = {mine[s].which, mine[s].x, mine[s].y, mine[s].off};
            for (int s = 0; s < known; s++) p.cut(cuts[s].x, cuts[s].y, cuts[s].off, s);
            if (!finish_part(k, p, cuts)) lost[thread] = 1;
            return;
        }
        const double low_[3] = {-wide, -wide, -wide}, high_[3] = {wide, wide, wide};
        Solid p = Solid::box(low_, high_, -1);
        crop(p, site[k]);
        for (int s = 0; s < known && p.corners; s++) { const double n_[3] = {mine[s].x, mine[s].y, mine[s].z}; p.cut(n_, mine[s].off, s), mine[s].long_ = 0; }
        double volume = 0;
        const auto keep = [&](const Solid& q)
        {
            const double one = q.volume();
            if (!(one > 1e-9 * nothing)) return;
            volume += one;
            for (int f = 0; f < q.faces; f++) if (q.of[f] >= 0) mine[q.of[f]].long_ += q.area(f);
            made[k].push_back(pools[thread].put(q, thread));
        };
        if (p.corners) { if (bodies.empty()) keep(p); else carve(p, site[k], keep, [](auto&&...) {}); }
        room[k] = std::max(volume, 1e-2 * nothing);
    });
    if (std::find(lost.begin(), lost.end(), 1) != lost.end()) throw std::runtime_error("a cell has too many beside it");
    if (d == 2) return;
    shapes.clear(), shapes_of.assign(1, 0);
    for (const auto& one : made) shapes.insert(shapes.end(), one.begin(), one.end()), shapes_of.push_back(static_cast<long>(shapes.size()));
}
void lay_net()
{
    const long all_ = static_cast<long>(lines.size());
    std::vector<std::int32_t> ends_(2 * all_), from(N + 1, 0), at_wall(N + 1, 0);
    std::vector<double> is(all_ * NetCard::LINE), roots_(N * d * 3);
    each(all_, [&](long e)
    {
        const Line& o = lines[e];
        double* const to = is.data() + e * NetCard::LINE;
        ends_[2 * e] = o.k, ends_[2 * e + 1] = o.j, to[0] = o.long_;
        for (int a = 0; a < 3; a++) to[1 + a] = o.n[a], to[4 + a] = o.to[0][a], to[7 + a] = o.to[1][a], to[10 + a] = o.wide[0][a], to[13 + a] = d == 3 ? o.wide[1][a] : 0;
    });
    for (long k = 0; k < N; k++)
    {
        int count = 0;
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) count += line_of[s] != 0;
        from[k + 1] = from[k] + count, at_wall[k + 1] = at_wall[k] + static_cast<std::int32_t>(walled[k].size());
    }
    std::vector<std::int32_t> who(from[N]), which(from[N]);
    std::vector<double> by(static_cast<long>(from[N]) * d);
    each(N, [&](long k)
    {
        long to = from[k];
        for (int s = 0; s < besides[k]; s++)
        {
            const long q = k * MOST_BESIDE + s;
            if (!line_of[q]) continue;
            who[to] = beside[q].which, which[to] = line_of[q];
            for (int a = 0; a < d; a++) by[to * d + a] = lean_to[q * d + a];
            to++;
        }
        double r[3][3];
        roots(d, lies[k].data(), r);
        for (int q = 0; q < d; q++) for (int a = 0; a < 3; a++) roots_[(k * d + q) * 3 + a] = r[q][a];
    });
    walls_from.assign(at_wall.begin(), at_wall.end());
    over_card->net(ends_, is, from, who, which, by, roots_, at_wall);
}
void read_on_card()
{
    walls_to.assign(walls_from[N] * NetCard::WALL, 0.0);
    each(N, [&](long k)
    {
        for (std::size_t i = 0; i < walled[k].size(); i++)
        {
            const Wall& w = walled[k][i];
            double* const to = walls_to.data() + (walls_from[k] + static_cast<long>(i)) * NetCard::WALL;
            to[6] = -1;
            for (int a = 0; a < 3; a++) to[3 + a] = prime[k * state.values + 1 + std::min(a, d - 1)];       // as if it were not there
            if (w.body < 0 || (w.to[0] == 0 && w.to[1] == 0 && w.to[2] == 0)) continue;
            const Vector v_ = surface(bodies[w.body], {site[k][0] + w.at[0], site[k][1] + w.at[1], site[k][2] + w.at[2]});
            for (int a = 0; a < 3; a++) to[a] = w.to[a], to[3 + a] = v_[a];
            if (!std::isnan(bodies[w.body].heat)) to[6] = bodies[w.body].heat;
        }
    });
    over_card->read(prime, slopes_, walls_to, plain_, leaning || walls_from[N] > 0);
}
/* Of the amount alone: what goes over an edge, and how much less for each length farther. */
double gives(long e) const { return over_card ? masses[e] : over_[e * state.values]; }
double gives_less(long e) const { return over_card ? means[e] : mean_[e * state.values]; }

/* What the fluid is in the middle of every part, as State has it, and its slopes: of the values `from` .. `to`. */
void read_all(const std::vector<double>& q, const std::vector<double>& has, int from = 0, int to = 0)
{
    const int V = state.values;
    if (!to) to = V;
    prime.resize(N * V), slopes_.resize(N * d * V);
    each(N, [&](long k) { double* const is = prime.data() + k * V; state.read(q.data() + k * V, is), is[0] *= amount / has[k]; });
    if (over_card && from == 0 && to == V) return read_on_card();
    each(N, [&](long k)
    {
        double low[MOST_VALUES], high[MOST_VALUES], least[MOST_VALUES], size[MOST_VALUES];
        const double *const mine = prime.data() + k * V, *const by = lean_to.data() + k * MOST_BESIDE * d;
        double* const g = slopes_.data() + k * d * V;
        std::fill(g, g + d * V, 0.0);
        if (plain_) return;
        std::copy(mine, mine + V, low), std::copy(mine, mine + V, high);
        for (int s = 0; s < besides[k]; s++)
        {
            const int e = line_of[k * MOST_BESIDE + s];
            if (!e) continue;
            const double* const other = prime.data() + static_cast<long>(beside[k * MOST_BESIDE + s].which) * V;
            for (int a = 0; a < d; a++)
            {
                const double w = by[s * d + a];
                double* const to_ = g + a * V;
                for (int v = from; v < to; v++) to_[v] += w * (other[v] - mine[v]);
            }
            for (int v = from; v < to; v++) low[v] = other[v] < low[v] ? other[v] : low[v], high[v] = other[v] > high[v] ? other[v] : high[v];
        }
        for (const Wall& w : walled[k])
        {
            if (w.body < 0 || (w.to[0] == 0 && w.to[1] == 0 && w.to[2] == 0)) continue;
            const Vector v_ = surface(bodies[w.body], {site[k][0] + w.at[0], site[k][1] + w.at[1], site[k][2] + w.at[2]});
            for (int v = 1; v <= d; v++)
            {
                for (int a = 0; a < d; a++) g[a * V + v] += w.to[a] * (v_[v - 1] - mine[v]);
                low[v] = std::min(low[v], v_[v - 1]), high[v] = std::max(high[v], v_[v - 1]);
            }
            if (const double warm = bodies[w.body].heat; !std::isnan(warm))
                for (int v = 1 + d; v < V; v++)
                {
                    if (v < from || v >= to || !(v <= 2 * d || (inner && v == V - 1))) continue;
                    for (int a = 0; a < d; a++) g[a * V + v] += w.to[a] * (warm - mine[v]);
                    low[v] = std::min(low[v], warm), high[v] = std::max(high[v], warm);
                }
        }
        // no new extreme, where it is more than a ripple
        double heat = 0;
        for (int a = 0; a < d; a++) heat += mine[1 + d + a] / d;
        scales(mine[0], heat, size);
        double most = 0;
        for (int v = from; v < to; v++) { const double range = (high[v] - low[v]) / (0.3 * size[v]); least[v] = 1, size[v] = range * range / (1 + range * range), most = size[v] > most ? size[v] : most; }
        if (most < 1e-3) return;
        for (int s = 0; s < besides[k]; s++)
        {
            const int e = line_of[k * MOST_BESIDE + s];
            if (!e) continue;
            const double* const x = lines[std::abs(e) - 1].to[e > 0 ? 0 : 1];
            for (int v = from; v < to; v++)
            {
                double step = 0;
                for (int a = 0; a < d; a++) step += g[a * V + v] * x[a];
                const double room_ = step > 0 ? high[v] - mine[v] : low[v] - mine[v], part_ = std::abs(room_) / (std::abs(step) + 1e-300);
                least[v] = part_ < least[v] ? part_ : least[v];
            }
        }
        for (int a = 0; a < d; a++) for (int v = from; v < to; v++) g[a * V + v] *= 1 - size[v] * (1 - least[v]);
    });
    if (!plain_ && from == 0 && to == V) each(N, [&](long k) { in_the_middle(k); });
}
/* How large each value is taken to be, of a gas that is so dense and so warm. */
void scales(double rho, double heat, double* to) const
{
    const double root = std::sqrt(std::max(heat, 0.0)), powers[5] = {1, root, heat, heat * root, heat * heat};
    to[0] = rho;
    for (int f = 0; f < state.ladder.fields; f++) to[1 + f] = powers[state.ladder.directions[f].size()];
    if (inner) to[state.values - 1] = heat;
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
    const double *const mine = prime.data() + k * V, *const g = slopes_.data() + k * d * V;
    std::copy(mine, mine + V, is);
    for (int a = 0; a < d; a++) for (int v = 0; v < V; v++) is[v] += g[a * V + v] * (x[a] - middle_[k][a]);
    if (!(is[0] > 0.2 * mine[0]) || !(is[1 + d] > 0) || !(least_of(d, is + 1 + d) > 0.02 * least_of(d, mine + 1 + d)) || (inner && !(is[V - 1] > 0.1 * mine[V - 1]))) std::copy(mine, mine + V, is);
}

/* What goes over every edge in `time`, while it goes `way`, from the one to the other: over_, in amounts of a cell; and so much less for each length that it goes farther: mean_. */
std::vector<double> mean_;
std::vector<std::array<double, 2>> turns;       // an edge turns, too: so much farther than its middle goes what lies a root of its variance (wide) from that, and there the fluid is another
void give(double time, const std::vector<double>& way)
{
    const int V = state.values;
    const long all_ = static_cast<long>(lines.size());
    if (over_card)
    {
        std::vector<double> round_(2 * all_);
        for (long e = 0; e < all_; e++) for (int r = 0; r < 2; r++) round_[2 * e + r] = r < d - 1 ? turns[e][r] : 0;
        return over_card->give(time, amount, plain_ ? 1.0 : CALM, way, round_, masses, means);
    }
    over_.resize(all_ * V), mean_.resize(all_ * V);
    const Kernels& k_ = kernels();
    const double far = state.farthest();
    runs(all_, [&](long from, long to)
    {
        Edges e;
        for (; from < to; from += Edges::SOME)
        {
            const int some = static_cast<int>(std::min<long>(Edges::SOME, to - from));
            for (int q = 0; q < some; q++)
            {
                const Line& o = lines[from + q];
                for (int a = 0; a < 3; a++) e.n[a][q] = o.n[a];
                e.w[q] = way[from + q] / time;
                const int who[2] = {o.k, o.j};
                for (int s = 0; s < 2; s++)
                {
                    const double *const is = prime.data() + static_cast<long>(who[s]) * V, *const g = slopes_.data() + static_cast<long>(who[s]) * d * V, *const x = o.to[s];
                    if (d == 2) for (int v = 0; v < V; v++) e.is[s][v][q] = is[v], e.by[s][v][q] = g[v] * x[0] + g[V + v] * x[1];
                    else for (int v = 0; v < V; v++) e.is[s][v][q] = is[v], e.by[s][v][q] = g[v] * x[0] + g[V + v] * x[1] + g[2 * V + v] * x[2];
                }
            }
            if (!plain_)
                for (int s = 0; s < 2; s++)
                    for (int r = 0; r < d - 1; r++)
                    {
                        alignas(64) double by[Edges::MOST][Edges::SOME];
                        for (int q = 0; q < some; q++)
                        {
                            const Line& o = lines[from + q];
                            const double *const g = slopes_.data() + static_cast<long>(s ? o.j : o.k) * d * V, *const x = o.wide[r];
                            if (d == 2) for (int v = 0; v < V; v++) by[v][q] = g[v] * x[0] + g[V + v] * x[1];
                            else for (int v = 0; v < V; v++) by[v][q] = g[v] * x[0] + g[V + v] * x[1] + g[2 * V + v] * x[2];
                        }
                        for (const Ladder::Parting& h : state.ladder.halves)
                        {
                            double* const to_ = e.by[s][1 + h.to];
                            const double *const a = by[1 + h.parts[0]], *const b = by[1 + h.parts[1]];
#pragma omp simd
                            for (int q = 0; q < some; q++) to_[q] += a[q] * b[q];
                        }
                        for (int v = V - 1; v > 0; v--)
#pragma omp simd
                            for (int q = 0; q < some; q++) e.by[s][v][q] += by[0][q] / e.is[s][0][q] * by[v][q];
                    }
            k_.over(state.ladder, state.moments, inner > 0, far, plain_ ? 1.0 : CALM, e, some);
            for (int q = 0; q < some; q++)
            {
                const double by = lines[from + q].long_ / amount;
                double *const o = over_.data() + (from + q) * V, *const m = mean_.data() + (from + q) * V;
                for (int v = 0; v < V; v++) o[v] = time * by * e.out[v][q], m[v] = by * e.mean[v][q];
                if (plain_) continue;
                const Line& l = lines[from + q];
                for (int r = 0; r < d - 1; r++)
                {
                    const double turn_ = turns[from + q][r];
                    if (std::abs(turn_) < 1e-9 * even) continue;
                    for (int s = 0; s < 2; s++)
                    {
                        double up[MOST_VALUES], low[MOST_VALUES], U[2][MOST_VALUES];
                        const double* const g = slopes_.data() + static_cast<long>(s ? l.j : l.k) * d * V;
                        for (int v = 0; v < V; v++) { double more__ = 0; for (int a = 0; a < d; a++) more__ += l.wide[r][a] * g[a * V + v]; up[v] = e.by[s][v][q] + more__, low[v] = e.by[s][v][q] - more__; }
                        state.keep(up, U[0], 1), state.keep(low, U[1], 1);
                        for (int v = 0; v < V; v++) o[v] -= 0.25 * by * turn_ * (U[0][v] - U[1][v]);
                    }
                }
            }
        }
    });
}
/* And what goes out of every cell over all its edges, and into what is solid or beyond the box: added to `out`. */
void gather_edges(std::vector<double>& out, const std::vector<double>* farther = nullptr)
{
    const int V = state.values;
    if (over_card)
    {
        std::vector<double> got;
        over_card->gather(farther, got);
        return each(N, [&](long k)
        {
            double one = 0;                     // the amount to the last digit, whatever the card's numbers are
            for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) if (const int e = line_of[s]) { const long q = std::abs(e) - 1; one += (e > 0 ? 1 : -1) * (masses[q] - (farther ? (*farther)[q] * means[q] : 0.0)); }
            got[k * V] = one;
            for (int v = 0; v < V; v++) out[k * V + v] += got[k * V + v];
        });
    }
    each(N, [&](long k)
    {
        double* const sum = out.data() + k * V;
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++)
        {
            const int e = line_of[s];
            if (!e) continue;
            const double *const from = over_.data() + static_cast<long>(std::abs(e) - 1) * V, sign = e > 0 ? 1 : -1;
            for (int v = 0; v < V; v++) sum[v] += sign * from[v];
        }
    });
}
/* What goes over a unit of a wall of the normal n that goes with v: of the velocities that run into it every one comes back as it came, turned round about v, or, where the wall has a heat,
as warm as that. So it is twice what the half of a Gaussian that runs into it brings. f: has what is after the second moments. */
void thrown_back(const double* is, const double* n_, const Vector& v, double heat, double* f) const
{
    const int V = state.values;
    double a = 0, s2 = 0, tn[3] = {0, 0, 0}, u[3] = {0, 0, 0}, P[3] = {0, 0, 0};
    const auto T = [&](int i, int j) { return is[1 + d + at(d, std::min(i, j), std::max(i, j))]; };
    for (int i = 0; i < d; i++) u[i] = is[1 + i] - v[i], a += n_[i] * u[i];
    for (int i = 0; i < d; i++) { for (int j = 0; j < d; j++) tn[i] += n_[j] * T(i, j); s2 += n_[i] * tn[i]; }
    const double s = std::sqrt(std::max(s2, 1e-300)), x = a / s, under = 0.5 * std::erfc(-x / M_SQRT2), bell = std::exp(-0.5 * x * x) / std::sqrt(2 * M_PI);
    const double one = a * under + s * bell, two = (a * a + s2) * under + a * s * bell, three = a * two + 2 * s2 * one;      // of v.n, its square and its cube, where it is above 0
    const double rho = is[0];
    const bool warm = !std::isnan(heat);
    // a velocity is u + (v.n - a) tn / s2 and what is spread besides
    for (int i = 0; i < d; i++) P[i] = (u[i] - a * tn[i] / s2) * one + tn[i] / s2 * two;
    f[0] = 0;
    if (!warm) for (int i = 0; i < d; i++) P[i] *= 2;
    else for (int i = 0; i < d; i++) P[i] += n_[i] * one * std::sqrt(0.5 * M_PI * heat);
    for (int i = 0; i < d; i++) f[1 + i] = rho * P[i];
    for (int i = 0; i < d; i++)
        for (int j = i; j < d; j++)
        {
            double sum = v[i] * P[j] + v[j] * P[i];
            if (warm)
            {
                const double A = u[i] - a * tn[i] / s2, B = u[j] - a * tn[j] / s2, p = tn[i] / s2, q = tn[j] / s2;
                sum += (A * B + T(i, j) - tn[i] * tn[j] / s2) * one + (A * q + B * p) * two + p * q * three - one * heat * ((i == j) + n_[i] * n_[j]);
            }
            f[1 + d + at(d, i, j)] = rho * sum;
        }
    if (inner) f[V - 1] = warm ? rho * one * (is[V - 1] - heat) : 0;
}
/* Out of the cells beside what is solid, and through the sides that are open. As much comes in there as goes out, where it is to be the same: `same` tells of what has to be made even. */
void give_walls(double time, std::vector<double>& out)
{
    const int V = state.values;
    out.assign(N * V, 0.0);
    std::vector<std::array<double, 2>> through(crew.size, {0, 0});      // at sides that are to let in as much as they let out: out, in
    const auto one = [&](long k, const Wall& w, double* f, bool& same)
    {
        double a[MOST_VALUES], b[MOST_VALUES];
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
        same = false;
        if (w.body < 0)                     // a side of the box, and what is beyond it
        {
            const int axis = std::abs(w.n[0]) > 0.5 ? 0 : d == 2 || std::abs(w.n[1]) > 0.5 ? 1 : 2, other = axis == 0 ? 1 : 0;
            const double along_ = wrapped(site[k][other] + w.at[other]);
            for (const Door& door : sides[axis][w.n[axis] > 0].doors)
                if (along_ >= door.from && along_ <= door.to)
                {
                    passes = true, same = door.same;
                    std::fill(b, b + V, 0.0), b[0] = door.rho;
                    for (int e = 0; e < d; e++) b[1 + e] = door.v[e], b[1 + d + e] = door.heat;
                    if (inner) b[V - 1] = door.heat;
                    break;
                }
        }
        flux(a, b, w.n.data(), in, 1, f);
        const double by = time * w.long_ / amount;
        if (!passes) thrown_back(a, w.n.data(), v_, w.body >= 0 ? bodies[w.body].heat : std::nan(""), f);
        for (int v = 0; v < V; v++) f[v] *= by;
    };
    each(N, [&](long k, int thread)
    {
        double f[MOST_VALUES];
        bool same;
        for (const Wall& w : walled[k])
        {
            one(k, w, f, same);
            double* const sum = out.data() + k * V;
            for (int v = 0; v < V; v++) sum[v] += f[v];
            if (same) through[thread][f[0] < 0] += std::abs(f[0]);
            if (w.body >= 0) for (int e = 0; e < d; e++) pushed[thread][e] += 0.5 * amount * f[1 + e];
        }
    });
    double goes = 0, comes = 0;
    for (const auto& t : through) goes += t[0], comes += t[1];
    if (!(goes + comes > 0)) return;
    // what comes in is of the gas outside: more or less of that
    const double more_ = goes - comes;
    double room_ = 0;
    std::vector<std::array<double, 2>> sums_(crew.size, {0, 0});
    each(N, [&](long k, int thread) { double f[MOST_VALUES]; bool same; for (const Wall& w : walled[k]) { one(k, w, f, same); if (same && f[0] < 0) sums_[thread][0] += w.long_; if (same) sums_[thread][1] += w.long_; } });
    double entry = 0;
    for (const auto& t : sums_) entry += t[0], room_ += t[1];
    each(N, [&](long k)
    {
        double f[MOST_VALUES], b[MOST_VALUES] = {}, kept_[MOST_VALUES];
        bool same;
        for (const Wall& w : walled[k])
        {
            one(k, w, f, same);
            if (!same || (entry > 0 && !(f[0] < 0))) continue;
            const int axis = std::abs(w.n[0]) > 0.5 ? 0 : d == 2 || std::abs(w.n[1]) > 0.5 ? 1 : 2, other = axis == 0 ? 1 : 0;
            const double along_ = wrapped(site[k][other] + w.at[other]), share_ = more_ * w.long_ / (entry > 0 ? entry : room_);
            for (const Door& door : sides[axis][w.n[axis] > 0].doors)
                if (along_ >= door.from && along_ <= door.to)
                {
                    b[0] = 1;
                    for (int e = 0; e < d; e++) b[1 + e] = door.v[e], b[1 + d + e] = door.heat;
                    if (inner) b[V - 1] = door.heat;
                    break;
                }
            state.keep(b, kept_, 1);
            for (int v = 0; v < V; v++) out[k * V + v] -= share_ * kept_[v];
        }
    });
}
int pairs_() const { return d * (d + 1) / 2; }

/* Where a step would leave something that no velocities have, it is gone in halves, and as smooth as it can be. Where a wall comes over a cell that one has no edge left to give anything over:
in such a step what has flown is dealt out anew (plane.inl, space.inl). */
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
    cells = cells_, load = load_, beyond = beyond_, lift = lift_, site = site_, leans = leans_, ups = ups_, pushed = pushed_, longs = longs_, metric = metric_, stale = true;
    for (std::size_t b = 0; b < bodies.size(); b++) bodies[b].now = bodies_[b].now, bodies[b].v = bodies_[b].v, bodies[b].angle = bodies_[b].angle;
    if (deep_ == 3 || std::any_of(bodies.begin(), bodies.end(), [](const Body& b) { return b.spin != 0 || b.v[0] != 0 || b.v[1] != 0 || b.v[2] != 0; }))
    {
        nets = plain_ = false;
        if (d == 2) go_plane(time), load.assign(N, 1.0);
        else go_space(time);
        nets = true, strung = false, aimed.assign(N, 0.0), again_++;
        return;
    }
    for (int half = 0; half < 2; half++) go_across(0.5 * time, deep_ + 1);
    plain_ = false;
}
/* Where the fluid goes through the box the parts stay in it, and it goes through them. */
bool stands() const { return ends[0] || ends[1] || ends[2]; }
bool plain_ = false;
long again_ = 0;                                // how many steps were dealt out anew
std::vector<Body> light_bodies() const { std::vector<Body> all; for (const Body& b : bodies) { Body one; one.about = b.about, one.now = b.now, one.v = b.v, one.angle = b.angle; all.push_back(one); } return all; }

bool try_across(double time)
{
    const int V = state.values, more_ = thirds();
    if (stale || !strung) { if (over_card) divide_on_net(), stale = false; else divide_all(); edge_all(), net_up(); }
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
    each(N, [&](long k) { warmer[k] = {0, 0, 0}; for (int a = 0; a < d; a++) for (int e = 0; e < d; e++) warmer[k][e] += slopes_[(k * d + e) * V + 1 + d + a] / d; });
    // where the parts go: with the fluid, and a little to their middles
    Lay was{site, leans, lift, metric}, next;
    const bool leans_ = !plain_ && (leaning || leaned) && turned++ % 2 == 0;      // how they lie follows slowly: every other step
    if (leans_) lean(warmer);
    each(N, [&](long k) { for (int a = 0; a < d; a++) site[k][a] += (stands() ? 0 : time * cells[k].u[a]) + (plain_ ? 0 : FOLLOW) * middle_[k][a]; });
    if (leans_) lift_with();
    next = {site, leans, lift, metric};
    site = was.site;
    const long all_ = static_cast<long>(lines.size());
    std::vector<double> off_(N), steep(all_), way(all_), z(N, 0.0), walls_;
    const auto ways = [&](const Lay& lay, double sign) { way.resize(lines.size()), steep.resize(lines.size()), turns.resize(lines.size());
        each(N, [&](long k)
        {
            for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++)
                if (const int e = line_of[s]; e > 0)
                {
                    double n_[3];
                    way[e - 1] = sign * gone(lay, k, lines[e - 1].j, across[s].at, steep[e - 1], n_);
                    for (int r = 0; r < d - 1; r++) { turns[e - 1][r] = 0; for (int a = 0; a < d; a++) turns[e - 1][r] -= sign * n_[a] * lines[e - 1].wide[r][a]; }
                }
        });
    };
    ways(next, 1);
    give(time, way), give_walls(time, first_);
    if (static_cast<long>(aimed.size()) != N) aimed.assign(N, 0.0);
    each(N, [&](long k) { off_[k] = first_[k * V] - load[k] - aimed[k]; for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) if (const int e = line_of[s]) off_[k] += (e > 0 ? 1 : -1) * gives(std::abs(e) - 1); });
    if (static_cast<long>(rose.size()) == N && rose_in > 0) each(N, [&](long k) { z[k] = rose[k] * time / rose_in; });
    level_lines(off_, z, 1e-6, [&](long e) { return gives_less(e) / (2 * steep[e]); });
    std::vector<double> farther(over_card ? lines.size() : 0);
    each(static_cast<long>(lines.size()), [&](long e)
    {
        const double more__ = (z[lines[e].k] - z[lines[e].j]) / (2 * steep[e]);
        way[e] += more__;
        if (over_card) { farther[e] = more__; return; }
        for (int v = 0; v < V; v++) over_[e * V + v] -= more__ * mean_[e * V + v];
    });
    gather_edges(first_, over_card ? &farther : nullptr);
    each(N, [&](long k) { next.lift[k] += z[k]; });
    rose = z, rose_in = time;
    std::vector<double> swept(N), had = room;
    sweep(time, way, swept);
    turn(time);
    site = next.site, lift = next.lift, leans = next.leans, metric = next.metric;
    each(N, [&](long k) { if (!bodies.empty()) out(site[k], 0.1); inside(site[k]); });
    std::vector<double> wanted(N);
    each(N, [&](long k) { wanted[k] = had[k] + swept[k]; });
    make_room(wanted);
    for (long k = 0; k < N; k++) if (!(room[k] > 0.25 * wanted[k]) || !besides[k]) return false;
    net_up();
    second_.resize(N * V);
    each(N * V, [&](long q) { second_[q] = kept[q] - first_[q]; });
    // what an edge has swept is what one part is larger and the other smaller for: with that to the last digit what is even stays so
    each(N, [&](long k) { had[k] += swept[k], off_[k] = 2 * (room[k] - had[k]) + swept[k]; if (!(had[k] > 0.2 * room[k])) had[k] = room[k]; });
    std::fill(z.begin(), z.end(), 0.0);
    ways(was, -1);
    sweep(time, way, swept);
    each(N, [&](long k) { off_[k] -= swept[k]; });
    level_lines(off_, z, 1e-9, [&](long e) { return lines[e].long_ / even; });
    each(static_cast<long>(lines.size()), [&](long e) { way[e] += (z[lines[e].k] - z[lines[e].j]) / even; });
    read_all(second_, had);
    give(time, way), give_walls(time, second_), gather_edges(second_);
    each(N * V, [&](long q) { kept[q] -= 0.5 * (first_[q] + second_[q]); });
    return settle_across();
}
std::vector<double> weigh;
bool leaned = false;                            // whether any does
double at_most = 1;                             // so far they have lain without one that had no room
std::vector<double> rose;                       // how far the lifts went in the step before, in rose_in: about so they go on
double rose_in = 0;
std::vector<double> aimed;                      // so much a cell got too much in the steps before, for how its edges went otherwise than straight: this time it is given less for that

/* The lifts for the room that every part is to have: about that, by Newton, no farther than every one keeps some. */
void make_room(const std::vector<double>& wanted)
{
    std::vector<double> off(N), old, way_(N, 0.0);
    double before = 1e300, step = 1, least_before = 1;
    int eased = 0, begun = 0;
    at_most = std::min(1.0, at_most + 4e-5), trust = std::min(at_most, trust + 0.01);
    for (int turn_ = 0;; turn_++)
    {
        if (over_card) divide_on_net();
        else if (d == 2) divide(true);
        else divide_space(true);
        double most = 0, square = 0, least = 1e300;
        for (long k = 0; k < N; k++) { const double e = (room[k] - wanted[k]) / wanted[k]; most = std::max(most, std::abs(e)), square += e * e, least = std::min(least, 1 + e); }
        if (fits && (most < CLOSE || turn_ > 40)) break;
        if (!fits) square = 1e300, least = 0;
        if (leaned && eased < 8 && (turn_ - begun > 5 || !fits || step < 0.3 || (turn_ == 0 && least < 0.3)))       // they lean too far for there to be room for every one
        {
            // so much less that there is, and no farther than that for a while: to let them all up would be to begin anew, and the parts would never come to rest
            const double stays = eased < 7 ? 0.7 : 0.0;
            eased++, begun = turn_;
            at_most = std::max(0.05, 0.9 * std::min(at_most, trust)), trust *= stays;
            if (!old.empty()) lift = old;
            for (int a = 0; a < 9; a++) metric[a] = PLAIN[a] + stays * (metric[a] - PLAIN[a]);
            each(N, [&](long k)
            {
                lift[k] -= (1 - stays) * ups[k][0], ups[k][0] *= stays;
                for (double& one : leans[k]) one *= stays;
                if (static_cast<long>(longs.size()) == N) for (double& one : longs[k]) one *= stays;
            });
            leaned = stays > 0, old.clear(), step = 1, before = 1e300, least_before = 1;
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
            for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) weigh[s] = beside[s].long_ / (2 * std::max(length_of(beside[s].x, beside[s].y, beside[s].z), 1e-6 * even));
            held_[k] = room[k] < 0.1 * wanted[k] ? 2 * std::pow(even, d - 2) : 0.0;
        });
        std::fill(way_.begin(), way_.end(), 0.0);
        level(off, way_);
        held_.clear();
        each(N, [&](long k) { lift[k] += way_[k]; });
    }
    edge_all();
}
static constexpr double CLOSE = 1e-3;
std::vector<double> held_;                      // what hardly has an edge to be moved by goes so far and no farther

/* So long that what a wall gives a cell beside it does not turn what it has round. */
double beside_walls()
{
    if (!nets || bodies.empty() || static_cast<long>(walled.size()) != N || stale) return 1e300;
    std::vector<double> most(crew.size, 0.0);
    each(N, [&](long k, int thread)
    {
        if (walled[k].empty()) return;
        double wide = 0, heat = 0;
        for (const Wall& w : walled[k]) wide += w.long_;
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) wide += 0.5 * across[s].long_;
        for (int a = 0; a < d; a++) heat += cells[k].T[a * 4] / d;
        most[thread] = std::max(most[thread], wide * state.farthest() * std::sqrt(std::max(heat, 0.0)) / std::max(room[k], 0.4 * std::pow(even, d)));
    });
    return 1.1 / std::max(*std::max_element(most.begin(), most.end()), 1e-300);
}

/* So much larger the parts get when their edges go `way` and the walls as they go. */
void sweep(double time, const std::vector<double>& way, std::vector<double>& out)
{
    each(N, [&](long k)
    {
        double sum = 0;
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) if (const int e = line_of[s]) sum += (e > 0 ? 1 : -1) * lines[std::abs(e) - 1].long_ * way[std::abs(e) - 1];
        for (const Wall& w : walled[k])
            if (w.body >= 0) { const Vector v_ = surface(bodies[w.body], {site[k][0] + w.at[0], site[k][1] + w.at[1], site[k][2] + w.at[2]}); for (int e = 0; e < d; e++) sum += time * w.long_ * v_[e] * w.n[e]; }
        out[k] = sum;
    });
}

/* The same over the list of the edges, weight(e) of each. */
template <typename F>
void level_lines(const std::vector<double>& wanted, std::vector<double>& z, double close, F&& weight_)
{
    const Lightly alone(*this);
    knit([&](long s) { const int e = line_of[s]; return e ? weight_(std::abs(e) - 1) : 0.0; });
    solve(wanted, z, close);
}
/* z, so that sum over the edges of weigh (z_k - z_j) is `wanted`, but for its mean. */
void level(const std::vector<double>& wanted, std::vector<double>& z)
{
    const Lightly alone(*this);
    knit([&](long s) { return weigh[s]; });
    solve(wanted, z, 1e-6);
}
void solve(const std::vector<double>& wanted, std::vector<double>& z, double close)
{
    std::vector<double> off(N), at_(N), to(N), Hto(N), one(N);
    const double over = summed([&](long k) { return wanted[k]; }) / N;
    each(N, [&](long k)
    {
        one[k] = held_.empty() ? 0 : held_[k];
        for (int s = net.from[k]; s < net.from[k + 1]; s++) one[k] += net.w[s];
        off[k] = wanted[k] - over, one[k] = one[k] > 1e-12 ? 1 / one[k] : 0;
    });
    const double enough = std::max(close * summed([&](long k) { return one[k] * off[k] * off[k]; }), 1e-26 * N);
    each(N, [&](long k)                         // from where z is
    {
        double sum = held_.empty() ? 0 : held_[k] * z[k];
        for (int s = net.from[k]; s < net.from[k + 1]; s++) sum += net.w[s] * (z[k] - z[net.who[s]]);
        off[k] -= sum, to[k] = at_[k] = one[k] * off[k];
    });
    double rz = product(off, at_);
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
    read_all(kept, room, 1, 1 + d);
    each(N, [&](long k)
    {
        Cell& c = cells[k];
        double is[MOST_VALUES];
        state.read(kept.data() + k * V, is);
        load[k] = is[0];
        for (int a = 0; a < d; a++) c.x[a] = site[k][a] + middle_[k][a], c.u[a] = is[1 + a];
        c.S = lies[k];
        Matrix T{};
        for (int a = 0; a < d; a++)
            for (int b = 0; b < d; b++)
            {
                T[a * 3 + b] = is[1 + d + at(d, std::min(a, b), std::max(a, b))], c.C[a * 3 + b] = 0;
                for (int e = 0; e < d; e++) c.C[a * 3 + b] += c.S[a * 3 + e] * slopes_[(k * d + e) * V + 1 + b];
            }
        tell_apart(c, T);
        for (int e = 0; e < more_; e++) beyond[k * more_ + e] = is[1 + state.ladder.first[3] + e];
        if (inner) c.within = is[V - 1];
        inside(c.x);
    });
    for (long k = 0; k < N; k++) uneven = std::max(uneven, std::abs(load[k] - 1)), aimed[k] = plain_ ? 0 : std::clamp(aimed[k] + 0.7 * (load[k] - 1), -0.02, 0.02);
    return true;
}
