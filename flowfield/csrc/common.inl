// Members of Cells::Parts: what the parts of the plane (plane.inl) and those of space (space.inl) have in common.

/* The part of a cell is where |x - y_k|^2 - w_k is less than of any other: a polygon, or a body with flat faces. The w that give every part its amount are the ones by which the
parts lie closest about their middles: of all ways to deal out what is there in equal amounts, that one loses the least of where it is. */
struct Beside { int which; double x, y, z, long_, off; };   // another part; the edge or the face between is where a place r about the middle has r.(x, y, z) = off; how large it is
static constexpr int MOST_BESIDE = 48;
std::vector<Vector> site;                       // the middles of the parts
std::vector<double> lift;                       // w
std::vector<Beside> beside;                     // [cells][MOST_BESIDE]
std::vector<int> besides;
std::vector<std::vector<double>> edges;
int turned = 0, rounds = 0;
double reach = 0;                               // so far they are looked for beyond the corners of a part: as far as it takes for the parts to fill the box
bool fits = true;                               // whether they did, the last time
double trust = 1;                               // so far they may lean: less for a while after there was no room for it
bool leaning = true;                            // whether they are dealt out by the velocity too
static constexpr double FAINT = 0.01;            // of the speed of the heat: velocities that lie less apart are the same
static constexpr int SMOOTH = 2;                 // times that it is evened out among those beside each other, so that no site goes its own way
static constexpr double FOLLOW = 0.25;          // so much of the way to that they go in a step: a cell stays what it is for a few of them
static constexpr double NEEDLE = 3;              // the most that a distance is measured longer for them, squared
bool stale = true;                              // `part` is not of `site` and `lift`

/* A side of the box that is open, all of it or so much: beyond it the same goes on without end, steady: v, heat, density. same: as much comes in there as goes out of the box,
in place of what that density sends. */
struct Door { double from, to, v[3], heat, rho; bool same; };      // from where to where along the first other axis
struct Side { bool open = false; double at = 0; std::vector<Door> doors; };
std::array<std::array<Side, 2>, 3> sides;       // [axis][low, high]
double apart(int a, double x) const { return ends[a] ? x : nearest(x); }
/* What a place x is to the cell k: |x - y_k|^2 - 2 (x - y_k).p_k - w_k; it is of the one to which it is the least. The square as `metric` measures it, and p, `leans`: both are for
what the velocity changes (lean), and without that it is the plain distance. */
static constexpr Matrix PLAIN = {1, 0, 0, 0, 1, 0, 0, 0, 1};
Matrix metric = PLAIN;
std::vector<Vector> leans, ups;                 // p, and what of w is for it (the first number)
double extent = 0;                              // how far a part goes from its middle, at most
double far_(double x, double y) const { return metric[0] * x * x + 2 * metric[1] * x * y + metric[4] * y * y; }
void inside(Vector& x) const
{
    for (int a = 0; a < d; a++)
        if (!ends[a]) x[a] = wrapped(x[a]);
        else x[a] = std::clamp(x[a], sides[a][0].open ? sides[a][0].at + 1e-6 * even : 1e-9, (sides[a][1].open ? sides[a][1].at : SIDE) - 1e-6 * even);
}
double loaded(long k) const { return load.empty() ? 1 : load[k]; }        // so much of `amount` a cell has

/* What the threads have found, together. */
void gather(std::vector<double>& got, std::vector<double>& edge, int each_)
{
    runs(N, [&](long from, long to)
    {
        std::fill(got.begin() + from * each_, got.begin() + to * each_, 0.0), std::fill(edge.begin() + from * MOST_BESIDE, edge.begin() + to * MOST_BESIDE, 0.0);
        for (int t = 0; t < crew.size; t++)
        {
            for (long v = from * each_; v < to * each_; v++) got[v] += sums[t][v];
            for (long k = from; k < to; k++) for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) edge[s] += edges[t][s];
        }
    });
}
/* What act(k) gives, of every cell, together: one way through all of them does the work and the sum. */
template <typename F>
double summed(F&& act)
{
    std::array<double, 256> all{};
    runs(N, [&](long from, long to, int thread) { double s = 0; for (long k = from; k < to; k++) s += act(k); all[thread] = s; });
    return std::accumulate(all.begin(), all.begin() + std::min(crew.size, 256), 0.0);
}
double product(const std::vector<double>& a, const std::vector<double>& b) { return summed([&](long k) { return a[k] * b[k]; }); }


/* Who is beside whom, close together: what is asked for over and over does not go through all that is known of them. */
struct Net { std::vector<int> from, who; std::vector<double> w; } net;
template <typename F>
void knit(F&& weight_)                          // weight_(s), s of `beside`
{
    net.from.resize(N + 1), net.from[0] = 0;
    for (long k = 0; k < N; k++) net.from[k + 1] = net.from[k] + besides[k];
    net.who.resize(net.from[N]), net.w.resize(net.from[N]);
    each(N, [&](long k) { for (int s = 0; s < besides[k]; s++) net.who[net.from[k] + s] = beside[k * MOST_BESIDE + s].which, net.w[net.from[k] + s] = weight_(k * MOST_BESIDE + s); });
}

/* The gas for the card (cells_card.h), and the sites, which stay where they are while it is dealt out. */
template <typename G>
void lay_on_card(const std::vector<G>& gas)
{
    sort(site, 1.25 * even);
    card->sites(site, order, bins, along, ends);
    std::vector<CellsCard::Piece> all(gas.size());
    std::vector<double> corners;
    std::vector<short> round;
    pieces_of(gas, all, corners, round);
    card->gas(all, corners, round);
}
/* Who is beside whom, as divide(false) tells it. */
void divide_on_card()
{
    reach = std::max(reach, 1.2 * even);
    besides.resize(N), beside.resize(N * MOST_BESIDE);
    double low[3] = {0, 0, 0}, high[3] = {SIDE, SIDE, SIDE}, box_ = 1;
    for (int a = 0; a < d; a++)
    {
        if (ends[a]) low[a] = sides[a][0].open ? sides[a][0].at : 0.0, high[a] = sides[a][1].open ? sides[a][1].at : SIDE;
        box_ *= high[a] - low[a];
    }
    card->divide(lift, leans, metric, reach, std::min((d == 2 ? 7 : 5) * even, 0.499 * SIDE), low, high);
    double farthest = 0;
    for (const double one : card->fars) farthest = std::max(farthest, one);
    each(N, [&](long k)
    {
        besides[k] = card->few[k];
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) { const double* const w = card->plane.data() + s * 4; beside[s] = {card->who[s], w[0], w[1], w[2], 0, w[3]}; }
    });
    extent = std::min(farthest, (d == 2 ? 7 : 5) * even);
    fits = std::accumulate(card->areas.begin(), card->areas.end(), 0.0) / box_ - 1 < card->tolerance;
}

/* An edge is as long from the one side as from the other: to the last digit, since what goes over it goes out of one and into the other. */
void same_from_both(std::vector<double>& edge) const
{
    const std::vector<double> was = edge;
    for (long k = 0; k < N; k++)
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++)
        {
            const long j = beside[s].which;
            double other = -was[s];             // one that only the one sees is a corner
            for (long t = j * MOST_BESIDE; t < j * MOST_BESIDE + besides[j]; t++) if (beside[t].which == k) { other = was[t]; break; }
            edge[s] = 0.5 * (was[s] + other);
        }
}

/* The same, with the `lift` that gives every part its amount: by Newton, since how much an edge hands over when it moves is known. */
template <typename G>
void share_out(const std::vector<G>& gas, std::vector<double>& got)
{
    constexpr int GOT = G::GOT;
    constexpr double EXACTLY = G::EXACTLY;
    std::vector<double> edge, old, way(N), off(N), z(N), to(N), Hto(N), one(N), hold(N);
    double step = 1, before = 1e300, least_before = 1;
    bool again = false;
    int eased = 0, wider = 0;
    bool laid_ = false;
    reach *= 0.9, trust = std::min(1.0, trust + 0.01);
    for (rounds = 0;; rounds++)
    {
        if (card)
        {
            if (!laid_) lay_on_card(gas), laid_ = true;
            divide_on_card(), card->deal(got, edge), same_from_both(edge);
        }
        else
        {
            if (d == 2) divide(false);
            else divide_space(false);
            deal(gas, got, edge);
        }
        double least = 1e300, square = 0;
        uneven = 0;
        for (long k = 0; k < N; k++) { const double e = 1 - got[k * GOT]; least = std::min(least, 1 - e), square += e * e, uneven = std::max(uneven, std::abs(e)); }
        if (std::isnan(square)) throw std::runtime_error("the fluid has no finite velocity any more");
        if (leaning && !eased && uneven >= EXACTLY && (rounds > 5 || step < 0.3))       // they lean too far for there to be room for every one: this time not at all, and less from here
        {
            eased = 1, trust *= 0.3, metric = PLAIN;
            each(N, [&](long k) { leans[k] = {0, 0, 0}; if (static_cast<long>(longs.size()) == N) longs[k] = Matrix{}; });
            if (!old.empty()) lift = old;
            lift_with();
            old.clear(), step = 1, before = 1e300, least_before = 1, rounds = 0;
            continue;
        }
        if (!old.empty() && (least < 0.2 * std::min(1.0, least_before) || square > before) && step > 1e-7)
        {
            step *= 0.5;
            each(N, [&](long k) { lift[k] = old[k] + step * way[k]; });
            continue;
        }
        const bool stuck = rounds >= 60 || (square > 0.98 * before && rounds > 15);
        if (uneven < EXACTLY && !fits && wider++ < 4) { reach = std::min(1.6 * reach, 9 * even), rounds--; continue; }
        if (uneven < EXACTLY || (stuck && again)) break;
        if (stuck || (old.empty() && !again && uneven > 20))    // the `lift` of before says nothing of where they are now: from none, by which each has some room
        {
            again = true, old.clear(), step = 1, before = 1e300, least_before = 1, rounds = 0;
            each(N, [&](long k) { lift[k] = 0, leans[k] = ups[k] = {0, 0, 0}; });
            metric = PLAIN;
            continue;
        }
        before = square, least_before = least, old = lift, step = 1;
        const Lightly alone(*this);
        each(N, [&](long k)
        {
            one[k] = 0;
            for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) edge[s] *= 0.5 / std::max(length_of(beside[s].x, beside[s].y, beside[s].z), 1e-6 * even), one[k] += edge[s];
            off[k] = 1 - got[k * GOT], way[k] = 0;
            hold[k] = got[k * GOT] < 0.1 ? 2 / (even * even) : 0;       // it has hardly an edge to be moved by: so far, and no farther
            one[k] += hold[k];
            one[k] = one[k] > 0 ? 1 / one[k] : 0;
            to[k] = z[k] = one[k] * off[k];
        });
        knit([&](long s) { return edge[s]; });
        if (card)                               // a sum of 32-bit numbers is not quite what there is, and what is left over could go nowhere
        {
            const double over = summed([&](long k) { return off[k]; }) / N;
            each(N, [&](long k) { off[k] -= over, to[k] = z[k] = one[k] * off[k]; });
        }
        double rz = product(off, z);
        const double enough = 1e-6 * rz;
        for (int turn = 0; turn < 400 && rz > enough; turn++)
        {
            const double curve = summed([&](long k)
            {
                double sum = hold[k] * to[k];
                for (int s = net.from[k]; s < net.from[k + 1]; s++) sum += net.w[s] * (to[k] - to[net.who[s]]);
                Hto[k] = sum;
                return sum * to[k];
            });
            if (!(curve > 0)) break;
            const double a = rz / curve;
            const double next = summed([&](long k) { way[k] += a * to[k], off[k] -= a * Hto[k], z[k] = one[k] * off[k]; return off[k] * z[k]; }), b = next / rz;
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
    Matrix m{};
    double p[3] = {0, 0, 0};
    const double mine = value(k);
    for (int s = 0; s < besides[k]; s++)
    {
        const Beside& o = beside[k * MOST_BESIDE + s];
        if (!(o.long_ > 0)) continue;
        double r[3] = {0, 0, 0};
        for (int a = 0; a < d; a++) r[a] = apart(a, cells[o.which].x[a] - cells[k].x[a]);
        const double w = o.long_ / std::max(length_of(r[0], r[1], r[2]), 1e-9), v = value(o.which) - mine;
        for (int a = 0; a < d; a++) { p[a] += w * r[a] * v; for (int b = 0; b < d; b++) m[a * 3 + b] += w * r[a] * r[b]; }
    }
    std::fill(to, to + d, 0.0);
    if (!above(d, m, 4e-3)) return;
    const Matrix one = inverse(d, m);
    for (int a = 0; a < d; a++) for (int b = 0; b < d; b++) to[a] += one[a * 3 + b] * p[b];
}

/* T: the variance of the velocities of a cell; what of it is no slope is its heat. */
void tell_apart(Cell& c, const Matrix& T) const
{
    double whole = 0;
    for (int a = 0; a < d; a++) whole += T[a * 4];
    if (!above(d, c.S, 0.02))
    {
        double s = 0;
        for (int a = 0; a < d; a++) s += c.S[a * 4] / d;
        s = std::max(s, 0.01 * even * even), c.S = c.C = Matrix{};
        for (int a = 0; a < d; a++) c.S[a * 4] = s;
    }
    const Matrix one = inverse(d, c.S);
    for (int turn = 0;; turn++)
    {
        double heat = 0;
        Matrix k{};
        for (int a = 0; a < d; a++) for (int b = 0; b < d; b++) for (int e = 0; e < d; e++) k[a * 3 + b] += one[a * 3 + e] * c.C[e * 3 + b];
        c.T = T;
        for (int a = 0; a < d; a++) for (int b = 0; b < d; b++) for (int e = 0; e < d; e++) c.T[a * 3 + b] -= c.C[e * 3 + a] * k[e * 3 + b];
        for (int a = 0; a < d; a++) heat += c.T[a * 4];
        if ((heat > 0.3 * whole && above(d, c.T, 0.02)) || turn == 12) break;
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
        if (!state.law.bath)
        {
            heat = inner * (inner ? c.within : 0.0);
            for (int a = 0; a < d; a++) heat += c.T[a * 4];
            heat /= d + inner;
        }
        const auto now = [&](double part) { Matrix T = c.T; for (int a = 0; a < d; a++) for (int b = 0; b < d; b++) T[a * 3 + b] = (a == b) * heat + part * (T[a * 3 + b] - (a == b) * heat); return T; };
        double part = stays;
        Matrix T = now(part);
        double within = heat + part * (c.within - heat);
        if (!above(d, T, 0.2) || (inner && !(within > 0.2 * heat))) part = std::max(part, 0.0), T = now(part), within = heat + part * (c.within - heat);
        if (const int more_ = thirds(); more_ && static_cast<long>(beyond.size()) == N * more_)     // and what comes after the second with it
        {
            double is[MOST_VALUES] = {};
            for (int a = 0; a < d; a++) for (int b = a; b < d; b++) is[1 + d + at(d, a, b)] = c.T[a * 3 + b];
            for (int e = 0; e < more_; e++) is[1 + state.ladder.first[3] + e] = beyond[i * more_ + e];
            const double v[3] = {0, 0, 0};
            state.mix(is, std::min(1 - part, 1.0), v, heat);
            for (int e = 0; e < more_; e++) beyond[i * more_ + e] = is[1 + state.ladder.first[3] + e];
        }
        c.T = T;
        if (inner) c.within = within;
    });
}

/* The sites go with their cells. Those of the cells that have gone out of the box. */
std::vector<int> go_on(double time)
{
    std::vector<char> past(N, 0);
    each(N, [&](long i)
    {
        for (int a = 0; a < 3; a++) site[i][a] = a < d ? cells[i].x[a] + time * cells[i].u[a] : 0;
        if (!bodies.empty()) out(site[i], 0.1);
        for (int a = 0; a < d; a++) past[i] |= (sides[a][0].open && site[i][a] < sides[a][0].at + 0.05 * even) || (sides[a][1].open && site[i][a] > sides[a][1].at - 0.05 * even);
        inside(site[i]);
    });
    std::vector<int> left;
    for (long i = 0; i < N; i++) if (past[i]) left.push_back(static_cast<int>(i));
    return left;
}
/* The cells that have gone out are taken up where the gas comes in, at those of the places where the others are farthest. */
void settle(const std::vector<Vector>& doors, const std::vector<int>& left)
{
    if (doors.empty() || left.empty()) return;
    std::vector<char> free(N, 0);
    for (const int i : left) free[i] = 1;
    const auto far = [&](const Vector& one, const Vector& two) { double s = 0; for (int a = 0; a < d; a++) s += std::pow(apart(a, one[a] - two[a]), 2); return s; };
    std::vector<double> room_(doors.size(), 1e300);
    std::vector<long> who(doors.size(), -1);
    each(static_cast<long>(doors.size()), [&](long e) { for (long k = 0; k < N; k++) if (!free[k]) if (const double one = far(site[k], doors[e]); one < room_[e]) room_[e] = one, who[e] = k; });
    std::vector<double> next(room_);
    for (const int i : left)
    {
        const std::size_t e = std::max_element(next.begin(), next.end()) - next.begin();
        if (next[e] < 0.16 * even * even) break;                        // there is no room yet: it stays at the side
        site[i] = doors[e], leans[i] = ups[i] = {0, 0, 0}, lift[i] = 0;
        if (const long k = who[e]; k >= 0)      // as the one beside it
        {
            leans[i] = leans[k], ups[i] = ups[k];
            if (static_cast<long>(longs.size()) == N) longs[i] = longs[k];
            for (int a = 0; a < d; a++) ups[i][0] += 2 * apart(a, doors[e][a] - site[k][a]) * leans[i][a];
            lift[i] = ups[i][0];
        }
        for (std::size_t f = 0; f < doors.size(); f++) next[f] = std::min(next[f], far(doors[e], doors[f]));
    }
}

/* What a cell loses of the fluid is how far what it gets lies apart, in the place and in what the fluid is there, its velocity and its heat,

    |x - y|^2 / s  +  |u(x) - u|^2 / s_u  +  (Theta(x) - Theta)^2 / s_T ,

each against how far that lies apart in the cells altogether (s, s_u, s_T: the means over them): of Gaussians that are all as wide, those that tell the most of what is there. So it
takes no number. What is less than FAINT of the speed of the heat is none.

Where u changes as a straight line two parts of that still meet in a straight line, that of the plain distance from other sites: those have to be so far from each other as this
measures it, ways[k][j] = r + s [ (grad u)^T du / s_u + .. ]. That is a distance everywhere the same (metric, the mean) and sites that are moved against their cells (leans), by
the least squares. So the cells lie close to each other across what changes, and long along it. */
std::vector<Matrix> longs;                      // of every cell, how a distance is longer for its velocities
void lean(const std::vector<std::array<double, 3>>& warmer)
{
    const double size = even * even / 12;
    leans.resize(N, Vector{0, 0, 0});
    metric = PLAIN;
    leaned = leaning;
    if (!leaning) { each(N, [&](long k) { leans[k] = {0, 0, 0}; }); return; }
    std::vector<Matrix> K(N);
    std::vector<double> heat(N);
    std::vector<std::array<double, 3>> apart_(crew.size, {0, 0, 0});
    each(N, [&](long k, int thread)
    {
        const Cell& c = cells[k];
        K[k] = Matrix{}, heat[k] = 0;
        for (int b = 0; b < d; b++)            // from cell to cell: that of one alone is as uneven as what it has got
        {
            double to_[3];
            if (nets) for (int a = 0; a < d; a++) to_[a] = slopes_[(k * d + a) * state.values + 1 + b];
            else slope_of(k, [&](long i) { return cells[i].u[b]; }, to_);
            for (int a = 0; a < d; a++) K[k][a * 3 + b] = to_[a];
        }
        for (int a = 0; a < d; a++)
        {
            heat[k] += c.T[a * 4] / d, apart_[thread][1] += size * warmer[k][a] * warmer[k][a] / N;
            for (int b = 0; b < d; b++)
            {
                apart_[thread][0] += size * K[k][a * 3 + b] * K[k][a * 3 + b] / (d * N);
            }
        }
        apart_[thread][2] += heat[k] / N;
    });
    double su = 0, sT = 0, mean = 0;
    for (const auto& one : apart_) su += one[0], sT += one[1], mean += one[2];
    const double of_u = size / (su + FAINT * FAINT * mean), of_T = size / (sT + FAINT * FAINT * mean * mean);
    longs.resize(N, Matrix{});
    std::vector<Matrix> longer, next(N);
    each(N, [&](long k)
    {
        Matrix m{};
        double whole = 0;
        for (int a = 0; a < d; a++)
            for (int b = 0; b < d; b++)
            {
                m[a * 3 + b] = of_T * warmer[k][a] * warmer[k][b];
                for (int e = 0; e < d; e++) m[a * 3 + b] += of_u * K[k][a * 3 + e] * K[k][b * 3 + e];
                if (a == b) whole += m[a * 4];
            }
        for (int e = 0; e < 9; e++) longs[k][e] += (nets ? 2 * FOLLOW : FOLLOW) * (trust * m[e] * NEEDLE / (NEEDLE + whole) - longs[k][e]);
    });
    longer = longs;
    for (int turn_ = 0; turn_ < SMOOTH; turn_++)
    {
        each(N, [&](long k)
        {
            Matrix sum = longer[k];
            double all = 1;
            for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++) if (beside[s].long_ > 0) { all++; for (int e = 0; e < 9; e++) sum[e] += longer[beside[s].which][e]; }
            for (double& e : sum) e /= all;
            next[k] = sum;
        });
        longer.swap(next);
    }
    for (const Matrix& one : longer) for (int e = 0; e < 9; e++) metric[e] += one[e] / N;
    // the sites, by the least squares over the edges between the parts as they were
    std::vector<Vector> want(N);
    each(N, [&](long k)
    {
        Vector sum = {0, 0, 0};
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++)
        {
            const int j = beside[s].which;
            const double w = weight(s);
            Vector r = {0, 0, 0};
            for (int a = 0; a < d; a++) r[a] = apart(a, cells[k].x[a] - cells[j].x[a]);
            for (int a = 0; a < d; a++) for (int b = 0; b < d; b++) sum[a] += w * (0.5 * (longer[k][a * 3 + b] + longer[j][a * 3 + b]) - metric[a * 3 + b] + (a == b)) * r[b];
        }
        want[k] = sum;
    });
    even_out(leans, want);
}
/* What of w is for p, so that every edge stays about where it was: it changes from site to site by (p + p').r. */
void lift_with()
{
    std::vector<Vector> want(N);
    ups.resize(N, Vector{0, 0, 0});
    each(N, [&](long k)
    {
        Vector sum = {0, 0, 0};
        lift[k] -= ups[k][0];
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++)
        {
            const int j = beside[s].which;
            for (int a = 0; a < d; a++) sum[0] += weight(s) * apart(a, site[k][a] - site[j][a]) * (leans[k][a] + leans[j][a]);
        }
        want[k] = sum;
    });
    even_out(ups, want);
    each(N, [&](long k) { lift[k] += ups[k][0]; });
    if (!nets) return;
    // and of p only what is the slope of that: with what goes round in it there is no place where a site is in the middle of its part, and they would go round for ever
    each(N, [&](long k)
    {
        Matrix m{};
        Vector sum = {0, 0, 0}, r;
        for (long s = k * MOST_BESIDE; s < k * MOST_BESIDE + besides[k]; s++)
        {
            const int j = beside[s].which;
            const double w = weight(s);
            for (int a = 0; a < d; a++) r[a] = apart(a, site[k][a] - site[j][a]);
            for (int a = 0; a < d; a++) { sum[a] += 0.5 * w * r[a] * (ups[k][0] - ups[j][0]); for (int b = 0; b < d; b++) m[a * 3 + b] += w * r[a] * r[b]; }
        }
        if (!above(d, m, 4e-3)) return;
        const Matrix one = inverse(d, m);
        for (int a = 0; a < d; a++) { leans[k][a] = 0; for (int b = 0; b < d; b++) leans[k][a] += one[a * 3 + b] * sum[b]; }
    });
}
double weight(long s) const { return beside[s].long_ / (d == 2 ? even : even * even) + 0.02; }
/* x, so that the sum over the edges of weight (x_k - x_j) is what is wanted. */
void even_out(std::vector<Vector>& x, std::vector<Vector>& want)
{
    const Lightly alone(*this);
    std::vector<Vector> at_(N), to(N), Hto(N);
    std::vector<double> diagonal(N, 1e-6);
    knit([&](long s) { return weight(s); });
    each(N, [&](long k) { for (int s = net.from[k]; s < net.from[k + 1]; s++) diagonal[k] += net.w[s]; });
    const auto over = [&](const std::vector<Vector>& in, std::vector<Vector>& out)
    {
        return summed([&](long k)
        {
            Vector sum = {0, 0, 0};
            for (int s = net.from[k]; s < net.from[k + 1]; s++) for (int a = 0; a < 3; a++) sum[a] += net.w[s] * (in[k][a] - in[net.who[s]][a]);
            for (int a = 0; a < 3; a++) out[k][a] = sum[a] + 1e-6 * in[k][a];
            return in[k][0] * out[k][0] + in[k][1] * out[k][1] + in[k][2] * out[k][2];
        });
    };
    over(x, Hto);
    double rz = summed([&](long k) { double s = 0; for (int a = 0; a < 3; a++) want[k][a] -= Hto[k][a], at_[k][a] = to[k][a] = want[k][a] / diagonal[k], s += want[k][a] * at_[k][a]; return s; });
    const double enough = std::max(1e-3 * rz, 1e-7 * std::pow(even, 4) * N);        // it is where to begin, and the next step goes on from it
    for (int turn_ = 0; turn_ < 60 && rz > enough; turn_++)
    {
        const double a_ = rz / over(to, Hto);
        const double next = summed([&](long k) { double s = 0; for (int a = 0; a < 3; a++) x[k][a] += a_ * to[k][a], want[k][a] -= a_ * Hto[k][a], at_[k][a] = want[k][a] / diagonal[k], s += want[k][a] * at_[k][a]; return s; });
        const double b_ = next / rz;
        rz = next;
        each(N, [&](long k) { for (int a = 0; a < 3; a++) to[k][a] = at_[k][a] + b_ * to[k][a]; });
    }
}

/* The fluid at the places of the lattice: what the parts near a place say of it, each by the straight line that it has across it, those over it the most. */
void show(double* density, double* u, double* gradient, double* theta)
{
    constexpr double WIDE = 3.6;                // of the Gaussian by which a part speaks, in its own variance
    if (stale) divide_all();
    struct One { Vector x; double w, rho, g[3], v[3], h[3]; Matrix S1, K, T; };
    std::vector<One> all(N);
    std::vector<Vector> at_(N);
    double widest = 0;
    each(N, [&](long k)
    {
        const Cell& c = cells[k];
        One& o = all[k];
        const Matrix one = inverse(d, c.S);
        const auto rho = [&](long i) { return amount * loaded(i) / room[i]; };
        const auto heat = [&](long i) { double t = 0; for (int a = 0; a < d; a++) t += cells[i].T[a * 4] / d; return t; };
        at_[k] = o.x = c.x, o.S1 = one, o.K = Matrix{}, o.T = c.T, o.rho = rho(k);
        for (double& e : o.S1) e /= WIDE;
        o.w = room[k] * std::sqrt(std::max(determinant(d, o.S1), 1e-300));
        slope_of(k, rho, o.g), slope_of(k, heat, o.h);
        for (int a = 0; a < d; a++) { o.v[a] = c.u[a]; for (int b = 0; b < d; b++) for (int e = 0; e < d; e++) o.K[a * 3 + b] += one[a * 3 + e] * c.C[e * 3 + b]; }
    });
    for (const Cell& c : cells) for (int a = 0; a < d; a++) widest = std::max(widest, c.S[a * 4]);
    sort(at_, std::min(3.4 * std::sqrt(WIDE * widest), 0.3 * SIDE));
    const long size = lattice();
    each(size, [&](long q)
    {
        Vector here = {0, 0, 0};
        long rest = q;
        for (int a = d - 1; a >= 0; a--) here[a] = (rest % n) * even, rest /= n;
        double sum = 0, rho = 0, v[3] = {}, most = 12;
        Matrix vv{}, L{};
        for (int turn = 0; turn < 2 && !(sum > 0); turn++, most = 1e4)      // in something solid there may be none near
            round_about(here, [&](int j)
            {
                const One& o = all[j];
                double r[3] = {}, power = 0, heat = 0, thick = o.rho, warm = 1;
                for (int a = 0; a < d; a++) r[a] = apart(a, here[a] - o.x[a]), heat += o.T[a * 4] / d;
                for (int a = 0; a < d; a++) for (int b = 0; b < d; b++) power += r[a] * o.S1[a * 3 + b] * r[b];
                if (power > most) return;
                const double w = o.w * std::exp(-0.5 * std::min(power, 600.0));
                for (int a = 0; a < d; a++) thick += o.g[a] * r[a], warm += o.h[a] * r[a] / heat;
                sum += w, rho += w * std::clamp(thick, 0.3 * o.rho, 3.0 * o.rho), warm = std::clamp(warm, 0.5, 2.0);
                for (int b = 0; b < d; b++)
                {
                    double one = o.v[b];
                    for (int a = 0; a < d; a++) one += r[a] * o.K[a * 3 + b], vv[a * 3 + b] += w * o.T[a * 3 + b] * warm, L[a * 3 + b] += w * o.K[b * 3 + a];
                    v[b] += w * one;
                }
            });
        const bool wet = sum > 0;
        const double by = wet ? 1 / sum : 0;
        if (density) density[q] = wet ? rho * by : 1;
        for (int a = 0; a < d; a++)
        {
            if (u) u[a * size + q] = v[a] * by;
            for (int b = 0; b < d; b++)
            {
                if (gradient) gradient[(a * d + b) * size + q] = L[a * 3 + b] * by;
                if (theta && b >= a) theta[flowfield::at(d, a, b) * size + q] = wet ? vv[a * 3 + b] * by : (a == b) * state.law.heat;
            }
        }
    });
}
