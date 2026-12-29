#include "flow.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

#include "device/device.h"

/* device/ asks for the kernels of a card: there are none here yet. */
namespace m00nny::device { const char* const KERNELS = KERNEL_WORDS; }

namespace flowfield {
namespace {

using m00nny::device::Aligned;
using m00nny::device::Crew;

const Kernels& kernels()                        // the best this processor can do
{
    static const Kernels best = []
    {
#ifdef LIBM00NNY_X86
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f")) return avx512();
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return avx2();
#endif
        return plain();
    }();
    return best;
}

int place(int d, int i, int j) { return i == j ? i : d == 2 ? 2 : i + j + 2; }     // of ij among 00, 11, (22), 01, (02, 12)

/* The least and the greatest of the eigenvalues of a symmetric matrix 00, 11, (22), 01, (02, 12), and its determinant. */
void spread(int d, const double* t, double& least, double& most, double& volume)
{
    if (d == 2)
    {
        const double half = 0.5 * (t[0] + t[1]), away = std::hypot(0.5 * (t[0] - t[1]), t[2]);
        least = half - away, most = half + away, volume = t[0] * t[1] - t[2] * t[2];
        return;
    }
    const double mean = (t[0] + t[1] + t[2]) / 3, a = t[0] - mean, b = t[1] - mean, c = t[2] - mean;
    const double size = std::sqrt((a * a + b * b + c * c + 2 * (t[3] * t[3] + t[4] * t[4] + t[5] * t[5])) / 6);
    const double inner = a * (b * c - t[5] * t[5]) - t[3] * (t[3] * c - t[5] * t[4]) + t[4] * (t[3] * t[5] - b * t[4]);
    volume = t[0] * (t[1] * t[2] - t[5] * t[5]) - t[3] * (t[3] * t[2] - t[5] * t[4]) + t[4] * (t[3] * t[5] - t[1] * t[4]);
    if (size <= 1e-14 * std::abs(mean)) { least = most = mean; return; }
    const double angle = std::acos(std::clamp(inner / (2 * size * size * size), -1.0, 1.0)) / 3;
    most = mean + 2 * size * std::cos(angle), least = mean + 2 * size * std::cos(angle + 2 * std::numbers::pi / 3);
}

} // namespace

Transform::Transform(int length) : length(length)
{
    int left = length, stride = 1;
    while (left > 1)
    {
        const int radix = left % 4 == 0 ? 4 : left % 2 == 0 ? 2 : left % 3 == 0 ? 3 : left % 5 == 0 ? 5 : 0;
        if (!radix) throw std::invalid_argument("the grid must be 2^a 3^b 5^c, not " + std::to_string(length));
        Pass pass{radix, left, stride, {}};
        for (int j = 0; j < left / radix; j++)
            for (int c = 1; c < radix; c++)
            {
                const double angle = -2 * std::numbers::pi * (static_cast<double>(j) * c / left);
                pass.turn.push_back(std::cos(angle)), pass.turn.push_back(std::sin(angle));
            }
        passes.push_back(std::move(pass));
        left /= radix, stride *= radix;
    }
}

/*
Three axes in real space: n, n (one place in two dimensions), n. The wave numbers that are kept: 0..K along the first
(the rest follows, the fields being real), -K..K along the others, 3 K < n, so that no product of two fields falls back on
them. A state is [field][real, imaginary][first][middle][last], and Theta is kept less heat * 1.

Between, a field is transformed along the last two axes only. It is laid by columns: LANES neighbours along the last axis,
all of the first. Then the work of a column (transform, products, transform back) stays in the near cache.
*/
struct Flow::Parts
{
    int n, middle, last, K, first, middles, columns, fields, d;
    std::size_t slab, one, size;                // numbers of one plane of the first wave number, of one field, of a state
    Transform plan;
    Crew crew;
    Aligned<double> y, half, stage, a, b, c, e; // the state, and what a step needs
    Aligned<double> in, out;                    // [column][field][real, imaginary][first][LANES]
    std::vector<Aligned<double>> room;          // for each thread
    std::vector<double> kept[3];                // the wave number along each axis, over a plane (not of the first axis)

    Parts(const Law& law, int fields, int threads)
        : n(law.grid), middle(law.dimensions == 3 ? n : 1), last(n), K((n - 1) / 3), first(K + 1), middles(law.dimensions == 3 ? 2 * K + 1 : 1),
          columns(middle * (last / LANES)), fields(fields), d(law.dimensions), slab(static_cast<std::size_t>(middles) * (2 * K + 1)),
          one(2 * slab * first), size(one * fields), plan(n), crew(threads)
    {
        for (Aligned<double>* const array : {&y, &half, &stage, &a, &b, &c, &e}) *array = Aligned<double>(size);
        const std::size_t plane = static_cast<std::size_t>(middle) * last, line = static_cast<std::size_t>(n) * LANES;
        for (int i = 0; i < crew.size; i++) room.emplace_back(2 * plane + 4 * line + 2 * line * MOST_FIELDS * 2 + 2 * slab + 64);
        for (std::vector<double>& k : kept) k.resize(slab);
        for (int i = 0; i < middles; i++)
            for (int j = 0; j <= 2 * K; j++)
            {
                kept[1][i * (2 * K + 1) + j] = signed_number(i);
                kept[2][i * (2 * K + 1) + j] = signed_number(j);
            }
    }
    int signed_number(int i) const { return i <= K ? i : i - (2 * K + 1); }
    int spot(int i) const { return i <= K ? i : i + n - (2 * K + 1); }      // where the kept number i stands among all n

    template <typename F>
    void each(int count, F&& act)               // act(thread, i), whichever thread is free
    {
        std::atomic<int> next{0};
        crew.run([&](int thread) { for (int i; (i = next.fetch_add(1)) < count;) act(thread, i); });
    }
    double* piece(Aligned<double>& all, int per, int column, int field) const      // [real, imaginary][first][LANES]
    {
        return all.get() + static_cast<std::size_t>(2 * first * LANES) * (static_cast<std::size_t>(column) * per + field);
    }

    /* A plane of the first wave number `k`, from the wave numbers to the places of the other two axes, into its columns. */
    void open(const double* re, const double* im, int per, int field, int k, double* room)
    {
        const int M = 2 * K + 1;
        const std::size_t line = static_cast<std::size_t>(n) * LANES, plane = static_cast<std::size_t>(middle) * last;
        double *const br = room, *const bi = br + line, *const wr = bi + line, *const wi = wr + line, *const pr = wi + line;
        for (int g = 0; g < middles; g += LANES)
        {
            const int rows = std::min(LANES, middles - g);
            std::memset(br, 0, 2 * line * sizeof(double));
            for (int w = 0; w < rows; w++)
                for (int j = 0; j < M; j++)
                    br[spot(j) * LANES + w] = re[(g + w) * M + j], bi[spot(j) * LANES + w] = im[(g + w) * M + j];
            kernels().transform(plan, bi, br, wi, wr);
            for (int w = 0; w < rows; w++)
            {
                double *const to = pr + static_cast<std::size_t>(middle == 1 ? 0 : spot(g + w)) * last, *const ti = to + plane;
                for (int x = 0; x < last; x++) to[x] = br[x * LANES + w], ti[x] = bi[x * LANES + w];
            }
        }
        const std::size_t offset = static_cast<std::size_t>(k) * LANES, imaginary = static_cast<std::size_t>(first) * LANES;
        for (int g = 0; g < last / LANES; g++)
        {
            if (middle > 1)
            {
                std::memset(br, 0, 2 * line * sizeof(double));
                for (int i = 0; i < middles; i++)
                {
                    const double* const from = pr + static_cast<std::size_t>(spot(i)) * last + g * LANES;
                    std::memcpy(br + spot(i) * LANES, from, LANES * sizeof(double));
                    std::memcpy(bi + spot(i) * LANES, from + plane, LANES * sizeof(double));
                }
                kernels().transform(plan, bi, br, wi, wr);
            }
            else std::memcpy(br, pr + g * LANES, LANES * sizeof(double)), std::memcpy(bi, pr + plane + g * LANES, LANES * sizeof(double));
            for (int x = 0; x < middle; x++)
            {
                double* const to = piece(in, per, x * (last / LANES) + g, field) + offset;
                std::memcpy(to, br + x * LANES, LANES * sizeof(double)), std::memcpy(to + imaginary, bi + x * LANES, LANES * sizeof(double));
            }
        }
    }

    /* The same plane back, from the columns to the wave numbers. */
    void close(double* re, double* im, int per, int field, int k, double* room)
    {
        const int M = 2 * K + 1;
        const std::size_t line = static_cast<std::size_t>(n) * LANES, plane = static_cast<std::size_t>(middle) * last;
        double *const br = room, *const bi = br + line, *const wr = bi + line, *const wi = wr + line, *const pr = wi + line;
        const std::size_t offset = static_cast<std::size_t>(k) * LANES, imaginary = static_cast<std::size_t>(first) * LANES;
        for (int g = 0; g < last / LANES; g++)
        {
            for (int x = 0; x < middle; x++)
            {
                const double* const from = piece(out, per, x * (last / LANES) + g, field) + offset;
                std::memcpy(br + x * LANES, from, LANES * sizeof(double)), std::memcpy(bi + x * LANES, from + imaginary, LANES * sizeof(double));
            }
            if (middle > 1) kernels().transform(plan, br, bi, wr, wi);
            for (int i = 0; i < middles; i++)
            {
                const int from = middle == 1 ? 0 : spot(i);
                double* const to = pr + static_cast<std::size_t>(i) * last + g * LANES;
                std::memcpy(to, br + from * LANES, LANES * sizeof(double)), std::memcpy(to + plane, bi + from * LANES, LANES * sizeof(double));
            }
        }
        for (int g = 0; g < middles; g += LANES)
        {
            const int rows = std::min(LANES, middles - g);
            for (int w = 0; w < LANES; w++)
            {
                const double* const from = pr + static_cast<std::size_t>(g + std::min(w, rows - 1)) * last;
                for (int x = 0; x < last; x++) br[x * LANES + w] = from[x], bi[x * LANES + w] = from[plane + x];
            }
            kernels().transform(plan, br, bi, wr, wi);
            for (int w = 0; w < rows; w++)
                for (int j = 0; j < M; j++) re[(g + w) * M + j] = br[spot(j) * LANES + w], im[(g + w) * M + j] = bi[spot(j) * LANES + w];
        }
    }
};

Flow::Flow(const Law& law, int threads) : law(law), pairs(law.dimensions * (law.dimensions + 1) / 2), wide((law.grid - 1) / 3)
{
    if (law.dimensions != 2 && law.dimensions != 3) throw std::invalid_argument("two or three dimensions");
    if (law.grid < 8 || law.grid % LANES) throw std::invalid_argument("the grid must be a multiple of " + std::to_string(LANES));
    if (!(law.tau > 0) || !(law.heat > 0) || !(law.power >= 0)) throw std::invalid_argument("tau and heat must be above 0, and power not below");
    own = std::make_unique<Parts>(law, law.dimensions + pairs, std::max(threads, 1));
}

Flow::~Flow() = default;

/* loaded: how many of u_i, d_j u_i, Theta are given to act, in this order; made: how many fields it makes. */
void Flow::columns(const double* state, int loaded, int made, const Columns& act)
{
    Parts& p = *own;
    const int d = p.d;
    const std::size_t need = static_cast<std::size_t>(2 * p.first * LANES) * p.columns;
    if (p.in.size < need * loaded) p.in = Aligned<double>(need * loaded);
    if (p.out.size < need * made) p.out = Aligned<double>(need * made);
    p.each(loaded * p.first, [&](int thread, int task)
    {
        const int field = task % loaded, k = task / loaded;
        double* const room = p.room[thread].get();
        const bool slope = field >= d && field < d + d * d;
        const int source = slope ? (field - d) / d : field < d ? field : field - d * d;
        const double *re = state + p.one * source + p.slab * k, *im = re + p.slab * p.first;
        double *const hr = room + p.room[thread].size - 2 * p.slab - 32, *const hi = hr + p.slab;
        if (slope)                              // i k_j u_i
        {
            const int axis = (field - d) % d == 0 ? 0 : d == 2 ? 2 : (field - d) % d;
            const double* const along = p.kept[axis].data();
            for (std::size_t q = 0; q < p.slab; q++)
            {
                const double number = axis ? along[q] : k;
                hr[q] = -number * im[q], hi[q] = number * re[q];
            }
            re = hr, im = hi;
        }
        else if (k == 0 && source >= d && source < 2 * d)
        {
            std::memcpy(hr, re, p.slab * sizeof(double));
            hr[0] += law.heat, re = hr;
        }
        p.open(re, im, loaded, field, k, room);
    });

    const int n = p.n, count = n * LANES;
    p.each(p.columns, [&](int thread, int column)
    {
        double* room = p.room[thread].get();
        double *const wr = room, *const wi = wr + count, *const zero = wi + count;
        room = zero + count;
        double *in[MOST_FIELDS], *out[MOST_FIELDS];
        for (int f = 0; f < loaded; f++) in[f] = room, room += count;
        for (int f = 0; f < made + made % 2; f++) out[f] = room, room += count;
        std::memset(zero, 0, count * sizeof(double));
        const int side = p.first * LANES;
        for (int f = 0; f < loaded; f += 2)     // two real fields as one complex
        {
            const double *const ar = p.piece(p.in, loaded, column, f), *const ai = ar + side;
            const double *const br = f + 1 < loaded ? ar + 2 * side : zero, *const bi = f + 1 < loaded ? br + side : zero;
            double *const re = in[f], *const im = f + 1 < loaded ? in[f + 1] : zero;
            std::memset(re, 0, count * sizeof(double)), std::memset(im, 0, count * sizeof(double));
            for (int w = 0; w < LANES; w++) re[w] = ar[w], im[w] = f + 1 < loaded ? br[w] : 0;
            for (int q = LANES; q < side; q++)
            {
                const double second = f + 1 < loaded ? br[q] : 0, second_i = f + 1 < loaded ? bi[q] : 0;
                const int back = (n - q / LANES) * LANES + q % LANES;
                re[q] = ar[q] - second_i, im[q] = ai[q] + second;
                re[back] = ar[q] + second_i, im[back] = second - ai[q];
            }
            kernels().transform(p.plan, im, re, wi, wr);
        }
        act(thread, column, in, out);
        const double share = 0.5 / (static_cast<double>(n) * p.middle * p.last);
        for (int f = 0; f < made; f += 2)
        {
            double *const re = out[f], *const im = out[f + 1];
            if (f + 1 == made) std::memset(im, 0, count * sizeof(double));
            kernels().transform(p.plan, re, im, wr, wi);
            double *const ar = p.piece(p.out, made, column, f), *const ai = ar + side;
            double *const br = f + 1 < made ? ar + 2 * side : nullptr;
            for (int q = 0; q < side; q++)
            {
                const int back = q < LANES ? q : (n - q / LANES) * LANES + q % LANES;
                ar[q] = share * (re[q] + re[back]), ai[q] = share * (im[q] - im[back]);
                if (br) br[q] = share * (im[q] + im[back]), br[side + q] = share * (re[back] - re[q]);
            }
        }
    });
}

void Flow::rates(const double* state, double* to)
{
    Parts& p = *own;
    const int d = p.d, made = law.newton ? pairs : pairs * (d + 2), loaded = law.newton ? d : d + d * d + pairs;
    columns(state, loaded, made, [&](int, int, double* const* in, double* const* out)
    { kernels().products(d, !law.newton, in, out, p.n * LANES); });

    double push = 0;
    const auto pushed = [&](double kk) { return kk > 0 && kk <= law.reach * law.reach; };
    if (law.power > 0)
    {
        double low = 0;                         // the mean of |u|^2 at the wave numbers that are driven
        for (int i = 0; i < d; i++)
            for (int k = 0; k < p.first; k++)
                for (std::size_t q = 0; q < p.slab; q++)
                {
                    const double kk = k * k + p.kept[1][q] * p.kept[1][q] + p.kept[2][q] * p.kept[2][q];
                    if (!pushed(kk)) continue;
                    const double *const re = state + p.one * i + p.slab * k + q, im = re[p.slab * p.first];
                    low += (k ? 2 : 1) * (*re * *re + im * im);
                }
        push = low > 0 ? law.power / low : 0;
    }
    double mean[6] = {};                        // Theta over the box
    for (int s = 0; s < pairs && !law.newton; s++) mean[s] = state[p.one * (d + s)] + (s < d ? law.heat : 0);

    const std::size_t imaginary = p.slab * p.first;
    p.each(p.first, [&](int thread, int k)
    {
        double* const room = p.room[thread].get();
        double *const fr = room + p.room[thread].size - 2 * p.slab - 32, *const fi = fr + p.slab;
        const auto at = [&](double* all, int field) { return all + p.one * field + p.slab * k; };
        for (int f = 0; f < d + pairs; f++) std::memset(at(to, f), 0, p.slab * sizeof(double)), std::memset(at(to, f) + imaginary, 0, p.slab * sizeof(double));
        // to -= i k_axis F
        const auto less_slope = [&](int field, int axis, const double* re, const double* im)
        {
            double *const r = at(to, field), *const i = r + imaginary;
            const double* const along = p.kept[axis].data();
            if (axis == 0) for (std::size_t q = 0; q < p.slab; q++) r[q] += k * im[q], i[q] -= k * re[q];
            else for (std::size_t q = 0; q < p.slab; q++) r[q] += along[q] * im[q], i[q] -= along[q] * re[q];
        };
        const auto axis = [d](int i) { return i == 0 ? 0 : d == 2 ? 2 : i; };
        for (int i = 0; i < d; i++)
            for (int j = i; j < d; j++)
            {
                const int s = place(d, i, j);
                p.close(fr, fi, made, s, k, room);
                if (!law.newton)
                {
                    const double *const re = state + p.one * (d + s) + p.slab * k, *const im = re + imaginary;
                    for (std::size_t q = 0; q < p.slab; q++) fr[q] += re[q], fi[q] += im[q];
                }
                less_slope(i, axis(j), fr, fi);
                if (i != j) less_slope(j, axis(i), fr, fi);
            }
        double *ur[3] = {}, *ui[3] = {};
        for (int i = 0; i < d; i++) ur[i] = at(to, i), ui[i] = ur[i] + imaginary;
        for (std::size_t q = 0; q < p.slab; q++)
        {
            const double number[3] = {static_cast<double>(k), d == 2 ? p.kept[2][q] : p.kept[1][q], d == 2 ? 0 : p.kept[2][q]};
            double kk = 0, pr = 0, pi = 0;
            for (int i = 0; i < d; i++) kk += number[i] * number[i];
            if (kk == 0) continue;
            if (push > 0 && pushed(kk))
                for (int i = 0; i < d; i++)
                {
                    const double* const from = state + p.one * i + p.slab * k + q;
                    ur[i][q] += push * from[0], ui[i][q] += push * from[imaginary];
                }
            for (int i = 0; i < d; i++) pr += number[i] * ur[i][q], pi += number[i] * ui[i][q];
            for (int i = 0; i < d; i++) ur[i][q] -= number[i] * pr / kk, ui[i][q] -= number[i] * pi / kk;
        }
        if (law.newton) return;
        for (int s = 0; s < pairs; s++)
        {
            for (int j = 0; j < d; j++)
            {
                p.close(fr, fi, made, pairs + j * pairs + s, k, room);
                less_slope(d + s, axis(j), fr, fi);
            }
            p.close(fr, fi, made, pairs + d * pairs + s, k, room);
            double *const r = at(to, d + s), *const i = r + imaginary;
            for (std::size_t q = 0; q < p.slab; q++) r[q] -= fr[q], i[q] -= fi[q];
        }
        if (!law.cut) return;
        for (std::size_t q = 0; q < p.slab; q++)
        {
            const double number[3] = {static_cast<double>(k), d == 2 ? p.kept[2][q] : p.kept[1][q], d == 2 ? 0 : p.kept[2][q]};
            double h = 0;                       // k . Theta k
            for (int i = 0; i < d; i++)
                for (int j = 0; j < d; j++) h += number[i] * mean[place(d, i, j)] * number[j];
            h = std::max(h, 0.0);
            const double rate = 2 * h / (1 / law.tau + std::sqrt(3 * h));
            for (int s = 0; s < pairs; s++)
            {
                const double* const from = state + p.one * (d + s) + p.slab * k + q;
                double* const here = at(to, d + s) + q;
                here[0] -= rate * from[0], here[imaginary] -= rate * from[imaginary];
            }
        }
    });
}

void Flow::relax(double* state, double time)
{
    Parts& p = *own;
    const int d = p.d;
    const std::size_t imaginary = p.slab * p.first;
    p.each(p.first, [&](int, int k)
    {
        if (law.newton)
        {
            for (std::size_t q = 0; q < p.slab; q++)
            {
                const double kk = k * k + p.kept[1][q] * p.kept[1][q] + p.kept[2][q] * p.kept[2][q], left = std::exp(-law.heat * law.tau * kk * time);
                for (int i = 0; i < d; i++)
                    for (double* const here : {state + p.one * i + p.slab * k + q, state + p.one * i + p.slab * k + q + imaginary}) *here *= left;
            }
            return;
        }
        const double left = std::exp(-time / law.tau), round = law.bath ? 0 : (1 - left) / d;
        for (const std::size_t part : {std::size_t{0}, imaginary})
        {
            double* here[6];
            for (int s = 0; s < pairs; s++) here[s] = state + p.one * (d + s) + p.slab * k + part;
            for (std::size_t q = 0; q < p.slab; q++)
            {
                double trace = 0;
                for (int i = 0; i < d; i++) trace += here[i][q];
                for (int s = 0; s < pairs; s++) here[s][q] = left * here[s][q] + (s < d ? round * trace : 0);
            }
        }
    });
}

void Flow::step(double dt, int count)
{
    Parts& p = *own;
    double *const y = p.y.get(), *const half = p.half.get(), *const s = p.stage.get();
    double *const a = p.a.get(), *const b = p.b.get(), *const c = p.c.get(), *const e = p.e.get();
    const std::size_t block = 4096;
    const auto all = [&](auto&& act)            // act(the number in the state)
    {
        p.each(static_cast<int>((p.size + block - 1) / block), [&](int, int i)
        { for (std::size_t q = i * block; q < std::min(p.size, (i + 1) * block); q++) act(q); });
    };
    for (int i = 0; i < count; i++)             // Runge and Kutta's fourth order, with the relaxation taken exactly (Lawson)
    {
        rates(y, a);
        all([&](std::size_t q) { half[q] = y[q], s[q] = y[q] + 0.5 * dt * a[q]; });
        relax(half, 0.5 * dt), relax(s, 0.5 * dt);
        rates(s, b);
        all([&](std::size_t q) { s[q] = half[q] + 0.5 * dt * b[q]; });
        rates(s, c);
        all([&](std::size_t q) { s[q] = half[q] + dt * c[q]; });
        relax(s, 0.5 * dt);
        rates(s, e);
        all([&](std::size_t q) { y[q] += dt / 6 * a[q]; });
        relax(y, 0.5 * dt);
        all([&](std::size_t q) { y[q] += dt / 3 * (b[q] + c[q]); });
        relax(y, 0.5 * dt);
        all([&](std::size_t q) { y[q] += dt / 6 * e[q]; });
    }
}

void Flow::set(const double* u, const double* theta)
{
    Parts& p = *own;
    const int d = p.d, made = d + (theta && !law.newton ? pairs : 0), across = p.last / LANES;
    const std::size_t places = static_cast<std::size_t>(p.n) * p.middle * p.last, plane = static_cast<std::size_t>(p.middle) * p.last;
    columns(p.y.get(), 0, made, [&](int, int column, double* const*, double* const* out)
    {
        const std::size_t start = static_cast<std::size_t>(column / across) * p.last + (column % across) * LANES;
        for (int f = 0; f < made; f++)
            for (int x = 0; x < p.n; x++)
                std::memcpy(out[f] + x * LANES, (f < d ? u + places * f : theta + places * (f - d)) + plane * x + start, LANES * sizeof(double));
    });
    std::memset(p.y.get(), 0, p.size * sizeof(double));
    const std::size_t imaginary = p.slab * p.first;
    p.each(p.first, [&](int thread, int k)
    {
        double* const y = p.y.get() + p.slab * k;
        for (int f = 0; f < made; f++) p.close(y + p.one * f, y + p.one * f + imaginary, made, f, k, p.room[thread].get());
        for (std::size_t q = 0; q < p.slab; q++)                                    // no divergence
        {
            const double number[3] = {static_cast<double>(k), d == 2 ? p.kept[2][q] : p.kept[1][q], d == 2 ? 0 : p.kept[2][q]};
            double kk = 0, pr = 0, pi = 0;
            for (int i = 0; i < d; i++) kk += number[i] * number[i], pr += number[i] * y[p.one * i + q], pi += number[i] * y[p.one * i + imaginary + q];
            for (int i = 0; i < d && kk > 0; i++) y[p.one * i + q] -= number[i] * pr / kk, y[p.one * i + imaginary + q] -= number[i] * pi / kk;
        }
    });
    for (int i = 0; i < d && made > d; i++) p.y.get()[p.one * (d + i)] -= law.heat;
}

namespace {

/* What act of columns() got, laid into arrays [field][places]. */
void lay(double* to, std::size_t places, int fields, double* const* in, int n, std::size_t plane, std::size_t start)
{
    for (int f = 0; f < fields && to; f++)
        for (int x = 0; x < n; x++) std::memcpy(to + places * f + plane * x + start, in[f] + x * LANES, LANES * sizeof(double));
}

} // namespace

void Flow::get(double* u, double* gradient, double* theta)
{
    Parts& p = *own;
    const int d = p.d, across = p.last / LANES;
    const std::size_t plane = static_cast<std::size_t>(p.middle) * p.last;
    columns(p.y.get(), d + d * d + (law.newton ? 0 : pairs), 0, [&](int, int column, double* const* in, double* const*)
    {
        const std::size_t start = static_cast<std::size_t>(column / across) * p.last + (column % across) * LANES;
        lay(u, plane * p.n, d, in, p.n, plane, start), lay(gradient, plane * p.n, d * d, in + d, p.n, plane, start);
        if (!law.newton) lay(theta, plane * p.n, pairs, in + d + d * d, p.n, plane, start);
    });
}

void Flow::change(double* u, double* theta)
{
    Parts& p = *own;
    const int d = p.d, across = p.last / LANES;
    const std::size_t plane = static_cast<std::size_t>(p.middle) * p.last;
    double *const y = p.y.get(), *const a = p.a.get();
    rates(y, a);
    const std::size_t imaginary = p.slab * p.first;
    for (int k = 0; k < p.first; k++)
        for (std::size_t q = 0; q < p.slab; q++)
            for (const std::size_t part : {std::size_t{0}, imaginary})
            {
                const std::size_t here = p.slab * k + q + part;
                if (law.newton)
                {
                    const double kk = k * k + p.kept[1][q] * p.kept[1][q] + p.kept[2][q] * p.kept[2][q];
                    for (int i = 0; i < d; i++) a[p.one * i + here] -= law.heat * law.tau * kk * y[p.one * i + here];
                    continue;
                }
                double trace = 0;
                for (int i = 0; i < d; i++) trace += y[p.one * (d + i) + here];
                for (int s = 0; s < pairs; s++)
                    a[p.one * (d + s) + here] -= (y[p.one * (d + s) + here] - (s < d && !law.bath ? trace / d : 0)) / law.tau;
            }
    if (!law.newton) for (int i = 0; i < d; i++) a[p.one * (d + i)] -= law.heat;     // columns() adds it back
    columns(a, d + d * d + (law.newton ? 0 : pairs), 0, [&](int, int column, double* const* in, double* const*)
    {
        const std::size_t start = static_cast<std::size_t>(column / across) * p.last + (column % across) * LANES;
        lay(u, plane * p.n, d, in, p.n, plane, start);
        if (!law.newton) lay(theta, plane * p.n, pairs, in + d + d * d, p.n, plane, start);
    });
}

Measure Flow::measure()
{
    Parts& p = *own;
    const int d = p.d;
    std::vector<Measure> own_part(static_cast<std::size_t>(p.crew.size));
    columns(p.y.get(), d + d * d + (law.newton ? 0 : pairs), 0, [&](int thread, int, double* const* in, double* const*)
    {
        Measure m = own_part[static_cast<std::size_t>(thread)];
        for (int q = 0; q < p.n * LANES; q++)
        {
            double speed = 0, strain = 0, spin = 0;
            for (int i = 0; i < d; i++) speed += in[i][q] * in[i][q];
            for (int i = 0; i < d; i++)
                for (int j = 0; j < d; j++)
                {
                    const double l = in[d + i * d + j][q], back = in[d + j * d + i][q];
                    strain += 0.25 * (l + back) * (l + back), spin += 0.5 * (l - back) * (l - back);
                }
            m.motion += 0.5 * speed, m.strain += strain, m.spin += spin;
            m.most_speed = std::max(m.most_speed, speed), m.most_strain = std::max(m.most_strain, strain);
            if (law.newton) continue;
            double t[6], least, most, volume;
            for (int s = 0; s < pairs; s++) t[s] = in[d + d * d + s][q];
            for (int i = 0; i < d; i++)
            {
                m.warmth += 0.5 * t[i];
                for (int j = 0; j < d; j++) m.exchange -= t[place(d, i, j)] * in[d + i * d + j][q];
            }
            spread(d, t, least, most, volume);
            m.least_heat = std::min(m.least_heat, least), m.most_heat = std::max(m.most_heat, most);
            if (least > 0) m.information += 0.5 * std::log(volume);
            else m.broken += 1;
        }
        own_part[static_cast<std::size_t>(thread)] = m;
    });
    Measure all;
    for (const Measure& m : own_part)
    {
        for (const auto part : {&Measure::motion, &Measure::warmth, &Measure::information, &Measure::exchange, &Measure::strain, &Measure::spin, &Measure::broken})
            all.*part += m.*part;
        for (const auto part : {&Measure::most_heat, &Measure::most_speed, &Measure::most_strain}) all.*part = std::max(all.*part, m.*part);
        all.least_heat = std::min(all.least_heat, m.least_heat);
    }
    const double places = static_cast<double>(p.n) * p.middle * p.last;
    for (const auto part : {&Measure::motion, &Measure::warmth, &Measure::information, &Measure::exchange, &Measure::strain, &Measure::spin, &Measure::broken})
        all.*part /= places;
    all.most_speed = std::sqrt(all.most_speed), all.most_strain = std::sqrt(all.most_strain);
    if (law.newton) all.least_heat = all.most_heat = law.heat;
    return all;
}

double Flow::longest_step()
{
    const Measure m = measure();
    const double fast = m.most_speed + (law.newton ? 0 : std::sqrt(3 * std::max(m.most_heat, 0.0)));
    const double carried = 1.2 / (wide * std::sqrt(law.dimensions) * std::max(fast, 1e-12));
    return law.newton ? carried : std::min(carried, 0.5 * law.tau);
}

} // namespace flowfield
