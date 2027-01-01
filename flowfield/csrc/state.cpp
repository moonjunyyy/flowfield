#include "state.h"

namespace flowfield {

State::State(const Law& law, int inner)
    : law(law), ladder(law.dimensions, law.newton ? 2 : law.order), moments(ladder), d(law.dimensions), inner(inner), pairs(d * (d + 1) / 2),
      values(law.newton ? d + 2 : 1 + ladder.fields + (inner > 0))
{
    for (int f = 0; f < ladder.fields; f++) weights.push_back(ways(f));
}

double State::ways(int field) const
{
    const std::vector<int>& I = ladder.directions[field];
    double ways = 1;
    int left = static_cast<int>(I.size());
    for (int i = 0; i < d; i++)
        for (int n = static_cast<int>(std::count(I.begin(), I.end(), i)); n > 0; n--) ways = ways * left-- / n;
    return ways;
}

std::vector<std::array<int, 3>> widest(const Law& law)
{
    std::vector<std::array<int, 3>> waves;
    const int most = static_cast<int>(law.reach), d = law.dimensions;
    for (int a = -most; a <= most; a++)
        for (int b = -most; b <= most; b++)
            for (int c = d == 3 ? -most : 0; c <= (d == 3 ? most : 0); c++)
                if (a * a + b * b + c * c <= law.reach * law.reach && (a > 0 || (a == 0 && (b > 0 || (b == 0 && c > 0))))) waves.push_back({a, b, c});
    return waves;
}

void State::part_of(const double* is, double part[2]) const
{
    double heat = 0;
    for (int i = 0; i < d; i++) heat += is[1 + d + i] / d;
    for (int order = 3; order <= ladder.order; order++)
    {
        double sum = 0;
        for (int f = ladder.first[order]; f < ladder.first[order + 1]; f++)
        {
            sum += weights[f] * is[1 + f] * is[1 + f];
        }
        const double size = std::sqrt(sum) / std::pow(std::max(heat, 1e-300), 0.5 * order), most = order == 3 ? MOST_THIRD : MOST_FOURTH;
        part[order - 3] = most / std::max(size, 1e-300);
    }
}

void State::raise(const double* is, double* m) const
{
    std::copy(is + 1, is + 1 + ladder.fields, m);
    for (const Moments::Term& term : moments.up) m[term.to] += term.share * is[1 + term.cumulant] * m[term.moment];
}

void State::mix(double* is, double share, const double* v, double heat) const
{
    double own[MOST_VALUES], other[MOST_VALUES], even[MOST_VALUES] = {};
    for (int i = 0; i < d; i++) even[1 + i] = v[i], even[1 + d + i] = heat;
    raise(is, own), raise(even, other);
    for (int f = 0; f < ladder.fields; f++) own[f] += share * (other[f] - own[f]), is[1 + f] = own[f];
    for (const Moments::Term& term : moments.up) is[1 + term.to] -= term.share * is[1 + term.cumulant] * own[term.moment];
}

void State::keep(const double* is, double* to, long step) const
{
    const double density = is[0];
    to[0] = density;
    double motion = 0;
    for (int i = 0; i < d; i++) to[(1 + i) * step] = density * is[1 + i], motion += is[1 + i] * is[1 + i];
    if (law.newton) { to[(1 + d) * step] = 0.5 * density * (motion + (d + inner) * is[1 + d]); return; }
    if (ladder.order > 2)
    {
        double m[MOST_VALUES];
        raise(is, m);
        for (int f = d; f < ladder.fields; f++) to[(1 + f) * step] = density * m[f];
    }
    else
        for (int i = 0; i < d; i++)
            for (int j = i; j < d; j++) to[(1 + d + at(d, i, j)) * step] = density * (is[1 + i] * is[1 + j] + is[1 + d + at(d, i, j)]);
    if (inner) to[(values - 1) * step] = density * is[values - 1];
}

void State::read(const double* kept, double* is) const
{
    const double one = 1 / kept[0];
    is[0] = kept[0];
    double motion = 0;
    for (int i = 1; i <= d; i++) is[i] = kept[i] * one, motion += is[i] * is[i];
    if (law.newton) { is[1 + d] = (2 * kept[1 + d] * one - motion) / (d + inner); return; }
    if (ladder.order > 2)
    {
        double m[MOST_VALUES], part[2];
        for (int f = 0; f < ladder.fields; f++) is[1 + f] = m[f] = kept[1 + f] * one;
        for (const Moments::Term& term : moments.up) is[1 + term.to] -= term.share * is[1 + term.cumulant] * m[term.moment];
        part_of(is, part);
        for (int order = 3; order <= ladder.order; order++)
            if (part[order - 3] < 1)
                for (int f = ladder.first[order]; f < ladder.first[order + 1]; f++) is[1 + f] *= part[order - 3];
    }
    else
        for (int i = 0; i < d; i++)
            for (int j = i; j < d; j++) is[1 + d + at(d, i, j)] = kept[1 + d + at(d, i, j)] * one - is[1 + i] * is[1 + j];
    if (inner) is[values - 1] = kept[values - 1] * one;
}

/* What flows in a step stands between two of these halves, so with exp(- step / tau) the friction would be too large by (step / tau)^2 / 12;
with this share it is that of tau for every step (as in lattice Boltzmann ways). */
void State::relax(double* is, double time) const
{
    if (law.newton && !law.bath) return;
    double* const t = is + 1 + d;
    if (law.newton) { t[0] = law.heat; return; }
    const double half = std::min(time / law.tau, 0.999), part = 1 - std::sqrt((1 - half) / (1 + half));
    double heat = law.heat;
    if (!law.bath)
    {
        heat = inner ? inner * is[values - 1] : 0;
        for (int i = 0; i < d; i++) heat += t[i];
        heat /= d + inner;
    }
    if (ladder.order > 2)
    {
        const double v[3] = {is[1], is[2], is[3]};
        mix(is, part, v, heat);
    }
    else for (int s = 0; s < pairs; s++) t[s] += part * ((s < d ? heat : 0) - t[s]);
    if (inner) is[values - 1] += part * (heat - is[values - 1]);
}

/* The two spreads side by side, exactly. */
void State::held(double* is, double time, double rate, const double* v, double heat, double density, double* gave) const
{
    const int freedom = d + inner;
    const double part = -std::expm1(-time * rate), before = is[0];
    const bool kept = std::isnan(density);
    const double old = (1 - part) * before, put = part * (kept ? before : density), all = old + put;
    const double mixed = old * put / (all * all);
    double slip[3], *const t = is + 1 + d, square = 0;
    for (int i = 0; i < d; i++) slip[i] = is[1 + i] - v[i], square += slip[i] * slip[i];
    if (std::isnan(heat))                       // the heat stays, and what the motion loses comes to it
    {
        double sum = square;
        if (law.newton) sum += freedom * t[0];
        else
        {
            for (int i = 0; i < d; i++) sum += t[i];
            if (inner) sum += inner * is[values - 1];
        }
        heat = sum / freedom;
    }
    if (law.newton) t[0] = (old * t[0] + put * heat) / all + mixed * square / freedom;
    else
    {
        if (ladder.order > 2) mix(is, put / all, v, heat);
        else
            for (int i = 0; i < d; i++)
                for (int j = i; j < d; j++)
                {
                    double& one = t[at(d, i, j)];
                    one = (old * one + put * (i == j) * heat) / all + mixed * slip[i] * slip[j];
                }
        if (inner) is[values - 1] = (old * is[values - 1] + put * heat) / all;
    }
    for (int i = 0; i < d; i++)
    {
        if (ladder.order == 2) is[1 + i] -= put / all * slip[i];
        gave[i] = part * slip[i];
    }
    is[0] = all;
}

/* The last zero of the Hermite polynomial of the order + 1, and some more where the spread is not even. */
double State::farthest() const { return ladder.order == 2 ? std::sqrt(3.0) : 1.1 * std::sqrt(ladder.order == 3 ? 3 + std::sqrt(6.0) : 5 + std::sqrt(10.0)); }

} // namespace flowfield
