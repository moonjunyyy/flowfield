#include "ladder.h"

#include <algorithm>
#include <map>
#include <stdexcept>

namespace flowfield {
namespace {

void part(const std::vector<int>& all, std::size_t next, std::vector<std::vector<int>>& parts, std::vector<std::vector<std::vector<int>>>& out)
{
    if (next == all.size()) { out.push_back(parts); return; }
    for (std::size_t i = 0; i < parts.size(); i++)
    {
        parts[i].push_back(all[next]);
        part(all, next + 1, parts, out);
        parts[i].pop_back();
    }
    parts.push_back({all[next]});
    part(all, next + 1, parts, out);
    parts.pop_back();
}

} // namespace

int Ladder::field(std::vector<int> which) const
{
    std::sort(which.begin(), which.end());
    for (int f = first.at(which.size()); f < fields; f++)
        if (directions[f] == which) return f;
    throw std::logic_error("no such cumulant");
}

Ladder::Ladder(int dimensions, int order) : dimensions(dimensions), order(order)
{
    if (order < 2 || order > 4) throw std::invalid_argument("the velocities are followed up to their 2nd, 3rd or 4th cumulant");
    first.assign(order + 2, 0);
    for (int m = 1; m <= order; m++)
    {
        first[m] = fields;
        std::vector<std::vector<int>> all;
        std::vector<int> one(m, 0);
        while (true)
        {
            all.push_back(one);
            int i = m - 1;
            while (i >= 0 && one[i] == dimensions - 1) i--;
            if (i < 0) break;
            std::fill(one.begin() + i, one.end(), one[i] + 1);
        }
        if (m == 2) std::stable_sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return (a[0] != a[1]) < (b[0] != b[1]); });    // 00, 11, .. first
        for (auto& i : all) directions.push_back(std::move(i)), fields++;
    }
    first[order + 1] = fields;
    std::map<std::vector<int>, double> sum;                             // (to, a, b)
    for (int f = 0; f < fields; f++)
    {
        const std::vector<int>& I = directions[f];
        const int m = static_cast<int>(I.size());
        above.emplace_back();
        for (int l = 0; l < dimensions; l++)
        {
            std::vector<int> next = I;
            next.push_back(l);
            above.back().push_back(m < order ? field(next) : -1);
            for (int in = 1; in < 1 << m; in++)                         // the directions of B
            {
                std::vector<int> a = {l}, b;
                for (int i = 0; i < m; i++) (in >> i & 1 ? b : a).push_back(I[i]);
                sum[{f, field(a), fields + field(b) * dimensions + l}] -= 1;
            }
        }
        std::vector<std::vector<int>> parts;
        std::vector<std::vector<std::vector<int>>> all;
        part(I, 0, parts, all);
        for (const auto& one : all)
        {
            Parting p{f, {}};
            for (const auto& block : one) p.parts.push_back(field(block));
            if (one.size() == 2) halves.push_back(p);
            if (m == 4 && one.size() == 2 && one[0].size() == 2) pairs.push_back(p);
            partings.push_back(std::move(p));
        }
    }
    for (const auto& [key, share] : sum) terms.push_back({key[0], key[1], key[2], share});
}

Moments::Moments(const Ladder& ladder)
{
    // the terms of m_(n R); what is the cumulant of all of n R itself goes to `lead`, false where it is beyond the last
    const auto terms = [&](int to, int n, const std::vector<int>& R, std::vector<Term>& out, bool leads)
    {
        std::map<std::pair<int, int>, double> sum;
        const int m = static_cast<int>(R.size());
        for (int in = 0; in < 1 << m; in++)
        {
            std::vector<int> k = {n}, rest;
            for (int i = 0; i < m; i++) (in >> i & 1 ? k : rest).push_back(R[i]);
            if (static_cast<int>(k.size()) > ladder.order || (rest.empty() && leads)) continue;
            sum[{ladder.field(k), rest.empty() ? -1 : ladder.field(rest)}] += 1;
        }
        for (const auto& [key, share] : sum) out.push_back({to, key.first, key.second, share});
    };
    for (int f = 0; f < ladder.fields; f++)
    {
        const std::vector<int>& I = ladder.directions[f];
        terms(f, I[0], {I.begin() + 1, I.end()}, up, true);
        for (int n = 0; n < ladder.dimensions; n++) terms(f, n, I, over[n], false);
    }
}

} // namespace flowfield
