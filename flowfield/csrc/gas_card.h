#ifndef FLOWFIELD_GAS_CARD_H
#define FLOWFIELD_GAS_CARD_H

#include "state.h"

#include <string>

namespace flowfield {

extern const char* const GAS_KERNELS;

/* What gas.cpp does to what a gas keeps, on a card (gas_card.cpp); in 32-bit numbers with `single`. y, here and there: [value][places]. */
class GasCard
{
public:
    GasCard(const State& state, const std::string& device, bool single);
    ~GasCard();
    void put(const double* y);
    void take(double* y);
    void hold(const double* rate, const double* velocity, const double* heat, const double* density);       // as Gas'
    void step(double dt, int count, int& turns);
    double carried_step();
    void push(double* out);

private:
    struct Parts;
    std::unique_ptr<Parts> own;
};

} // namespace flowfield
#endif // FLOWFIELD_GAS_CARD_H
