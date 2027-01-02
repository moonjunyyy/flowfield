#include "device/device.h"
#include "cells_card.h"
#include "gas_card.h"
#include "net_card.h"

#include <string>

/* The text that both compilers are given: what each solver of this extension wrote. */
namespace {
const std::string& text()
{
    static const std::string all = std::string(KERNEL_WORDS) + flowfield::GAS_KERNELS + flowfield::CELLS_KERNELS + flowfield::NET_KERNELS;
    return all;
}
}
const char* const m00nny::device::KERNELS = text().c_str();
