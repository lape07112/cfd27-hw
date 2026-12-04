#ifndef CFD_COMMON_HPP
#define CFD_COMMON_HPP

#include "macros.hpp"
#include <algorithm>
#include <cstddef>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cfd {

/**
 * @brief invalid index
 *
 * Used in grid connectivity tables to define blank connection
 */
[[maybe_unused]] constexpr size_t INVALID_INDEX = (size_t)-1;

template<class T>
constexpr T pow2(const T& x) {
    return x * x;
};

template<class T>
constexpr T pow3(const T& x) {
    return x * x * x;
};

template<class T>
constexpr T pow4(const T& x) {
    return x * x * x * x;
};

} // namespace cfd

#endif
