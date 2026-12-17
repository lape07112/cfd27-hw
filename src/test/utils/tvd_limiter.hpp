#ifndef CFD_TVD_LIMITER_HPP
#define CFD_TVD_LIMITER_HPP

#include "cfd/mat/csrmat.hpp"

namespace cfd {

enum class Limiter {
    UPWIND,
    CENTRAL,
    MINMOD,
    SUPERBEE // task_2
};

template<Limiter L>
double limiter([[maybe_unused]] double r) {
    if constexpr (L == Limiter::UPWIND) {
        return 0.0;
    } else if constexpr (L == Limiter::CENTRAL) {
        return 1.0;
    } else if constexpr (L == Limiter::MINMOD) {
        return std::max(0.0, std::min(1.0, r));
    } else if constexpr (L == Limiter::SUPERBEE) { // task 2
        return std::max({0.0, std::min(2.0 * r, 1.0), std::min(r, 2.0)});
    } else {
        static_assert(false);
    }
}

[[maybe_unused]] inline double compute_slope_ratio(double u_prev, double u, double u_next) {
    constexpr static double SLOPE_RATIO_EPS = 1e-12;
    double num = u - u_prev;
    double den = u_next - u;
    if (std::abs(den) < SLOPE_RATIO_EPS) {
        den = (den >= 0) ? SLOPE_RATIO_EPS : -SLOPE_RATIO_EPS;
    }
    return num / den;
}

} // namespace cfd
#endif
