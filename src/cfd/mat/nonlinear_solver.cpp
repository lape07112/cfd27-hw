#include "nonlinear_solver.hpp"
#include <format>

using namespace cfd;

double cfd::bisection_solver(std::function<double(double)> func, double lo, double hi, double eps, size_t max_iters) {
    double flo = func(lo);
    double fhi = func(hi);

    if (std::abs(flo) < eps) {
        return lo;
    }
    if (std::abs(fhi) < eps) {
        return hi;
    }
    if (flo * fhi > 0.0) {
        throw std::runtime_error(
            std::format("Bisection solver: same sign at endpoints (f({})={}, f({})={})", lo, flo, hi, fhi));
    }

    double r = 0.0;
    for (size_t iter = 0; iter < max_iters; ++iter) {
        double mid = 0.5 * (lo + hi);
        r = func(mid);
        if (std::abs(r) < eps || 0.5 * (hi - lo) < eps) {
            return mid;
        }
        if (flo * r > 0.0) {
            lo = mid;
            flo = r;
        } else {
            hi = mid;
            fhi = r;
        }
    }
    throw std::runtime_error(std::format("Bisection solver failed to converge with residual={}", r));
}

double cfd::golden_section_max_solver(std::function<double(double)> func, double lo, double hi, double eps,
                                      size_t max_iters) {
    if (lo > hi) {
        throw std::runtime_error(std::format("Golden section solver: invalid interval [{}, {}]", lo, hi));
    }
    if (hi - lo < eps) {
        return 0.5 * (lo + hi);
    }

    constexpr double inv_phi = 0.6180339887498948482; // (sqrt(5) - 1) / 2
    double x1 = hi - inv_phi * (hi - lo);
    double x2 = lo + inv_phi * (hi - lo);
    double f1 = func(x1);
    double f2 = func(x2);

    for (size_t iter = 0; iter < max_iters; ++iter) {
        if (hi - lo < eps) {
            return 0.5 * (lo + hi);
        }
        if (f1 < f2) {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + inv_phi * (hi - lo);
            f2 = func(x2);
        } else {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - inv_phi * (hi - lo);
            f1 = func(x1);
        }
    }

    throw std::runtime_error(std::format("Golden section solver failed to converge with interval width={}", hi - lo));
}
