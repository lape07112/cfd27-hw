#ifndef CFD_NONLINEAR_SOLVER_HPP
#define CFD_NONLINEAR_SOLVER_HPP

#include <format>
#include <functional>

namespace cfd {

double bisection_solver(std::function<double(double)> func, double lo, double hi, double eps = 1e-8,
                        size_t max_iters = 100);
double golden_section_max_solver(std::function<double(double)> func, double lo, double hi, double eps = 1e-8,
                                 size_t max_iters = 100);

}; // namespace cfd

#endif
