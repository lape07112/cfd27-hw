#ifndef __CFD_NUMERIC_INTEGRATION_GAUSSIAN_POINT_HPP__
#define __CFD_NUMERIC_INTEGRATION_GAUSSIAN_POINT_HPP__

#include "cfd/numeric_integration/quadrature.hpp"
#include <memory>

namespace cfd {

std::shared_ptr<const Quadrature> quadrature_point();

} // namespace cfd
#endif
