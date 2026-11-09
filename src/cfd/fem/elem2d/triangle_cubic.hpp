#ifndef __CFD_FEM_TRIANGLE_CUBIC_HPP__
#define __CFD_FEM_TRIANGLE_CUBIC_HPP__

#include "cfd/fem/fem_element.hpp"

namespace cfd {

///////////////////////////////////////////////////////////////////////////////
// Shape, 10 node cubic
///////////////////////////////////////////////////////////////////////////////
class TriangleCubicShape : public IElementShape {
public:
    size_t size() const override;
    std::vector<Point> canonic_reference_points() const override;
    std::vector<double> value(Point xi) const override;
    std::vector<Vector> grad(Point xi) const override;
};

} // namespace cfd

#endif
