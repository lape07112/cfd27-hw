#ifndef __CFD_FEM_QUADRANGLE_QUADRATIC_HPP__
#define __CFD_FEM_QUADRANGLE_QUADRATIC_HPP__

#include "cfd/fem/fem_element.hpp"

namespace cfd {

///////////////////////////////////////////////////////////////////////////////
// Shape (9 nodes)
///////////////////////////////////////////////////////////////////////////////
class QuadrangleQuadraticShape : public IElementShape {
public:
    size_t size() const override;
    std::vector<Point> canonic_reference_points() const override;
    std::vector<double> value(Point xi) const override;
    std::vector<Vector> grad(Point xi) const override;
};

///////////////////////////////////////////////////////////////////////////////
// Shape (8 nodes)
///////////////////////////////////////////////////////////////////////////////
class QuadrangleQuadratic8Shape : public IElementShape {
public:
    size_t size() const override;
    std::vector<Point> canonic_reference_points() const override;
    std::vector<double> value(Point xi) const override;
    std::vector<Vector> grad(Point xi) const override;
};

///////////////////////////////////////////////////////////////////////////////
// Shape (5 nodes)
///////////////////////////////////////////////////////////////////////////////
class QuadrangleBubbleShape : public IElementShape {
public:
    size_t size() const override;
    std::vector<Point> canonic_reference_points() const override;
    std::vector<double> value(Point xi) const override;
    std::vector<Vector> grad(Point xi) const override;
};

} // namespace cfd
#endif
