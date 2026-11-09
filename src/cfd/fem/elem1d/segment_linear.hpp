#ifndef __CFD_FEM_SEGMENT_LINEAR_HPP__
#define __CFD_FEM_SEGMENT_LINEAR_HPP__

#include "cfd/fem/fem_element.hpp"

namespace cfd {

///////////////////////////////////////////////////////////////////////////////
// Geometry
///////////////////////////////////////////////////////////////////////////////
class SegmentLinearGeometry : public IElementGeometry {
public:
    SegmentLinearGeometry(Point p0, Point p1);

    JacobiMatrix jacobi(Point xi) const override;
    Point to_physical(Point xi) const override;
    Point to_canonic(Point p) const override;
    Point canonic_center() const override;
    std::shared_ptr<ICanonicBoundaryMap> build_boundary_map(const std::vector<Point>& physical_points) const override;

private:
    Point p0_, p1_;
    JacobiMatrix jac_;
};

///////////////////////////////////////////////////////////////////////////////
// Shape
///////////////////////////////////////////////////////////////////////////////
class SegmentLinearShape : public IElementShape {
public:
    size_t size() const override;
    std::vector<Point> canonic_reference_points() const override;
    std::vector<double> value(Point xi) const override;
    std::vector<Vector> grad(Point xi) const override;
    std::vector<std::array<double, 6>> upper_hessian(Point xi) const override;
};

} // namespace cfd
#endif
