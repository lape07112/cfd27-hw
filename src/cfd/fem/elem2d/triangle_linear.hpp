#ifndef __CFD_FEM_TRIANGLE_LINEAR_HPP__
#define __CFD_FEM_TRIANGLE_LINEAR_HPP__

#include "cfd/fem/fem_element.hpp"

namespace cfd {

///////////////////////////////////////////////////////////////////////////////
// BasicGeometry
///////////////////////////////////////////////////////////////////////////////
class BasicTriangleGeometry : public IElementGeometry {
public:
    virtual ~BasicTriangleGeometry() = default;

    BasicTriangleGeometry(Point p0, Point p1, Point p2) : p0_(p0), p1_(p1), p2_(p2) {}

    std::shared_ptr<ICanonicBoundaryMap> build_boundary_map(const std::vector<Point>& physical_points) const override;

    Point canonic_center() const override {
        return {1.0 / 3.0, 1.0 / 3.0};
    }

    Point p0() const {
        return p0_;
    }
    Point p1() const {
        return p1_;
    }
    Point p2() const {
        return p2_;
    }

private:
    Point p0_, p1_, p2_;
};

///////////////////////////////////////////////////////////////////////////////
// Geometry
///////////////////////////////////////////////////////////////////////////////
class TriangleLinearGeometry : public BasicTriangleGeometry {
public:
    TriangleLinearGeometry(Point p0, Point p1, Point p2);

    JacobiMatrix jacobi(Point xi) const override;
    Point to_physical(Point xi) const override;
    Point to_canonic(Point p) const override;

private:
    Point p0_, p1_, p2_;
    JacobiMatrix jac_;
};

///////////////////////////////////////////////////////////////////////////////
// Shape
///////////////////////////////////////////////////////////////////////////////
class TriangleLinearShape : public IElementShape {
public:
    size_t size() const override;
    std::vector<Point> canonic_reference_points() const override;
    std::vector<double> value(Point xi) const override;
    std::vector<Vector> grad(Point xi) const override;
};

class TriangleLinearBubbleShape : public IElementShape {
public:
    size_t size() const override;
    std::vector<Point> canonic_reference_points() const override;
    std::vector<double> value(Point xi) const override;
    std::vector<Vector> grad(Point xi) const override;
};

} // namespace cfd

#endif
