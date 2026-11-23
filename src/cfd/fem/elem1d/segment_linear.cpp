#include "segment_linear.hpp"
#include "cfd/fem/fem_boundary.hpp"

using namespace cfd;

///////////////////////////////////////////////////////////////////////////////
// BasicSegmentGeometry
///////////////////////////////////////////////////////////////////////////////
BasicSegmentGeometry::BasicSegmentGeometry(Point p0, Point p1) : p0_(p0), p1_(p1) {}

std::shared_ptr<ICanonicBoundaryMap> BasicSegmentGeometry::build_boundary_map(
    const std::vector<Point>& physical_points) const {
    if (vector_abs(physical_points[0] - p0_) < 1e-8) {
        return std::make_shared<CanonicBoundaryMap1D>(Point{-1.0});
    } else {
        return std::make_shared<CanonicBoundaryMap1D>(Point{1.0});
    }
}

///////////////////////////////////////////////////////////////////////////////
// SegmentLinearGeometry
///////////////////////////////////////////////////////////////////////////////
SegmentLinearGeometry::SegmentLinearGeometry(Point p0, Point p1) : BasicSegmentGeometry(p0, p1), p0_(p0), p1_(p1) {
    double modj = vector_abs(p1 - p0) / 2;
    jac_.j11 = modj;
    jac_.modj = modj;
}

JacobiMatrix SegmentLinearGeometry::jacobi(Point) const {
    return jac_;
}

Point SegmentLinearGeometry::to_physical(Point xi) const {
    double t = (xi.x + 1) / 2.0;
    return (1 - t) * p0_ + t * p1_;
}

Point SegmentLinearGeometry::to_canonic(Point p) const {
    double t = (p.x - p0_.x) / (p1_.x - p0_.x);
    return Point{2 * t - 1};
}

Point SegmentLinearGeometry::canonic_center() const {
    return {0};
}

///////////////////////////////////////////////////////////////////////////////
// Shape
///////////////////////////////////////////////////////////////////////////////
size_t SegmentLinearShape::size() const {
    return 2;
}

std::vector<Point> SegmentLinearShape::canonic_reference_points() const {
    return {Point(-1), Point(1)};
}

std::vector<double> SegmentLinearShape::value(Point xi_) const {
    double xi = xi_.x;
    return {(1 - xi) / 2, (1 + xi) / 2};
}

std::vector<Vector> SegmentLinearShape::grad(Point) const {
    return {Vector{-0.5}, Vector{0.5}};
}

std::vector<std::array<double, 6>> SegmentLinearShape::upper_hessian(Point) const {
    return {{0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}};
}
