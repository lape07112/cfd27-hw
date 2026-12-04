#include "triangle_linear.hpp"
#include "cfd/fem/fem_boundary.hpp"

using namespace cfd;

///////////////////////////////////////////////////////////////////////////////
// BasicGeometry
///////////////////////////////////////////////////////////////////////////////
std::shared_ptr<ICanonicBoundaryMap> BasicTriangleGeometry::build_boundary_map(
    const std::vector<Point>& physical_points) const {
    auto find_index = [&](Point p) {
        if (vector_abs(p - p0_) < 1e-8) {
            return 0;
        } else if (vector_abs(p - p1_) < 1e-8) {
            return 1;
        } else if (vector_abs(p - p2_) < 1e-8) {
            return 2;
        }
        throw std::runtime_error("Invalid triangle element boundary face points");
    };
    size_t index0 = find_index(physical_points[0]);
    size_t index1 = find_index(physical_points[1]);

    Vector r;
    Point xi0;
    if (index0 == 0 && index1 == 1) {
        // 0-1
        r.x = 0.5;
        r.y = 0;
        xi0.x = 0.5;
        xi0.y = 0;
    } else if (index0 == 1 && index1 == 2) {
        // 1-2
        r.x = -0.5;
        r.y = 0.5;
        xi0.x = 0.5;
        xi0.y = 0.5;
    } else if (index0 == 2 && index1 == 0) {
        // 2-0
        r.x = 0;
        r.y = -0.5;
        xi0.x = 0;
        xi0.y = 0.5;
    } else {
        throw std::runtime_error("Invalid triangle element boundary points");
    }

    return std::make_shared<CanonicBoundaryMap2D>(r, xi0);
}

///////////////////////////////////////////////////////////////////////////////
// Geometry
///////////////////////////////////////////////////////////////////////////////
TriangleLinearGeometry::TriangleLinearGeometry(Point p0, Point p1, Point p2)
    : BasicTriangleGeometry(p0, p1, p2),
      p0_(p0),
      p1_(p1),
      p2_(p2) {
    jac_.modj = vector_abs(cross_product(p1 - p0, p2 - p0));
    jac_.j11 = p1.x - p0.x;
    jac_.j12 = p2.x - p0.x;
    jac_.j21 = p1.y - p0.y;
    jac_.j22 = p2.y - p0.y;
    jac_.j31 = p1.z - p0.z;
    jac_.j32 = p2.z - p0.z;
}

JacobiMatrix TriangleLinearGeometry::jacobi(Point) const {
    return jac_;
}

Point TriangleLinearGeometry::to_physical(Point canonic_point) const {
    double xi = canonic_point.x;
    double eta = canonic_point.y;
    return (1 - xi - eta) * p0_ + xi * p1_ + eta * p2_;
}

Point TriangleLinearGeometry::to_canonic(Point p) const {
    double A = p1_.x - p0_.x;
    double B = p2_.x - p0_.x;
    double C = p1_.y - p0_.y;
    double D = p2_.y - p0_.y;
    double P = p.x - p0_.x;
    double Q = p.y - p0_.y;

    double det = A * D - B * C;

    if (std::abs(det) < 1e-12) {
        throw std::runtime_error("Degenerate triangle");
    }

    double xi = (P * D - B * Q) / det;
    double eta = (A * Q - P * C) / det;

    return {xi, eta};
}

///////////////////////////////////////////////////////////////////////////////
// Shape
///////////////////////////////////////////////////////////////////////////////
size_t TriangleLinearShape::size() const {
    return 3;
}

std::vector<Point> TriangleLinearShape::canonic_reference_points() const {
    return {Point(0, 0), Point(1, 0), Point(0, 1)};
}

std::vector<double> TriangleLinearShape::value(Point xi_) const {
    double xi = xi_.x;
    double eta = xi_.y;
    return {1 - xi - eta, xi, eta};
}

std::vector<Vector> TriangleLinearShape::grad(Point) const {
    return {Vector(-1, -1), Vector(1, 0), Vector(0, 1)};
}

size_t TriangleLinearBubbleShape::size() const {
    return 4;
}

std::vector<Point> TriangleLinearBubbleShape::canonic_reference_points() const {
    return {Point(0, 0), Point(1, 0), Point(0, 1), Point{1.0 / 3.0, 1.0 / 3.0}};
}

std::vector<double> TriangleLinearBubbleShape::value(Point p) const {
    double lambda1 = 1.0 - p.x - p.y;
    double lambda2 = p.x;
    double lambda3 = p.y;

    double n4 = 9 * lambda1 * lambda2 * lambda3;

    return {lambda1 - n4, lambda2 - n4, lambda3 - n4, 3 * n4};
}

std::vector<Vector> TriangleLinearBubbleShape::grad(Point p) const {
    double dx = 9 * p.y * (1 - 2 * p.x - p.y);
    double dy = 9 * p.x * (1 - 2 * p.y - p.x);
    return {Vector(-1 - dx, -1 - dy), Vector(1 - dx, 0 - dy), Vector(0 - dx, 1 - dy), Vector(3 * dx, 3 * dy)};
}
