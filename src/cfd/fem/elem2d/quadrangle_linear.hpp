#ifndef __CFD_FEM_QUADRANGLE_LINEAR_HPP__
#define __CFD_FEM_QUADRANGLE_LINEAR_HPP__

#include "cfd/fem/fem_element.hpp"

namespace cfd {

///////////////////////////////////////////////////////////////////////////////
// BasicGeometry
///////////////////////////////////////////////////////////////////////////////
class BasicQuadrangleGeometry : public IElementGeometry {
public:
    virtual ~BasicQuadrangleGeometry() = default;

    BasicQuadrangleGeometry(Point p0, Point p1, Point p2, Point p3);

    std::shared_ptr<ICanonicBoundaryMap> build_boundary_map(const std::vector<Point>& physical_points) const override;

    Point canonic_center() const override {
        return Point{0, 0};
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
    Point p3() const {
        return p3_;
    }

private:
    Point p0_, p1_, p2_, p3_;
};

///////////////////////////////////////////////////////////////////////////////
// Geometry
///////////////////////////////////////////////////////////////////////////////
class QuadrangleLinearGeometry : public BasicQuadrangleGeometry {
public:
    QuadrangleLinearGeometry(Point p0, Point p1, Point p2, Point p3);

    JacobiMatrix jacobi(Point xi) const override;
    Point to_physical(Point xi) const override;

private:
    Point p0_, p1_, p2_, p3_;
    Point _c_1, _c_xi, _c_eta, _c_xieta;
};

///////////////////////////////////////////////////////////////////////////////
// Shape
///////////////////////////////////////////////////////////////////////////////
class QuadrangleLinearShape : public IElementShape {
public:
    size_t size() const override;
    std::vector<Point> canonic_reference_points() const override;
    std::vector<double> value(Point xi) const override;
    std::vector<Vector> grad(Point xi) const override;
};

class Quadrangle_Sqr0_Linear123 : public IElementShape {
public:
    size_t size() const override;
    std::vector<Point> canonic_reference_points() const override;
    std::vector<double> value(Point xi) const override;
    std::vector<Vector> grad(Point xi) const override;

private:
    QuadrangleLinearShape linear_;
};

class Quadrangle_Cub0_Linear123 : public IElementShape {
public:
    size_t size() const override;
    std::vector<Point> canonic_reference_points() const override;
    std::vector<double> value(Point xi) const override;
    std::vector<Vector> grad(Point xi) const override;

private:
    QuadrangleLinearShape linear_;
};

} // namespace cfd

#endif
