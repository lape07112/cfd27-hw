#ifndef __CFD_FEM_I_ELEMENT_HPP__
#define __CFD_FEM_I_ELEMENT_HPP__

#include "cfd/geom/jacobi.hpp"
#include "cfd/grid/i_grid.hpp"
#include "cfd/mat/densemat.hpp"
#include "cfd/numeric_integration/quadrature.hpp"
#include <functional>

namespace cfd {
class ICanonicBoundaryMap;

///////////////////////////////////////////////////////////////////////////////
// Element Geometry
///////////////////////////////////////////////////////////////////////////////
class IElementGeometry {
public:
    virtual ~IElementGeometry() = default;

    virtual JacobiMatrix jacobi(Point) const = 0;

    virtual Point to_physical(Point) const = 0;

    virtual Point to_canonic(Point) const {
        _THROW_NOT_IMP_;
    }

    virtual Point canonic_center() const {
        _THROW_NOT_IMP_;
    }

    virtual std::shared_ptr<ICanonicBoundaryMap> build_boundary_map(
        [[maybe_unused]] const std::vector<Point>& physical_points) const {
        _THROW_NOT_IMP_;
    };
};

///////////////////////////////////////////////////////////////////////////////
// Element Shape Functions
///////////////////////////////////////////////////////////////////////////////
class IElementShape {
public:
    virtual ~IElementShape() = default;

    virtual size_t size() const = 0;
    virtual std::vector<double> value(Point) const = 0;
    virtual std::vector<Point> canonic_reference_points() const {
        _THROW_NOT_IMP_;
    }
    virtual std::vector<Vector> grad(Point) const {
        _THROW_NOT_IMP_;
    }
    virtual std::vector<std::array<double, 6>> upper_hessian(Point) const {
        _THROW_NOT_IMP_;
    }
};

///////////////////////////////////////////////////////////////////////////////
// FemElement
///////////////////////////////////////////////////////////////////////////////
struct FemElement {
    std::shared_ptr<const IElementGeometry> geometry;
    std::shared_ptr<const IElementShape> shape;
    std::shared_ptr<const Quadrature> quadrature;
};

//////////////////////////////////////////////////////////////////////////////
// FemElementValue
//////////////////////////////////////////////////////////////////////////////
class FemElementValue {
public:
    FemElementValue(const FemElement* elem, Point xi_point);
    ~FemElementValue();

    const IElementGeometry* geom;
    const IElementShape* shape;
    Point xi;

    double shape_value(size_t i) const;             // N_i at (xi)
    Vector shape_physical_gradient(size_t i) const; // dN_i/dx,dy,dz at xi
    double modj() const;
    const JacobiMatrix* jacobi() const;

    // f -- local element vector: f.size() == basis->size()
    double interpolate(const std::vector<double>& f) const;
    Vector interpolate(const std::vector<Vector>& f) const;
    double divergence(const std::vector<Vector>& f) const;
    double subrange_interpolate(size_t istart, size_t iend, const std::vector<double>& f) const;

private:
    struct Cache;
    std::unique_ptr<Cache> cache_;
};

} // namespace cfd
#endif
