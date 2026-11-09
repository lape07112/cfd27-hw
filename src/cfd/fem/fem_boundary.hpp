#ifndef __CFD_FEM_BOUNDARY_HPP__
#define __CFD_FEM_BOUNDARY_HPP__

#include "cfd/fem/fem_element.hpp"

namespace cfd {

class ICanonicBoundaryMap {
public:
    virtual ~ICanonicBoundaryMap() = default;

    virtual bool is_on_bound(Point xi) const = 0;
    virtual Point to_internal(Point tau) const = 0;
    virtual JacobiMatrix jacobi(const JacobiMatrix& internal_jacobi) const = 0;
};

class CanonicBoundaryMap1D : public ICanonicBoundaryMap {
public:
    // xi = xi0
    CanonicBoundaryMap1D(Point xi0);
    Point to_internal(Point tau) const override;
    JacobiMatrix jacobi(const JacobiMatrix&) const override;
    bool is_on_bound(Point xi) const override;

private:
    Point xi0_;
};

class CanonicBoundaryMap2D : public ICanonicBoundaryMap {
public:
    // xi  = r.x * tau + xi0.x;
    // eta = r.y * tau + xi0.y;
    CanonicBoundaryMap2D(Vector r, Point xi0);
    Point to_internal(Point tau) const override;
    JacobiMatrix jacobi(const JacobiMatrix& internal_jacobi) const override;
    bool is_on_bound(Point xi) const override;

private:
    Vector r_;
    Point xi0_;
};

class CanonicBoundaryMap3D : public ICanonicBoundaryMap {
public:
    // xi   = rtau.x * tau + rsigma.x * sigma + xi0.x;
    // eta  = rtau.y * tau + rsigma.y * sigma + xi0.y;
    // zeta = rtau.z * tau + rsigma.z * sigma + xi0.z;
    CanonicBoundaryMap3D(Vector rtau, Vector rsigma, Point xi0);
    Point to_internal(Point tau) const override;
    JacobiMatrix jacobi(const JacobiMatrix& internal_jacobi) const override;

private:
    Vector rtau_;
    Vector rsigma_;
    Point xi0_;
};

class BoundaryElementGeometry : public IElementGeometry {
public:
    BoundaryElementGeometry(std::shared_ptr<const IElementGeometry> internal,
                            std::shared_ptr<const ICanonicBoundaryMap> bnd_map);

    Point to_physical(Point) const override;
    JacobiMatrix jacobi(Point) const override;

private:
    std::shared_ptr<const IElementGeometry> internal_;
    std::shared_ptr<const ICanonicBoundaryMap> bnd_map_;
};

class BoundaryElementShape : public IElementShape {
public:
    BoundaryElementShape(std::shared_ptr<const IElementShape> internal,
                         std::shared_ptr<const ICanonicBoundaryMap> bnd_map);

    const std::vector<size_t>& internal_shapes() const;

    size_t size() const override;
    std::vector<double> value(Point tau) const override;

private:
    std::shared_ptr<const IElementShape> internal_;
    std::shared_ptr<const ICanonicBoundaryMap> bnd_map_;
    std::vector<size_t> internal_shapes_;
};

} // namespace cfd
#endif
