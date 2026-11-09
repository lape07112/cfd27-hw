#include "cfd/fem/fem_boundary.hpp"

using namespace cfd;

CanonicBoundaryMap1D::CanonicBoundaryMap1D(Point xi0) : xi0_(xi0) {}

Point CanonicBoundaryMap1D::to_internal(Point) const {
    return xi0_;
}
JacobiMatrix CanonicBoundaryMap1D::jacobi(const JacobiMatrix&) const {
    JacobiMatrix ret{};
    ret.modj = 1.0;
    return ret;
}
bool CanonicBoundaryMap1D::is_on_bound(Point xi) const {
    return (std::abs(xi.x - xi0_.x) < 1e-8);
};

CanonicBoundaryMap2D::CanonicBoundaryMap2D(Vector r, Point xi0) : r_(r), xi0_(xi0) {}

Point CanonicBoundaryMap2D::to_internal(Point tau) const {
    return {r_.x * tau.x + xi0_.x, r_.y * tau.x + xi0_.y};
}
JacobiMatrix CanonicBoundaryMap2D::jacobi(const JacobiMatrix& internal_jacobi) const {
    JacobiMatrix ret{};
    Vector v{internal_jacobi.j11 * r_.x + internal_jacobi.j12 * r_.y,
             internal_jacobi.j21 * r_.x + internal_jacobi.j22 * r_.y};
    ret.modj = vector_abs(v);
    return ret;
}
bool CanonicBoundaryMap2D::is_on_bound(Point xi) const {
    Vector d = xi - xi0_;
    double r2 = r_.x * r_.x + r_.y * r_.y;
    // 1) collinearity: cross(d, r) == 0
    if (std::abs(d.x * r_.y - d.y * r_.x) > 1e-8 * std::sqrt(r2)) {
        return false;
    }
    // 2) tau in [-1, 1]
    double tau = (d.x * r_.x + d.y * r_.y) / r2;
    return (tau >= -1.0 - 1e-8) && (tau <= 1.0 + 1e-8);
}

CanonicBoundaryMap3D::CanonicBoundaryMap3D(Vector rtau, Vector rsigma, Point xi0)
    : rtau_(rtau),
      rsigma_(rsigma),
      xi0_(xi0) {}

Point CanonicBoundaryMap3D::to_internal(Point tau) const {
    // xi   = r_tau.x * tau + r_sigma.x * sigma + xi0.x;
    // eta  = r_tau.y * tau + r_sigma.y * sigma + xi0.y;
    // zeta = r_tau.z * tau + r_sigma.z * sigma + xi0.z;
    return {rtau_.x * tau.x + rsigma_.x * tau.y + xi0_.x, rtau_.y * tau.x + rsigma_.y * tau.y + xi0_.y,
            rtau_.z * tau.x + rsigma_.z * tau.y + xi0_.z};
}

JacobiMatrix CanonicBoundaryMap3D::jacobi(const JacobiMatrix& internal_jacobi) const {
    JacobiMatrix ret{};
    Vector v1{internal_jacobi.j11 * rtau_.x + internal_jacobi.j12 * rtau_.y + internal_jacobi.j13 * rtau_.z,
              internal_jacobi.j21 * rtau_.x + internal_jacobi.j22 * rtau_.y + internal_jacobi.j23 * rtau_.z,
              internal_jacobi.j31 * rtau_.x + internal_jacobi.j32 * rtau_.y + internal_jacobi.j33 * rtau_.z};

    Vector v2{internal_jacobi.j11 * rsigma_.x + internal_jacobi.j12 * rsigma_.y + internal_jacobi.j13 * rsigma_.z,
              internal_jacobi.j21 * rsigma_.x + internal_jacobi.j22 * rsigma_.y + internal_jacobi.j23 * rsigma_.z,
              internal_jacobi.j31 * rsigma_.x + internal_jacobi.j32 * rsigma_.y + internal_jacobi.j33 * rsigma_.z};

    ret.modj = vector_abs(cross_product(v1, v2));
    return ret;
}

BoundaryElementGeometry::BoundaryElementGeometry(std::shared_ptr<const IElementGeometry> internal,
                                                 std::shared_ptr<const ICanonicBoundaryMap> bnd_map)
    : internal_(internal),
      bnd_map_(bnd_map) {}

Point BoundaryElementGeometry::to_physical(Point tau) const {
    return internal_->to_physical(bnd_map_->to_internal(tau));
}

JacobiMatrix BoundaryElementGeometry::jacobi(Point tau) const {
    JacobiMatrix internal_jacobi = internal_->jacobi(bnd_map_->to_internal(tau));
    return bnd_map_->jacobi(internal_jacobi);
};

BoundaryElementShape::BoundaryElementShape(std::shared_ptr<const IElementShape> internal,
                                           std::shared_ptr<const ICanonicBoundaryMap> bnd_map)
    : internal_(internal),
      bnd_map_(bnd_map) {

    auto internal_canonic_points = internal_->canonic_reference_points();
    for (size_t ishape = 0; ishape < internal_->size(); ++ishape) {
        if (bnd_map_->is_on_bound(internal_canonic_points[ishape])) {
            internal_shapes_.push_back(ishape);
        }
    }
}

size_t BoundaryElementShape::size() const {
    return internal_shapes_.size();
}

std::vector<double> BoundaryElementShape::value(Point tau) const {
    std::vector<double> from_internal = internal_->value(bnd_map_->to_internal(tau));
    std::vector<double> ret;
    for (size_t ishape: internal_shapes_) {
        ret.push_back(from_internal[ishape]);
    }
    return ret;
}

const std::vector<size_t>& BoundaryElementShape::internal_shapes() const {
    return internal_shapes_;
}
