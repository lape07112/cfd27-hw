#include "fem_element.hpp"
#include <limits>

using namespace cfd;

struct FemElementValue::Cache {
    std::vector<double> shape;
    std::vector<Vector> grad_shape;

    bool has_jac = false;
    JacobiMatrix jac;
};

FemElementValue::FemElementValue(const FemElement* elem, Point xi_point)
    : geom(elem->geometry.get()),
      shape(elem->shape.get()),
      xi(xi_point),
      cache_(new Cache()) {}

FemElementValue::~FemElementValue(){};

double FemElementValue::shape_value(size_t i) const {
    if (cache_->shape.size() == 0) {
        cache_->shape = shape->value(xi);
    }
    return cache_->shape[i];
}

Vector FemElementValue::shape_physical_gradient(size_t i) const {
    if (cache_->grad_shape.size() == 0) {
        std::vector<Vector> grad_xi = shape->grad(xi);
        for (size_t j = 0; j < grad_xi.size(); ++j) {
            cache_->grad_shape.push_back(gradient_to_physical(*jacobi(), grad_xi[j]));
        }
    }
    return cache_->grad_shape[i];
}

const JacobiMatrix* FemElementValue::jacobi() const {
    if (!cache_->has_jac) {
        cache_->jac = geom->jacobi(xi);
        cache_->has_jac = true;
    }
    return &(cache_->jac);
}

double FemElementValue::modj() const {
    return jacobi()->modj;
}

double FemElementValue::interpolate(const std::vector<double>& f) const {
    double ret = 0;
    for (size_t i = 0; i < shape->size(); ++i) {
        ret += shape_value(i) * f[i];
    }
    return ret;
}

Vector FemElementValue::interpolate(const std::vector<Vector>& f) const {
    Vector ret{0, 0, 0};
    for (size_t i = 0; i < shape->size(); ++i) {
        ret += shape_value(i) * f[i];
    }
    return ret;
}

double FemElementValue::subrange_interpolate(size_t istart, size_t iend, const std::vector<double>& f) const {
    double ret = 0;
    for (size_t i = istart; i < iend; ++i) {
        ret += shape_value(i) * f[i];
    }
    return ret;
}

double FemElementValue::divergence(const std::vector<Vector>& f) const {
    double ret = 0.0;
    for (size_t i = 0; i < shape->size(); ++i) {
        Vector dphi = shape_physical_gradient(i);
        ret += (f[i].x * dphi.x + f[i].y * dphi.y + f[i].z * dphi.z);
    }
    return ret;
}
