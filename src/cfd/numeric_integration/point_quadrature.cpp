#include "point_quadrature.hpp"

using namespace cfd;

std::shared_ptr<const Quadrature> cfd::quadrature_point() {
    static auto quad = std::make_shared<Quadrature>(std::vector<Point>{{0}}, std::vector<double>{1.0});
    return quad;
}
