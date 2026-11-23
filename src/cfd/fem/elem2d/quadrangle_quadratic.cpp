#include "quadrangle_quadratic.hpp"

using namespace cfd;

///////////////////////////////////////////////////////////////////////////////
// Shape (9 nodes)
///////////////////////////////////////////////////////////////////////////////

size_t QuadrangleQuadraticShape::size() const {
    return 9;
}

std::vector<Point> QuadrangleQuadraticShape::canonic_reference_points() const {
    return {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}, {0, -1}, {1, 0}, {0, 1}, {-1, 0}, {0, 0}};
}

std::vector<double> QuadrangleQuadraticShape::value(Point xi) const {
    auto p0 = [](double x) { return (x * x - x) / 2; };
    auto p1 = [](double x) { return (x * x + x) / 2; };
    auto p2 = [](double x) { return (1 - x * x); };

    double x = xi.x;
    double y = xi.y;
    return {
        p0(x) * p0(y), p1(x) * p0(y), p1(x) * p1(y), p0(x) * p1(y), p2(x) * p0(y),
        p1(x) * p2(y), p2(x) * p1(y), p0(x) * p2(y), p2(x) * p2(y),
    };
}

std::vector<Vector> QuadrangleQuadraticShape::grad(Point xi) const {
    auto p0 = [](double x) { return (x * x - x) / 2; };
    auto p1 = [](double x) { return (x * x + x) / 2; };
    auto p2 = [](double x) { return (1 - x * x); };
    auto d0 = [](double x) { return (2 * x - 1) / 2; };
    auto d1 = [](double x) { return (2 * x + 1) / 2; };
    auto d2 = [](double x) { return -2 * x; };

    double x = xi.x;
    double y = xi.y;

    return {
        {d0(x) * p0(y), p0(x) * d0(y)}, {d1(x) * p0(y), p1(x) * d0(y)}, {d1(x) * p1(y), p1(x) * d1(y)},
        {d0(x) * p1(y), p0(x) * d1(y)}, {d2(x) * p0(y), p2(x) * d0(y)}, {d1(x) * p2(y), p1(x) * d2(y)},
        {d2(x) * p1(y), p2(x) * d1(y)}, {d0(x) * p2(y), p0(x) * d2(y)}, {d2(x) * p2(y), p2(x) * d2(y)},
    };
}

///////////////////////////////////////////////////////////////////////////////
// Shape (8 nodes)
///////////////////////////////////////////////////////////////////////////////

size_t QuadrangleQuadratic8Shape::size() const {
    return 8;
}

std::vector<Point> QuadrangleQuadratic8Shape::canonic_reference_points() const {
    return {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}, {0, -1}, {1, 0}, {0, 1}, {-1, 0}};
}

std::vector<double> QuadrangleQuadratic8Shape::value(Point xi) const {
    double x = xi.x;
    double y = xi.y;
    return {
        0.25 * (-1 + x * y + x * x + y * y - x * x * y - x * y * y),
        0.25 * (-1 - x * y + x * x + y * y - x * x * y + x * y * y),
        0.25 * (-1 + x * y + x * x + y * y + x * x * y + x * y * y),
        0.25 * (-1 - x * y + x * x + y * y + x * x * y - x * y * y),
        0.25 * (2 - 2 * y - 2 * x * x + 2 * x * x * y),
        0.25 * (2 + 2 * x - 2 * y * y - 2 * x * y * y),
        0.25 * (2 + 2 * y - 2 * x * x - 2 * x * x * y),
        0.25 * (2 - 2 * x - 2 * y * y + 2 * x * y * y),
    };
}

std::vector<Vector> QuadrangleQuadratic8Shape::grad(Point xi) const {
    double x = xi.x;
    double y = xi.y;

    return {
        0.25 * Point{y + 2 * x - 2 * x * y - y * y, x + 2 * y - x * x - 2 * x * y},
        0.25 * Point{-y + 2 * x - 2 * x * y + y * y, -x + 2 * y - x * x + 2 * x * y},
        0.25 * Point{y + 2 * x + 2 * x * y + y * y, x + 2 * y + x * x + 2 * x * y},
        0.25 * Point{-y + 2 * x + 2 * x * y - y * y, -x + 2 * y + x * x - 2 * x * y},
        0.25 * Point{-4 * x + 4 * x * y, -2 + 2 * x * x},
        0.25 * Point{2 - 2 * y * y, -4 * y - 4 * x * y},
        0.25 * Point{-4 * x - 4 * x * y, 2 - 2 * x * x},
        0.25 * Point{-2 + 2 * y * y, -4 * y + 4 * x * y},
    };
}

///////////////////////////////////////////////////////////////////////////////
// Shape (5 nodes)
///////////////////////////////////////////////////////////////////////////////

size_t QuadrangleBubbleShape::size() const {
    return 5;
}

std::vector<Point> QuadrangleBubbleShape::canonic_reference_points() const {
    return {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}, {0, 0}};
}

std::vector<double> QuadrangleBubbleShape::value(Point xi) const {
    double x = xi.x;
    double y = xi.y;

    double b = (x + 1) * (x - 1) * (y + 1) * (y - 1);
    return {0.25 * ((1 - x) * (1 - y) - b), 0.25 * ((1 + x) * (1 - y) - b), 0.25 * ((1 + x) * (1 + y) - b),
            0.25 * ((1 - x) * (1 + y) - b), b};
}

std::vector<Vector> QuadrangleBubbleShape::grad(Point xi) const {
    double x = xi.x;
    double y = xi.y;

    double b1 = (y + 1) * (y - 1) * 2 * x;
    double b2 = (x + 1) * (x - 1) * 2 * y;
    return {0.25 * Vector(-1 + y - b1, -1 + x - b2), 0.25 * Vector(1 - y - b1, -1 - x - b2),
            0.25 * Vector(1 + y - b1, 1 + x - b2), 0.25 * Vector(-1 - y - b1, 1 - x - b2), Vector(b1, b2)};
}
