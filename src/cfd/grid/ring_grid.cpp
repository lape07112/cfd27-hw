#include "ring_grid.hpp"
#include "cfd/geom/simplex.hpp"
#include "cfd/grid/vtk.hpp"

#include <cmath>
#include <numbers>
#include <sstream>
#include <stdexcept>

using namespace cfd;

namespace {

std::vector<Point> build_points(size_t n_arc, const std::vector<double>& rad) {
    std::vector<Point> pts;
    pts.reserve(n_arc * rad.size());

    std::vector<double> cosa(n_arc);
    std::vector<double> sina(n_arc);
    const double h_phi = 2.0 * std::numbers::pi / static_cast<double>(n_arc);
    for (size_t iarc = 0; iarc < n_arc; ++iarc) {
        const double phi = static_cast<double>(iarc) * h_phi;
        cosa[iarc] = std::cos(phi);
        sina[iarc] = std::sin(phi);
    }

    for (double r: rad) {
        for (size_t iarc = 0; iarc < n_arc; ++iarc) {
            pts.emplace_back(r * cosa[iarc], r * sina[iarc]);
        }
    }
    return pts;
}

std::vector<double> make_uniform_radii(double r0, double r1, size_t n_rad) {
    if (n_rad < 1) {
        throw std::runtime_error("RingGrid: n_rad must be >= 1");
    }
    if (r0 <= 0.0 || r1 <= r0) {
        throw std::runtime_error("RingGrid: expected 0 < r0 < r1");
    }
    std::vector<double> rad(n_rad + 1);
    for (size_t irad = 0; irad <= n_rad; ++irad) {
        double t = static_cast<double>(irad) / static_cast<double>(n_rad);
        rad[irad] = r0 + (r1 - r0) * t;
    }
    return rad;
}

} // namespace

// ============================================================
// Constructors
// ============================================================

RingGrid::RingGrid(double r0, double r1, size_t n_arc, size_t n_rad)
    : RingGrid(n_arc, make_uniform_radii(r0, r1, n_rad)) {}

RingGrid::RingGrid(size_t n_arc, const std::vector<double>& rad)
    : n_arc_(n_arc),
      n_rad_(rad.size() - 1),
      n_radial_faces_(n_arc_ * n_rad_),
      points_(build_points(n_arc, rad)) {
    if (n_arc_ < 3) {
        throw std::runtime_error("RingGrid: n_arc must be >= 3");
    }
    if (rad.size() < 2) {
        throw std::runtime_error("RingGrid: rad must contain at least 2 values");
    }
    for (size_t i = 1; i < rad.size(); ++i) {
        if (rad[i] <= rad[i - 1]) {
            throw std::runtime_error("RingGrid: rad must be strictly increasing");
        }
    }
    if (rad.front() <= 0.0) {
        throw std::runtime_error("RingGrid: radii must be positive");
    }
}

// ============================================================
// Sizes
// ============================================================

size_t RingGrid::n_points() const {
    return points_.size();
}
size_t RingGrid::n_cells() const {
    return n_rad_ * n_arc_;
}
size_t RingGrid::n_faces() const {
    return n_radial_faces_ + n_arc_ * (n_rad_ + 1);
}
size_t RingGrid::n_arc() const {
    return n_arc_;
}
size_t RingGrid::n_rad() const {
    return n_rad_;
}

// ============================================================
// Indexing
// ============================================================

size_t RingGrid::to_linear_point_index(split_index_t p) const {
    return p.iarc + n_arc_ * p.irad;
}

auto RingGrid::to_split_point_index(size_t ipoint) const -> split_index_t {
    return split_index_t{.iarc = ipoint % n_arc_, .irad = ipoint / n_arc_};
}

size_t RingGrid::to_linear_cell_index(split_index_t c) const {
    return c.iarc + n_arc_ * c.irad;
}

auto RingGrid::to_split_cell_index(size_t icell) const -> split_index_t {
    return split_index_t{.iarc = icell % n_arc_, .irad = icell / n_arc_};
}

// ============================================================
// Geometry (cached)
// ============================================================

Point RingGrid::point(size_t ipoint) const {
    return points_[ipoint];
}

std::vector<Point> RingGrid::points() const {
    return points_;
}

Point RingGrid::cell_center(size_t icell) const {
    cache_.need_cell_geom(*this);
    return cache_.cell_centers[icell];
}

double RingGrid::cell_volume(size_t icell) const {
    cache_.need_cell_geom(*this);
    return cache_.cell_volumes[icell];
}

Vector RingGrid::face_normal(size_t iface) const {
    cache_.need_face_geom(*this);
    return cache_.face_normals[iface];
}

double RingGrid::face_area(size_t iface) const {
    cache_.need_face_geom(*this);
    return cache_.face_areas[iface];
}

Point RingGrid::face_center(size_t iface) const {
    cache_.need_face_geom(*this);
    return cache_.face_centers[iface];
}

// ============================================================
// Topology (cached)
// ============================================================

std::vector<size_t> RingGrid::tab_cell_point(size_t icell) const {
    cache_.need_tab_cell_point(*this);
    return cache_.tab_cell_point[icell];
}

std::array<size_t, 2> RingGrid::tab_face_cell(size_t iface) const {
    cache_.need_tab_face_cell(*this);
    return cache_.tab_face_cell[iface];
}

std::vector<size_t> RingGrid::tab_face_point(size_t iface) const {
    cache_.need_tab_face_point(*this);
    return cache_.tab_face_point[iface];
}

std::vector<size_t> RingGrid::tab_cell_face(size_t icell) const {
    cache_.need_tab_cell_face(*this);
    return cache_.tab_cell_face[icell];
}

// ============================================================
// VTK
// ============================================================

void RingGrid::save_vtk(std::string fname) const {
    std::ofstream fs(fname);
    if (!fs) {
        throw std::runtime_error("RingGrid::save_vtk: cannot open file " + fname);
    }
    VtkUtils::append_header("RingGrid2D", fs);
    VtkUtils::append_points(this->points_, fs);

    fs << "CELLS  " << this->n_cells() << "   " << 5 * this->n_cells() << std::endl;
    for (size_t i = 0; i < this->n_cells(); ++i) {
        auto v = this->tab_cell_point(i);
        fs << 4 << " " << v[0] << " " << v[1] << " " << v[2] << " " << v[3] << std::endl;
    }

    fs << "CELL_TYPES  " << this->n_cells() << std::endl;
    for (size_t i = 0; i < this->n_cells(); ++i) {
        fs << 9 << std::endl; // VTK_QUAD
    }
}

// ============================================================
// Cache
// ============================================================

void RingGrid::Cache::clear() {
    cell_centers.clear();
    cell_volumes.clear();
    face_normals.clear();
    face_areas.clear();
    face_centers.clear();
    tab_cell_point.clear();
    tab_face_cell.clear();
    tab_face_point.clear();
    tab_cell_face.clear();
}

void RingGrid::Cache::need_cell_geom(const RingGrid& grid) {
    if (!cell_centers.empty()) {
        return;
    }
    need_tab_cell_point(grid);
    cell_centers.reserve(grid.n_cells());
    cell_volumes.reserve(grid.n_cells());
    for (size_t icell = 0; icell < grid.n_cells(); ++icell) {
        const auto& cp = tab_cell_point[icell];
        Point p0 = grid.point(cp[0]);
        Point p1 = grid.point(cp[1]);
        Point p2 = grid.point(cp[2]);
        Point p3 = grid.point(cp[3]);
        const double t1 = triangle_area(p0, p1, p2);
        const double t2 = triangle_area(p0, p2, p3);
        const double area = t1 + t2;
        // Center is the intersection of the diagonals for a convex quad.
        Point center = (t1 * (p0 + p1 + p2) + t2 * (p0 + p2 + p3)) / (3 * area);
        // Area as the sum of two triangles' areas.
        cell_centers.push_back(center);
        cell_volumes.push_back(area);
    }
}

void RingGrid::Cache::need_face_geom(const RingGrid& grid) {
    if (!face_normals.empty()) {
        return;
    }
    need_tab_face_point(grid);
    face_normals.reserve(grid.n_faces());
    face_areas.reserve(grid.n_faces());
    face_centers.reserve(grid.n_faces());

    for (size_t iface = 0; iface < grid.n_faces(); ++iface) {
        const auto& fp = tab_face_point[iface];
        Point p0 = grid.point(fp[0]);
        Point p1 = grid.point(fp[1]);
        Vector t = p1 - p0;
        double len = vector_abs(t);
        // Rotate tangent by +90° (CCW) so the normal points from cell_minus
        // to cell_plus, and outward for boundary faces.
        face_normals.push_back(Vector(-t.y / len, t.x / len));
        face_areas.push_back(len);
        face_centers.push_back(0.5 * (p0 + p1));
    }
}

void RingGrid::Cache::need_tab_cell_point(const RingGrid& grid) {
    if (!tab_cell_point.empty()) {
        return;
    }
    tab_cell_point.reserve(grid.n_cells());
    const size_t n_arc = grid.n_arc_;
    for (size_t icell = 0; icell < grid.n_cells(); ++icell) {
        auto [iarc, irad] = grid.to_split_cell_index(icell);
        size_t iarc_next = (iarc + 1) % n_arc;
        // CCW order: inner-start, inner-end, outer-end, outer-start.
        tab_cell_point.push_back({
            grid.to_linear_point_index({iarc_next, irad}),
            grid.to_linear_point_index({iarc, irad}),
            grid.to_linear_point_index({iarc, irad + 1}),
            grid.to_linear_point_index({iarc_next, irad + 1}),
        });
    }
}

void RingGrid::Cache::need_tab_face_point(const RingGrid& grid) {
    if (!tab_face_point.empty()) {
        return;
    }
    tab_face_point.reserve(grid.n_faces());
    const size_t n_arc = grid.n_arc_;
    const size_t n_rad = grid.n_rad_;

    // radial faces
    for (size_t irad = 0; irad < n_rad; ++irad) {
        for (size_t iarc = 0; iarc < n_arc; ++iarc) {
            tab_face_point.push_back({
                grid.to_linear_point_index({iarc, irad + 1}),
                grid.to_linear_point_index({iarc, irad}),
            });
        }
    }

    // arc faces
    for (size_t irad = 0; irad <= n_rad; ++irad) {
        for (size_t iarc = 0; iarc < n_arc; ++iarc) {
            tab_face_point.push_back({
                grid.to_linear_point_index({iarc, irad}),
                grid.to_linear_point_index({(iarc + 1) % n_arc, irad}),
            });
        }
    }
}

void RingGrid::Cache::need_tab_face_cell(const RingGrid& grid) {
    if (!tab_face_cell.empty()) {
        return;
    }
    tab_face_cell.reserve(grid.n_faces());
    const size_t n_arc = grid.n_arc_;

    // Radial faces
    for (size_t irad = 0; irad < grid.n_rad_; ++irad) {
        for (size_t iarc = 0; iarc < n_arc; ++iarc) {
            size_t iarc_prev = (iarc == 0) ? (n_arc - 1) : (iarc - 1);
            size_t cell_minus = grid.to_linear_cell_index({iarc_prev, irad});
            size_t cell_plus = grid.to_linear_cell_index({iarc, irad});
            tab_face_cell.push_back({cell_minus, cell_plus});
        }
    }

    // Arc faces
    for (size_t irad = 0; irad <= grid.n_rad_; ++irad) {
        for (size_t iarc = 0; iarc < n_arc; ++iarc) {
            size_t cell_minus = grid.to_linear_cell_index({iarc, irad - 1});
            size_t cell_plus = grid.to_linear_cell_index({iarc, irad});
            if (irad == 0) {
                tab_face_cell.push_back({INVALID_INDEX, cell_plus});
            } else if (irad == grid.n_rad_) {
                tab_face_cell.push_back({cell_minus, INVALID_INDEX});
            } else {
                tab_face_cell.push_back({cell_minus, cell_plus});
            }
        }
    }
}

void RingGrid::Cache::need_tab_cell_face(const RingGrid& grid) {
    if (!tab_cell_face.empty()) {
        return;
    }
    tab_cell_face.reserve(grid.n_cells());
    const size_t n_arc = grid.n_arc_;
    const size_t n_radial = grid.n_radial_faces_;

    for (size_t icell = 0; icell < grid.n_cells(); ++icell) {
        auto [iarc, irad] = grid.to_split_cell_index(icell);
        // Consistent with tab_cell_point CCW edges:
        //   edge 0: n0 -> n1  (inner arc)
        //   edge 1: n1 -> n2  (left radial)
        //   edge 2: n2 -> n3  (outer arc)
        //   edge 3: n3 -> n0  (right radial)
        size_t face_inner = n_radial + irad * n_arc + iarc;
        size_t face_left = irad * n_arc + iarc;
        size_t face_outer = n_radial + (irad + 1) * n_arc + iarc;
        size_t face_right = irad * n_arc + (iarc + 1) % n_arc;
        tab_cell_face.push_back({face_inner, face_left, face_outer, face_right});
    }
}
