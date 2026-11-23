#ifndef CFD_GEOM_RING_GRID2_HPP
#define CFD_GEOM_RING_GRID2_HPP

#include "cfd/grid/i_grid.hpp"

namespace cfd {

class RingGrid : public IGrid2D {
public:
    struct split_index_t {
        size_t iarc;
        size_t irad;
    };

    RingGrid(double r0, double r1, size_t n_arc, size_t n_rad);
    RingGrid(size_t n_arc, const std::vector<double>& rad);

    size_t n_points() const override;
    size_t n_cells() const override;
    size_t n_faces() const override;
    Point point(size_t ipoint) const override;
    Point cell_center(size_t icell) const override;
    double cell_volume(size_t icell) const override;
    Vector face_normal(size_t iface) const override;
    double face_area(size_t iface) const override;
    Point face_center(size_t iface) const override;
    std::vector<Point> points() const override;
    // two lower_arc points then two upper_arc points in ccw
    std::vector<size_t> tab_cell_point(size_t icell) const override;
    // lower_arc, left, upper_arc, right
    std::array<size_t, 2> tab_face_cell(size_t iface) const override;
    std::vector<size_t> tab_face_point(size_t iface) const override;
    std::vector<size_t> tab_cell_face(size_t icell) const override;
    void save_vtk(std::string fname) const override;

    size_t n_arc() const;
    size_t n_rad() const;
    size_t to_linear_point_index(split_index_t point_split_index) const;
    split_index_t to_split_point_index(size_t ipoint) const;
    size_t to_linear_cell_index(split_index_t cell_split_index) const;
    split_index_t to_split_cell_index(size_t icell) const;

private:
    const size_t n_arc_;
    const size_t n_rad_;
    const size_t n_radial_faces_;
    const std::vector<Point> points_;

    struct Cache {
        std::vector<Point> cell_centers;
        std::vector<double> cell_volumes;
        std::vector<Vector> face_normals;
        std::vector<double> face_areas;
        std::vector<Point> face_centers;
        std::vector<std::vector<size_t>> tab_cell_point;
        std::vector<std::array<size_t, 2>> tab_face_cell;
        std::vector<std::vector<size_t>> tab_face_point;
        std::vector<std::vector<size_t>> tab_cell_face;

        void clear();
        void need_cell_geom(const RingGrid&);
        void need_face_geom(const RingGrid&);
        void need_tab_cell_point(const RingGrid&);
        void need_tab_face_cell(const RingGrid&);
        void need_tab_face_point(const RingGrid&);
        void need_tab_cell_face(const RingGrid&);
    };
    mutable Cache cache_;
};

} // namespace cfd

#endif
