#include "cfd/debug/saver.hpp"
#include "cfd/grid/cell_finder.hpp"
#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/regular_grid2d.hpp"
#include "cfd/grid/ring_grid.hpp"
#include "cfd/grid/unstructured_grid2d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd27_test.hpp"
#include "utils/filesystem.hpp"

using namespace cfd;

TEST_CASE("Grid1d", "[grid1]") {
    Grid1D grid(0, 1, 3);

    CHECK(grid.n_points() == 4);
    CHECK(grid.n_cells() == 3);
    CHECK(grid.n_faces() == 4);

    grid.save_vtk("out1.vtk");
    VtkUtils::add_point_data(std::vector<double>{0, 1, 2, 3}, "data1", "out1.vtk");
}

TEST_CASE("RegularGrid2d", "[reggrid2]") {
    RegularGrid2D grid(0, 1, 1, 3, 3, 2);

    CHECK(grid.n_points() == 12);
    CHECK(grid.n_cells() == 6);

    CHECK(grid.to_split_point_index(8)[0] == 0);
    CHECK(grid.to_split_point_index(8)[1] == 2);
    CHECK(grid.to_split_point_index(11)[0] == 3);
    CHECK(grid.to_split_point_index(11)[1] == 2);
    CHECK(grid.to_linear_point_index({0, 0}) == 0);
    CHECK(grid.to_linear_point_index({2, 0}) == 2);
    CHECK(grid.to_linear_point_index({3, 1}) == 7);
    CHECK(grid.cell_center(0).x == Approx(0.1666).margin(1e-2));
    CHECK(grid.cell_center(0).y == Approx(1.5).margin(1e-2));
    CHECK(grid.cell_center(4).x == Approx(0.5).margin(1e-2));
    CHECK(grid.cell_center(4).y == Approx(2.5).margin(1e-2));

    grid.save_vtk("out2.vtk");
    VtkUtils::add_point_data(std::vector<double>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, "data1", "out2.vtk");
}

TEST_CASE("RegularGrid2d-nonuniform", "[reggrid2-nonuni]") {
    std::vector<double> x{10, 12, 15, 16};
    std::vector<double> y{-10, -8, -3};
    RegularGrid2D grid(x, y);

    CHECK(grid.Lx() == Approx(6));
    CHECK(grid.Ly() == Approx(7));
    CHECK(grid.cell_center(4).x == Approx(13.5));
    CHECK(grid.cell_center(4).y == Approx(-5.5));

    CHECK(grid.n_faces() == 17);
    CHECK(grid.face_center(8).x == Approx(15.5));
    CHECK(grid.face_center(8).y == Approx(-3));
    CHECK(grid.face_center(13).x == Approx(10));
    CHECK(grid.face_center(13).y == Approx(-5.5));
    CHECK(grid.face_center(16).x == Approx(16));
    CHECK(grid.face_center(16).y == Approx(-5.5));
    CHECK(grid.face_normal(4).x == Approx(0.0));
    CHECK(grid.face_normal(4).y == Approx(1.0));
    CHECK(grid.face_normal(10).x == Approx(1.0));
    CHECK(grid.face_normal(10).y == Approx(0.0));
    CHECK(grid.face_area(6) == Approx(2));
    CHECK(grid.face_area(12) == Approx(2));
}

TEST_CASE("UnstructuredGrid2d", "[unstructured-grid2]") {
    std::vector<double> x{10, 12, 15, 16};
    std::vector<double> y{-10, -8, -3};
    RegularGrid2D grid(x, y);
    UnstructuredGrid2D ugrid(grid);

    CHECK(ugrid.n_cells() == 6);
    CHECK(ugrid.n_points() == 12);
    CHECK(ugrid.n_faces() == 17);

    CHECK(ugrid.cell_center(4).x == Approx(13.5));
    CHECK(ugrid.cell_center(4).y == Approx(-5.5));

    CHECK(ugrid.face_center(16).x == Approx(15.5));
    CHECK(ugrid.face_center(16).y == Approx(-3));
    CHECK(ugrid.face_center(8).x == Approx(10));
    CHECK(ugrid.face_center(8).y == Approx(-5.5));
    CHECK(ugrid.face_center(13).x == Approx(16));
    CHECK(ugrid.face_center(13).y == Approx(-5.5));
    CHECK(ugrid.face_normal(9).x == Approx(0.0));
    CHECK(ugrid.face_normal(9).y == Approx(-1.0));
    CHECK(ugrid.face_normal(3).x == Approx(1.0));
    CHECK(ugrid.face_normal(3).y == Approx(0.0));
    CHECK(ugrid.face_area(14) == Approx(2));
    CHECK(ugrid.face_area(6) == Approx(2));
}

TEST_CASE("UnstructuredGrid2d, read from vtk", "[unstructured2-vtk]") {
    std::string fn = test_directory_file("hexagrid_50.vtk");
    UnstructuredGrid2D grid = UnstructuredGrid2D::vtk_read(fn);

    CHECK(grid.n_points() == 106);
    CHECK(grid.n_cells() == 52);
    CHECK(grid.cell_volume(0) == Approx(0.00595238).margin(1e-6));
    CHECK(grid.cell_volume(34) == Approx(0.0238095).margin(1e-6));
    CHECK(grid.tab_face_cell(53)[0] == 5);
    CHECK(grid.tab_face_cell(53)[1] == 21);
    CHECK(grid.cell_center(36).x == Approx(0.714286).margin(1e-6));
    CHECK(grid.cell_center(36).y == Approx(0.583333).margin(1e-6));
    CHECK(grid.cell_center(0).x == Approx(0.037037037).margin(1e-6));
    CHECK(grid.cell_center(0).y == Approx(0.037037037).margin(1e-6));
    CHECK(grid.cell_center(7).y == Approx((grid.point(12).y + grid.point(13).y) / 2.0).margin(1e-6));

    CHECK_NOTHROW(grid.save_vtk("hexa.vtk"));
}

TEST_CASE("Load grid from windows build", "[unstructured2-win]") {
    auto grid = UnstructuredGrid2D::vtk_read(test_directory_file("pebigrid_from_win.vtk"));
    CHECK(grid.n_cells() == 1022);
}

TEST_CASE("boundary entities", "[boundary-entities]") {
    auto grid = UnstructuredGrid2D::vtk_read(test_directory_file("hexagrid_50.vtk"));
    auto b_points = grid.boundary_points();
    auto b_faces = grid.boundary_faces();
    auto b_cells = grid.boundary_cells();
    CHECK(b_faces.size() == 29);
    CHECK(b_points.size() == 29);
    CHECK(b_cells.size() == 25);
    CHECK(b_points[0] == 0);
    CHECK(b_points[17] == 17);
    CHECK(b_points[18] == 21);
    CHECK(b_cells[0] == 0);
    CHECK(b_cells[24] == 51);
}

TEST_CASE("point->cell", "[tab-point-cell]") {
    auto grid = UnstructuredGrid2D::vtk_read(test_directory_file("tetragrid_500.vtk"));
    CHECK(grid.tab_point_cell(398) == std::vector<size_t>{32, 144, 310, 395, 467});
    CHECK(grid.tab_point_cell(0) == std::vector<size_t>{493});
    CHECK(grid.tab_point_cell(38) == std::vector<size_t>{55, 340});
}

TEST_CASE("CellFinder, 1D", "[cell-finder1]") {
    Grid1D grid(0, 1, 20);
    CellFinder finder(grid);

    CHECK(finder(Point{0}) == 0);
    CHECK(finder(Point{-1e-6}) == INVALID_INDEX);
    CHECK(finder(Point{1e-6}) == 0);
    CHECK(finder(Point{0.05 * (3.5)}) == 3);
    CHECK(finder(Point{0.05 * (3.0)}) == 3);
    CHECK(finder(Point{0.05 * (11.0)}) == 11);
    CHECK(finder(Point{1.0}) == 19);
    CHECK(finder(Point{1.0 + 1e-6}) == INVALID_INDEX);
}

TEST_CASE("CellFinder, 2D", "[cell-finder2]") {
    auto grid = UnstructuredGrid2D::vtk_read(test_directory_file("tetragrid_500.vtk"));
    CellFinder finder(grid);
    CHECK(finder(Point{0.015, 0.016}) == 493);
    CHECK(finder(Point{0.61, 0.61}) == 124);
    CHECK(finder(Point{1.0 + 2e-13, 0.7}) == 427);
    CHECK(finder(Point{1.0 + 2e-12, 0.7}) == INVALID_INDEX);
}

TEST_CASE("boundary faces, 2D", "[boundary-faces]") {
    {
        auto grid = UnstructuredGrid2D::vtk_read(test_directory_file("tetragrid_500.vtk"));

        // boundary faces
        CHECK(grid.boundary_faces().size() == 72);
        CHECK(grid.boundary_faces()[0] == 0);
        CHECK(grid.boundary_faces()[5] == 10);
        CHECK(grid.boundary_faces()[71] == 175);

        // internal faces
        CHECK(grid.internal_faces().size() == 897);
        CHECK(grid.internal_faces().size() + grid.boundary_faces().size() == grid.n_faces());
        CHECK(grid.internal_faces()[0] == 3);
        CHECK(grid.internal_faces()[20] == 36);

        // face boundary index
        CHECK(grid.face_boundary_index(3) == INVALID_INDEX);
        CHECK(grid.face_boundary_index(14) == 7);

        // boundary face info
        CHECK_THROWS(grid.boundary_face_info(931));
        auto info = grid.boundary_face_info(25);
        CHECK(info.iface == 25);
        CHECK(info.ibnd == 11);
        CHECK(info.icell == 232);
        CHECK(info.outer_normal.x == Approx(0.0));
        CHECK(info.outer_normal.y == Approx(-1.0));
        CHECK(info.is_reverted == false);
    }
    {
        RegularGrid2D grid(0, 1, 0, 1, 3, 3);
        dbg::save_face_data(grid, std::vector<double>(grid.n_faces(), 0));
        auto info = grid.boundary_face_info(0);
        CHECK(info.iface == 0);
        CHECK(info.ibnd == 0);
        CHECK(info.icell == 0);
        CHECK(info.outer_normal.x == Approx(0.0));
        CHECK(info.outer_normal.y == Approx(-1.0));
        CHECK(info.is_reverted == true);
    }
}

TEST_CASE("RingGrid: sizes and indexing", "[ringgrid]") {
    RingGrid grid(1.0, 3.0, /*n_arc=*/4, /*n_rad=*/2);
    grid.save_vtk("ringgrid.vtk");

    CHECK(grid.n_arc() == 4);
    CHECK(grid.n_rad() == 2);
    CHECK(grid.n_points() == 12);
    CHECK(grid.n_cells() == 8);
    CHECK(grid.n_faces() == 20);

    CHECK(grid.to_split_point_index(0).iarc == 0);
    CHECK(grid.to_split_point_index(0).irad == 0);
    CHECK(grid.to_split_point_index(1).iarc == 1);
    CHECK(grid.to_split_point_index(1).irad == 0);

    CHECK(grid.to_split_point_index(5).iarc == 1);
    CHECK(grid.to_split_point_index(5).irad == 1);
    CHECK(grid.to_split_point_index(11).iarc == 3);
    CHECK(grid.to_split_point_index(11).irad == 2);

    CHECK(grid.to_linear_point_index({0, 0}) == 0);
    CHECK(grid.to_linear_point_index({3, 0}) == 3);
    CHECK(grid.to_linear_point_index({0, 1}) == 4);
    CHECK(grid.to_linear_point_index({2, 2}) == 10);

    CHECK(grid.to_split_cell_index(0).iarc == 0);
    CHECK(grid.to_split_cell_index(0).irad == 0);
    CHECK(grid.to_split_cell_index(7).iarc == 3);
    CHECK(grid.to_split_cell_index(7).irad == 1);
    CHECK(grid.to_linear_cell_index({3, 0}) == 3);
    CHECK(grid.to_linear_cell_index({0, 1}) == 4);
}

TEST_CASE("RingGrid: points", "[ringgrid]") {
    RingGrid grid(1.0, 3.0, 4, 2);

    CHECK(grid.point(0).x == Approx(1.0));
    CHECK(grid.point(0).y == Approx(0.0).margin(1e-12));

    CHECK(grid.point(1).x == Approx(0.0).margin(1e-12));
    CHECK(grid.point(1).y == Approx(1.0));

    CHECK(grid.point(6).x == Approx(-2.0));
    CHECK(grid.point(6).y == Approx(0.0).margin(1e-12));

    CHECK(grid.point(11).x == Approx(0.0).margin(1e-12));
    CHECK(grid.point(11).y == Approx(-3.0));
}

TEST_CASE("RingGrid: connectivity", "[ringgrid]") {
    RingGrid grid(1.0, 3.0, 4, 2);

    CHECK(grid.tab_cell_point(0) == std::vector<size_t>{1, 0, 4, 5});
    CHECK(grid.tab_cell_face(0) == std::vector<size_t>{8, 0, 12, 1});
    CHECK(grid.tab_cell_point(7) == std::vector<size_t>{4, 7, 11, 8});
    CHECK(grid.tab_cell_face(7) == std::vector<size_t>{15, 7, 19, 4});
    CHECK(grid.tab_face_point(0) == std::vector<size_t>{4, 0});
    CHECK(grid.tab_face_point(5) == std::vector<size_t>{9, 5});
    CHECK(grid.tab_face_point(8) == std::vector<size_t>{0, 1});
    CHECK(grid.tab_face_point(14) == std::vector<size_t>{6, 7});
    CHECK(grid.tab_face_point(19) == std::vector<size_t>{11, 8});

    CHECK(grid.tab_face_cell(0) == std::array<size_t, 2>{3, 0});
    CHECK(grid.tab_face_cell(6) == std::array<size_t, 2>{5, 6});
    CHECK(grid.tab_face_cell(8) == std::array<size_t, 2>{INVALID_INDEX, 0});
    CHECK(grid.tab_face_cell(13) == std::array<size_t, 2>{1, 5});
    CHECK(grid.tab_face_cell(16) == std::array<size_t, 2>{4, INVALID_INDEX});
}

TEST_CASE("RingGrid: cells", "[ringgrid]") {
    RingGrid grid(1.0, 3.0, 4, 2);
    CHECK(grid.cell_volume(0) == Approx(1.5));
    CHECK(grid.cell_volume(5) == Approx(2.5));
    CHECK(grid.cell_volume(7) == Approx(2.5));

    CHECK(grid.cell_center(0).x == Approx(7.0 / 9.0));
    CHECK(grid.cell_center(0).y == Approx(7.0 / 9.0));
    CHECK(grid.cell_center(5).x == Approx(-19.0 / 15.0));
    CHECK(grid.cell_center(5).y == Approx(19.0 / 15.0));
    CHECK(grid.cell_center(7).x == Approx(19.0 / 15.0));
    CHECK(grid.cell_center(7).y == Approx(-19.0 / 15.0));
}

TEST_CASE("RingGrid: faces", "[ringgrid]") {
    RingGrid grid(1.0, 3.0, 4, 2);

    CHECK(grid.face_area(0) == Approx(1.0));
    CHECK(grid.face_center(0).x == Approx(1.5));
    CHECK(grid.face_center(0).y == Approx(0.0).margin(1e-12));
    CHECK(grid.face_normal(0).x == Approx(0.0).margin(1e-12));
    CHECK(grid.face_normal(0).y == Approx(-1.0));

    CHECK(grid.face_area(4) == Approx(1.0));
    CHECK(grid.face_center(4).x == Approx(2.5));
    CHECK(grid.face_center(4).y == Approx(0.0).margin(1e-12));
    CHECK(grid.face_normal(4).x == Approx(0.0).margin(1e-12));
    CHECK(grid.face_normal(4).y == Approx(-1.0));

    CHECK(grid.face_area(12) == Approx(2 * std::numbers::sqrt2));
    CHECK(grid.face_center(12).x == Approx(1.0));
    CHECK(grid.face_center(12).y == Approx(1.0));
    CHECK(grid.face_normal(12).x == Approx(std::numbers::sqrt2 / 2.0));
    CHECK(grid.face_normal(12).y == Approx(std::numbers::sqrt2 / 2.0));

    CHECK(grid.face_area(14) == Approx(2 * std::numbers::sqrt2));
    CHECK(grid.face_center(14).x == Approx(-1.0));
    CHECK(grid.face_center(14).y == Approx(-1.0));
    CHECK(grid.face_normal(14).x == Approx(-std::numbers::sqrt2 / 2.0));
    CHECK(grid.face_normal(14).y == Approx(-std::numbers::sqrt2 / 2.0));
}
