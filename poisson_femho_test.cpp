#include "cfd/debug/printer.hpp"
#include "cfd/debug/saver.hpp"
#include "cfd/fem/elem1d/segment_cubic.hpp"
#include "cfd/fem/elem1d/segment_linear.hpp"
#include "cfd/fem/elem1d/segment_quadratic.hpp"
#include "cfd/fem/elem2d/quadrangle_linear.hpp"
#include "cfd/fem/elem2d/quadrangle_quadratic.hpp"
#include "cfd/fem/elem2d/triangle_linear.hpp"
#include "cfd/fem/elem2d/triangle_quadratic.hpp"
#include "cfd/fem/fem_assembler.hpp"
#include "cfd/fem/fem_sorted_cell_info.hpp"
#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/regular_grid2d.hpp"
#include "cfd/grid/unstructured_grid2d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/csrmat.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd/mat/umfpack_solver.hpp"
#include "cfd/numeric_integration/numeric_integration.hpp"
#include "cfd27_test.hpp"
#include "test/utils/filesystem.hpp"

#include <filesystem>
#include <fstream>

using namespace cfd;

namespace {

class ITestData {
public:
    virtual ~ITestData() = default;
    virtual double exact_solution(Point p) const = 0;
    virtual Vector exact_grad(Point p) const = 0;
    virtual double f(Point p) const = 0;
};

class BaseProblem {
public:
    virtual ~BaseProblem() = default;

    BaseProblem(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, const FemAssembler& fem);

    double solve();

    [[maybe_unused]] void save_vtk(const std::string& filename) const;

protected:
    virtual std::vector<size_t> dirichlet_faces() const {
        return {};
    }
    virtual std::vector<size_t> neumann_faces() const {
        return {};
    }

    std::shared_ptr<IGrid> grid_;
    std::shared_ptr<ITestData> test_data_;
    FemAssembler fem_;
    std::vector<double> u_;

    std::vector<double> element_mass_matrix(const FemElement& el) const;
    std::vector<double> element_stiffness_matrix(const FemElement& el) const;
    std::vector<double> face_neumann_vector(size_t iface, const FemElement& el) const;

    virtual CsrMatrix approximate_lhs() const;
    virtual std::vector<double> approximate_rhs() const;
    double compute_norm2() const;
};

BaseProblem::BaseProblem(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, const FemAssembler& fem)
    : grid_(grid),
      test_data_(test_data),
      fem_(fem) {}

double BaseProblem::solve() {
    // 1. build SLAE
    CsrMatrix mat = approximate_lhs();
    std::vector<double> rhs = approximate_rhs();
    // 2. solve SLAE
    UmfpackSolver solver;
    solver.set_matrix(mat);
    solver.solve(rhs, u_);
    // 3. compute norm2
    return compute_norm2();
}

void BaseProblem::save_vtk(const std::string& filename) const {
    // save grid
    grid_->save_vtk(filename);
    // save numerical solution
    VtkUtils::add_point_data(u_, "numerical", filename, grid_->n_points());
    // save exact solution
    std::vector<double> exact(grid_->n_points());
    for (size_t i = 0; i < grid_->n_points(); ++i) {
        exact[i] = test_data_->exact_solution(grid_->point(i));
    }
    VtkUtils::add_point_data(exact, "exact", filename, grid_->n_points());
}

CsrMatrix BaseProblem::approximate_lhs() const {
    CsrMatrix ret = fem_.zero_matrix();
    // internal
    for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
        auto [ielem, elem] = fem_.internal_element(icell);
        std::vector<double> local_stiff = element_stiffness_matrix(elem);
        fem_.add_to_global_matrix(ielem, local_stiff, ret.vals);
    }

    // Dirichlet bc
    for (size_t iface: dirichlet_faces()) {
        auto [ielem, elem] = fem_.boundary_element(iface);
        for (size_t ibas: fem_.tab_elem_basis(ielem)) {
            ret.set_unit_row(ibas);
        }
    }

    return ret;
}

std::vector<double> BaseProblem::approximate_rhs() const {
    // mass matrix
    CsrMatrix mass = fem_.zero_matrix();
    for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
        auto [ielem, elem] = fem_.internal_element(icell);
        std::vector<double> local_mass = element_mass_matrix(elem);
        fem_.add_to_global_matrix(ielem, local_mass, mass.vals);
    }
    // rhs = Mass * f
    std::vector<double> fvec = fem_.zero_vector();
    for (size_t ibas = 0; ibas < fem_.n_bases(); ++ibas) {
        Point p = fem_.reference_point(ibas);
        fvec[ibas] = test_data_->f(p); // f_vec_i = f(x_i)
    }
    std::vector<double> ret = mass.mult_vec(fvec); // M · fvec

    // Neumann bc
    for (size_t iface: neumann_faces()) {
        auto [ielem, elem] = fem_.boundary_element(iface);
        std::vector<double> local_neu = face_neumann_vector(iface, elem);
        fem_.add_to_global_vector(ielem, local_neu, ret, -1.0);
    }

    // Dirichlet bc
    for (size_t iface: dirichlet_faces()) {
        auto [ielem, elem] = fem_.boundary_element(iface);
        for (size_t ibas: fem_.tab_elem_basis(ielem)) {
            Point p = fem_.reference_point(ibas);
            ret[ibas] = test_data_->exact_solution(p);
        }
    }

    return ret;
}

double BaseProblem::compute_norm2() const {
    double integral = 0.0;
    double full_area = 0.0;

    for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
        auto [ielem, elem] = fem_.internal_element(icell);

        auto fun = [&](Point p) -> std::vector<double> {
            auto val = FemElementValue(&elem, p);

            auto local_u = fem_.local_vector(ielem, u_);
            double uh = val.interpolate(local_u);

            Point p_phys = elem.geometry->to_physical(p);
            double diff = uh - test_data_->exact_solution(p_phys);
            double modj = val.modj();

            return {diff * diff * modj, modj};
        };

        std::shared_ptr<const Quadrature> quadrature;
        switch (grid_->tab_cell_point(icell).size()) {
        case 2:
            quadrature = quadrature_segment_gauss(5);
            break;
        case 3:
            quadrature = quadrature_triangle_gauss(5);
            break;
        case 4:
            quadrature = quadrature_square_gauss(5);
            break;
        default:
            _THROW_NOT_IMP_;
        }

        // compute integral( (u - u_ex)^2 ) in cell
        auto local = quadrature->integrate(fun);
        integral += local[0];
        full_area += local[1];
    }

    return std::sqrt(integral / full_area);
}

std::vector<double> BaseProblem::element_mass_matrix(const FemElement& el) const {
    auto fun = [&el](Point p) -> std::vector<double> {
        const size_t n = el.shape->size();
        std::vector<double> ret(n * n, 0.0);
        auto val = FemElementValue(&el, p);

        for (size_t ishape = 0; ishape < n; ++ishape) {
            for (size_t jshape = 0; jshape <= ishape; ++jshape) {
                const size_t k1 = ishape * n + jshape;
                ret[k1] = val.shape_value(ishape) * val.shape_value(jshape) * val.modj();
                if (ishape != jshape) {
                    const size_t k2 = jshape * n + ishape;
                    ret[k2] = ret[k1];
                }
            }
        }

        return ret;
    };

    return el.quadrature->integrate(fun);
}

std::vector<double> BaseProblem::element_stiffness_matrix(const FemElement& el) const {
    auto fun = [&el](Point p) -> std::vector<double> {
        const size_t n = el.shape->size();
        std::vector<double> ret(n * n, 0.0);
        auto val = FemElementValue(&el, p);

        for (size_t ishape = 0; ishape < n; ++ishape) {
            for (size_t jshape = 0; jshape <= ishape; ++jshape) {
                const size_t k1 = ishape * n + jshape;
                Vector g1 = val.shape_physical_gradient(ishape);
                Vector g2 = val.shape_physical_gradient(jshape);
                ret[k1] = dot_product(g1, g2) * val.modj();
                if (ishape != jshape) {
                    const size_t k2 = jshape * n + ishape;
                    ret[k2] = ret[k1];
                }
            }
        }

        return ret;
    };

    return el.quadrature->integrate(fun);
}

std::vector<double> BaseProblem::face_neumann_vector(size_t iface, const FemElement& el) const {
    Vector outer_phys_normal = grid_->face_normal(iface);
    if (grid_->tab_face_cell(iface)[0] == INVALID_INDEX) {
        outer_phys_normal *= -1;
    }

    auto fun = [&](Point p) -> std::vector<double> {
        const size_t n = el.shape->size();
        std::vector<double> ret(n, 0.0);
        auto val = FemElementValue(&el, p);
        Point p_phys = el.geometry->to_physical(p);
        double neu_value = -dot_product(test_data_->exact_grad(p_phys), outer_phys_normal);

        for (size_t ishape = 0; ishape < n; ++ishape) {
            ret[ishape] = neu_value * val.shape_value(ishape) * val.modj();
        }

        return ret;
    };

    return el.quadrature->integrate(fun);
};

////////////////////////////////////////////////////////////////////////////////
// Poisson1D
////////////////////////////////////////////////////////////////////////////////
class Poisson1D : public BaseProblem {
public:
    virtual ~Poisson1D() = default;
    Poisson1D(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, FemAssembler fem)
        : BaseProblem(grid, test_data, std::move(fem)) {}

protected:
    static FemAssembler build_segment_fem(std::shared_ptr<IGrid> grid, std::shared_ptr<const IElementShape> shape,
                                          size_t n_inner, int gauss_poly);

private:
    std::vector<size_t> dirichlet_faces() const override {
        std::vector<size_t> ret;
        for (size_t iface: grid_->boundary_faces()) {
            double x = grid_->face_center(iface).x;
            if (std::abs(x) < 1e-8) {
                ret.push_back(iface);
            }
        }
        return ret;
    }
    std::vector<size_t> neumann_faces() const override {
        std::vector<size_t> ret;
        for (size_t iface: grid_->boundary_faces()) {
            double x = grid_->face_center(iface).x;
            if (std::abs(x - 1) < 1e-8) {
                ret.push_back(iface);
            }
        }
        return ret;
    }
};

FemAssembler Poisson1D::build_segment_fem(std::shared_ptr<IGrid> grid, std::shared_ptr<const IElementShape> shape,
                                          size_t n_inner, int gauss_poly) {
    const size_t n_points = grid->n_points();
    // basis count = vertex bases + n_inner bases in each cell
    const size_t n_bases = n_points + n_inner * grid->n_cells();
    // finite elements vector
    std::vector<FemElement> elements;
    // local-to-global basis mapping
    std::vector<std::vector<size_t>> shape_to_basis;

    // set quadrature
    std::shared_ptr<const Quadrature> quad = quadrature_segment_gauss(gauss_poly);
    // assemble internal elements
    for (size_t icell = 0; icell < grid->n_cells(); ++icell) {
        std::vector<size_t> ipoints = grid->tab_cell_point(icell);
        Point p0 = grid->point(ipoints[0]);
        Point p1 = grid->point(ipoints[1]);

        // build geometry (linear for all orders)
        auto geom = std::make_shared<SegmentLinearGeometry>(p0, p1);
        // build element
        elements.push_back(FemElement{.geometry = geom, .shape = shape, .quadrature = quad});
        // add inner (non-vertex) bases of this cell to local-to-global mapping
        for (size_t k = 0; k < n_inner; ++k) {
            ipoints.push_back(n_points + n_inner * icell + k);
        }
        shape_to_basis.push_back(std::move(ipoints));
    }
    // build assembler for internal volume elements
    FemAssembler assem(n_bases, std::move(elements), std::move(shape_to_basis));

    // assemble boundary elements
    for (size_t iface: grid->boundary_faces()) {
        assem.add_boundary_element(iface, *grid, quadrature_point());
    }

    return assem;
}

////////////////////////////////////////////////////////////////////////////////
// Poisson1D_Linear / Quadratic / Cubic
////////////////////////////////////////////////////////////////////////////////
class Poisson1D_Linear : public Poisson1D {
public:
    Poisson1D_Linear(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, int gauss_poly = 3)
        : Poisson1D(grid, test_data, build_segment_fem(grid, std::make_shared<SegmentLinearShape>(), 0, gauss_poly)) {}
};

class Poisson1D_Quadratic : public Poisson1D {
public:
    Poisson1D_Quadratic(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, int gauss_poly = 3)
        : Poisson1D(grid, test_data,
                    build_segment_fem(grid, std::make_shared<SegmentQuadraticShape>(), 1, gauss_poly)) {}
};

class Poisson1D_Cubic : public Poisson1D {
public:
    Poisson1D_Cubic(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, int gauss_poly = 5)
        : Poisson1D(grid, test_data, build_segment_fem(grid, std::make_shared<SegmentCubicShape>(), 2, gauss_poly)) {}
};

////////////////////////////////////////////////////////////////////////////////
// Poisson2D
////////////////////////////////////////////////////////////////////////////////
class Poisson2D : public BaseProblem {
public:
    virtual ~Poisson2D() = default;
    Poisson2D(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, FemAssembler fem)
        : BaseProblem(grid, test_data, std::move(fem)) {}

protected:
    static FemAssembler build_fem2d(std::shared_ptr<IGrid> grid, std::shared_ptr<const IElementShape> shape_tri,
                                    std::shared_ptr<const IElementShape> shape_sqr, bool is_quadratic, int gauss_poly);

    static size_t cell_edge_face(const IGrid& grid, size_t icell, size_t ip0, size_t ip1);

private:
    std::vector<size_t> dirichlet_faces() const override {
        // return grid_->boundary_faces();
        std::vector<size_t> ret;
        for (size_t iface: grid_->boundary_faces()) {
            Point p = grid_->face_center(iface);
            if (std::abs(p.x) < 1e-8 || std::abs(p.y) < 1e-8) {
                ret.push_back(iface);
            }
        }
        return ret;
    }
    std::vector<size_t> neumann_faces() const override {
        // return {};
        std::vector<size_t> ret;
        for (size_t iface: grid_->boundary_faces()) {
            Point p = grid_->face_center(iface);
            if (std::abs(p.x - 1) < 1e-8 || std::abs(p.y - 1) < 1e-8) {
                ret.push_back(iface);
            }
        }
        return ret;
    }
};

size_t Poisson2D::cell_edge_face(const IGrid& grid, size_t icell, size_t ip0, size_t ip1) {
    for (size_t iface: grid.tab_cell_face(icell)) {
        const auto fpoints = grid.tab_face_point(iface);
        const size_t a = fpoints[0];
        const size_t b = fpoints[1];
        if ((a == ip0 && b == ip1) || (a == ip1 && b == ip0)) {
            return iface;
        }
    }
    _THROW_NOT_IMP_;
}

FemAssembler Poisson2D::build_fem2d(std::shared_ptr<IGrid> grid, std::shared_ptr<const IElementShape> shape_tri,
                                    std::shared_ptr<const IElementShape> shape_sqr, bool is_quadratic, int gauss_poly) {
    const size_t n_points = grid->n_points();

    // count additional bases (only for quadratic elements)
    size_t n_quadrangles = 0;
    if (is_quadratic) {
        for (size_t icell = 0; icell < grid->n_cells(); ++icell) {
            if (grid->tab_cell_point(icell).size() == 4) {
                ++n_quadrangles;
            }
        }
    }
    const size_t n_edge_bases = is_quadratic ? grid->n_faces() : 0;
    const size_t n_bases = n_points + n_edge_bases + n_quadrangles;
    size_t next_center_basis = n_points + n_edge_bases;

    // finite elements vector
    std::vector<FemElement> elements;
    // local-to-global basis mapping
    std::vector<std::vector<size_t>> shape_to_basis;

    // set quadratures
    std::shared_ptr<const Quadrature> quad_tri = quadrature_triangle_gauss(gauss_poly);
    std::shared_ptr<const Quadrature> quad_sqr = quadrature_square_gauss(gauss_poly);

    // assemble internal elements
    for (size_t icell = 0; icell < grid->n_cells(); ++icell) {
        std::vector<size_t> ipoints = grid->tab_cell_point(icell);
        const size_t n_vert = ipoints.size();
        Point p0 = grid->point(ipoints[0]);
        Point p1 = grid->point(ipoints[1]);
        Point p2 = grid->point(ipoints[2]);

        if (n_vert == 3) {
            auto geom = std::make_shared<TriangleLinearGeometry>(p0, p1, p2);
            elements.push_back(FemElement{.geometry = geom, .shape = shape_tri, .quadrature = quad_tri});
        } else if (n_vert == 4) {
            Point p3 = grid->point(ipoints[3]);
            auto geom = std::make_shared<QuadrangleLinearGeometry>(p0, p1, p2, p3);
            elements.push_back(FemElement{.geometry = geom, .shape = shape_sqr, .quadrature = quad_sqr});
        } else {
            _THROW_NOT_IMP_;
        }

        if (is_quadratic) {
            for (size_t k = 0; k < n_vert; ++k) {
                const size_t iface = cell_edge_face(*grid, icell, ipoints[k], ipoints[(k + 1) % n_vert]);
                ipoints.push_back(n_points + iface);
            }
            // basis in the quadrangle center
            if (n_vert == 4) {
                ipoints.push_back(next_center_basis++);
            }
        }
        shape_to_basis.push_back(std::move(ipoints));
    }
    // build assembler for internal volume elements
    FemAssembler assem(n_bases, std::move(elements), std::move(shape_to_basis));

    // assemble boundary elements
    std::shared_ptr<const Quadrature> quad_bnd = quadrature_segment_gauss(gauss_poly);
    for (size_t iface: grid->boundary_faces()) {
        assem.add_boundary_element(iface, *grid, quad_bnd);
    }

    return assem;
}

////////////////////////////////////////////////////////////////////////////////
// Poisson2D_Linear / Quadratic
////////////////////////////////////////////////////////////////////////////////
class Poisson2D_Linear : public Poisson2D {
public:
    Poisson2D_Linear(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, int gauss_poly = 3)
        : Poisson2D(grid, test_data,
                    build_fem2d(grid, std::make_shared<TriangleLinearShape>(),
                                std::make_shared<QuadrangleLinearShape>(), false, gauss_poly)) {}
};

class Poisson2D_Quadratic : public Poisson2D {
public:
    Poisson2D_Quadratic(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, int gauss_poly = 5)
        : Poisson2D(grid, test_data,
                    build_fem2d(grid, std::make_shared<TriangleQuadraticShape>(),
                                std::make_shared<QuadrangleQuadraticShape>(), true, gauss_poly)) {}
};

////////////////////////////////////////////////////////////////////////////////////
// TestProblem1D
////////////////////////////////////////////////////////////////////////////////////
class TestProblem1D : public ITestData {
public:
    double exact_solution(Point p) const override {
        double x = p.x;
        return std::sin(10.0 * x * x);
    }

    Vector exact_grad(Point p) const override {
        double x = p.x;
        return {std::cos(10.0 * x * x) * 20.0 * x, 0, 0};
    }

    double f(Point p) const override {
        double x = p.x;
        return 400.0 * x * x * std::sin(10.0 * x * x) - 20.0 * std::cos(10.0 * x * x);
    }
};

////////////////////////////////////////////////////////////////////////////////////
// TestProblem2D
////////////////////////////////////////////////////////////////////////////////////
class TestProblem2D : public ITestData {
    static constexpr double a = 0.03;

public:
    double exact_solution(Point p) const override {
        const double x = p.x + a;
        const double y = p.y + a;
        const double rho = std::sqrt(x * x + y * y);
        const double L = std::log(rho);
        return std::sin(3.0 * L * L + 9.0 * rho);
    }

    Vector exact_grad(Point p) const override {
        const double x = p.x + a;
        const double y = p.y + a;
        const double rho = std::sqrt(x * x + y * y);
        const double L = std::log(rho);
        const double phi = 3.0 * L * L + 9.0 * rho;
        const double dphi = 6.0 * L / rho + 9.0; // φ'(ρ)
        const double c = std::cos(phi);
        return {c * dphi * x / rho, c * dphi * y / rho};
    }

    // -nabla^2 (u)
    double f(Point p) const override {
        const double x = p.x + a;
        const double y = p.y + a;
        const double rho = std::sqrt(x * x + y * y);
        const double L = std::log(rho);
        const double phi = 3.0 * L * L + 9.0 * rho;
        const double s = std::sin(phi), c = std::cos(phi);
        const double dphi = 6.0 * L / rho + 9.0;            // φ'(ρ)
        const double d2phi = 6.0 * (1.0 - L) / (rho * rho); // φ''(ρ)
        const double ur = c * dphi;
        const double urr = -s * dphi * dphi + c * d2phi;
        const double lap = urr + ur / rho;
        return -lap;
    }
};

////////////////////////////////////////////////////////////////////////////////////
// Common helpers for the studies (used by the tests of the task A.6)
////////////////////////////////////////////////////////////////////////////////////
using GridPtr = std::shared_ptr<IGrid>;
template<class Problem, class Data>
std::vector<double> convergence_study(const std::string& title, const std::vector<GridPtr>& grids, int gauss_poly,
                                      const std::string& out_name, size_t vtk_cells = 0) {
    std::cout << std::endl << "--- " << title << " (gauss_poly = " << gauss_poly << ") --- " << std::endl;
    std::cout << "n_cells norm" << std::endl;

    std::ofstream fout(out_name + ".dat");
    fout << "# n_cells norm" << std::endl;

    // grid for which the vtk file is saved
    size_t vtk_index = grids.size();
    if (vtk_cells > 0) {
        double best_diff = 1e300;
        for (size_t i = 0; i < grids.size(); ++i) {
            double diff = std::abs(double(grids[i]->n_cells()) - double(vtk_cells));
            if (diff < best_diff) {
                best_diff = diff;
                vtk_index = i;
            }
        }
    }

    auto data = std::make_shared<Data>();
    std::vector<double> norms;

    for (size_t i = 0; i < grids.size(); ++i) {
        GridPtr grid = grids[i];
        Problem worker(grid, data, gauss_poly);
        const double nrm = worker.solve();
        const double cells = double(grid->n_cells());
        norms.push_back(nrm);

        std::cout << grid->n_cells() << " " << std::setprecision(8) << nrm << std::endl;
        fout << grid->n_cells() << " " << std::setprecision(12) << nrm << std::endl;

        if (i == vtk_index) {
            worker.save_vtk(out_name + ".vtk");
        }
    }
    return norms;
}

template<class Problem, class Data>
void gauss_poly_study(const std::string& title, GridPtr grid, const std::vector<int>& gauss_polys,
                      const std::string& out_name) {
    std::cout << std::endl << "--- " << title << ": " << grid->n_cells() << " cells --- " << std::endl;
    std::cout << "gauss_poly norm" << std::endl;

    std::ofstream fout(out_name + ".dat");
    fout << "# gauss_poly norm" << std::endl;

    auto data = std::make_shared<Data>();
    for (int gp: gauss_polys) {
        double nrm = -1;
        try {
            Problem worker(grid, data, gp);
            nrm = worker.solve();
        } catch (...) {
        }
        std::cout << gp << " " << std::setprecision(12) << nrm << std::endl;
        fout << gp << " " << std::setprecision(12) << nrm << std::endl;
    }
}

} // namespace

TEST_CASE("Poisson-fem 1D solver, linear segment elements", "[poisson1-femho-linear]") {
    std::cout << std::endl << "--- [poisson1-femho-linear] --- " << std::endl;

    auto grid = std::make_shared<Grid1D>(0, 1, 10);
    auto test_data = std::make_shared<TestProblem1D>();
    Poisson1D_Linear worker(grid, test_data);
    double nrm = worker.solve();
    std::cout << grid->n_cells() << " " << nrm << std::endl;

    CHECK(nrm == Approx(3.90513).margin(1e-3));
}

TEST_CASE("Poisson-fem 1D solver, quadratic segment elements", "[poisson1-femho-quadratic]") {
    std::cout << std::endl << "--- [poisson1-femho-quadratic] --- " << std::endl;

    auto grid = std::make_shared<Grid1D>(0, 1, 10);
    auto test_data = std::make_shared<TestProblem1D>();
    Poisson1D_Quadratic worker(grid, test_data);
    double nrm = worker.solve();
    std::cout << grid->n_cells() << " " << nrm << std::endl;

    CHECK(nrm == Approx(0.0797137).margin(1e-6));
}

TEST_CASE("Poisson-fem 1D solver, cubic segment elements", "[poisson1-femho-cubic]") {
    std::cout << std::endl << "--- [poisson1-femho-cubic] --- " << std::endl;

    auto grid = std::make_shared<Grid1D>(0, 1, 10);
    auto test_data = std::make_shared<TestProblem1D>();
    Poisson1D_Cubic worker(grid, test_data); // default quadrature: gauss_poly = 5
    double nrm = worker.solve();
    std::cout << grid->n_cells() << " " << nrm << std::endl;

    // reference value from an independent implementation (equidistant element nodes)
    CHECK(nrm == Approx(0.034774).margin(1e-6));
}

TEST_CASE("Poisson-fem 2D solver, linear elements", "[poisson2-femho-linear]") {
    std::cout << std::endl << "--- [poisson2-femho-linear] --- " << std::endl;

    auto grid = std::make_shared<RegularGrid2D>(0, 1, 0, 1, 10, 10);
    auto test_data = std::make_shared<TestProblem2D>();
    Poisson2D_Linear worker(grid, test_data);
    double nrm = worker.solve();
    std::cout << grid->n_cells() << " " << nrm << std::endl;

    CHECK(nrm == Approx(1.3460651926).margin(1e-6));
}

////////////////////////////////////////////////////////////////////////////////////
// Task A.6, p.1: 1D problem, linear / quadratic / cubic elements.
////////////////////////////////////////////////////////////////////////////////////
TEST_CASE("A6.1 1D: gauss degree selection", "[.a6-1d-gauss]") {
    // gauss_poly is the number of Gauss points, the library implements it only up to 6
    const std::vector<int> gauss_polys = {1, 2, 3, 4, 5, 6};
    auto grid = std::make_shared<Grid1D>(0, 1, 100);

    gauss_poly_study<Poisson1D_Linear, TestProblem1D>("1D linear", grid, gauss_polys, "a6_1d_linear_gauss");
    gauss_poly_study<Poisson1D_Quadratic, TestProblem1D>("1D quadratic", grid, gauss_polys, "a6_1d_quadratic_gauss");
    gauss_poly_study<Poisson1D_Cubic, TestProblem1D>("1D cubic", grid, gauss_polys, "a6_1d_cubic_gauss");
}

TEST_CASE("A6.1 1D: grid convergence", "[.a6-1d]") {
    // quadratures chosen by the test [a6-1d-gauss]: correct them if the table says so
    const int gp_linear = 2;
    const int gp_quadratic = 3;
    const int gp_cubic = 4;

    // grids from 10 up to 10^4 cells
    std::vector<GridPtr> grids;
    for (size_t n: {10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000}) {
        grids.push_back(std::make_shared<Grid1D>(0, 1, n));
    }

    auto lin = convergence_study<Poisson1D_Linear, TestProblem1D>("1D linear", grids, gp_linear, "a6_1d_linear");
    auto quad =
        convergence_study<Poisson1D_Quadratic, TestProblem1D>("1D quadratic", grids, gp_quadratic, "a6_1d_quadratic");
    auto cub = convergence_study<Poisson1D_Cubic, TestProblem1D>("1D cubic", grids, gp_cubic, "a6_1d_cubic");

    CHECK(quad[3] < lin[3]);
    CHECK(cub[3] < quad[3]);
}

////////////////////////////////////////////////////////////////////////////////////
// Task A.6, p.2: 2D problem on regular quadrangle grids (up to 2e5 cells), linear / quadratic elements.
////////////////////////////////////////////////////////////////////////////////////
TEST_CASE("A6.2 2D regular: gauss degree selection", "[.a6-2d-gauss]") {
    // the boundary uses the segment quadrature, which is implemented only up to 6 points
    const std::vector<int> gauss_polys = {1, 2, 3, 4, 5, 6};
    auto grid = std::make_shared<RegularGrid2D>(0, 1, 0, 1, 20, 20);

    gauss_poly_study<Poisson2D_Linear, TestProblem2D>("2D linear, regular", grid, gauss_polys, "a6_2d_linear_gauss");
    gauss_poly_study<Poisson2D_Quadratic, TestProblem2D>("2D quadratic, regular", grid, gauss_polys,
                                                         "a6_2d_quadratic_gauss");
}

TEST_CASE("A6.2 2D regular: grid convergence", "[.a6-2d-regular]") {
    // quadratures chosen by the test [a6-2d-gauss]
    const int gp_linear = 3;
    const int gp_quadratic = 4;

    // grids from 10x10 up to 440x440 (193600 cells)
    std::vector<GridPtr> grids;
    for (size_t n: {10, 20, 40, 80, 160, 320, 440}) {
        grids.push_back(std::make_shared<RegularGrid2D>(0, 1, 0, 1, n, n));
    }

    // vtk files are saved for the grid with ~6400 cells (80x80): compare them with the unstructured grid (A6.3)
    auto lin = convergence_study<Poisson2D_Linear, TestProblem2D>("2D linear, regular", grids, gp_linear,
                                                                  "a6_2d_linear_regular", 6400);
    auto quad = convergence_study<Poisson2D_Quadratic, TestProblem2D>("2D quadratic, regular", grids, gp_quadratic,
                                                                      "a6_2d_quadratic_regular", 6400);

    CHECK(quad.back() < lin.back());
}

////////////////////////////////////////////////////////////////////////////////////
// Task A.6, p.3: 2D problem on unstructured triangle/quadrangle grids, linear / quadratic elements.
////////////////////////////////////////////////////////////////////////////////////

TEST_CASE("A6.3 2D unstructured: grid convergence", "[.a6-3]") {
    // quadratures chosen by the test [a6-3-gauss]
    const int gp_linear = 3;
    const int gp_quadratic = 4;

    // grids saved by tetragrid.py
    std::vector<GridPtr> grids;
    for (size_t n: {100, 400, 1600, 6400, 25600, 100000, 200000}) {
        std::string filename = test_directory_file("tetragrid_" + std::to_string(n) + ".vtk");
        if (std::filesystem::exists(filename)) {
            grids.push_back(std::make_shared<UnstructuredGrid2D>(UnstructuredGrid2D::vtk_read(filename)));
        } else {
            std::cout << "skip: no file " << filename << std::endl;
        }
    }
    if (grids.empty()) {
        WARN("no tetragrid_<N>.vtk files in test_data: build them with tetragrid.py");
        return;
    }

    // vtk files are saved for the grid with ~6400 cells: compare them with the regular grid 80x80 (A6.2)
    auto lin = convergence_study<Poisson2D_Linear, TestProblem2D>("2D linear, tetragrid", grids, gp_linear,
                                                                  "a6_3_linear", 6400);
    auto quad = convergence_study<Poisson2D_Quadratic, TestProblem2D>("2D quadratic, tetragrid", grids, gp_quadratic,
                                                                      "a6_3_quadratic", 6400);

    CHECK(quad.back() < lin.back());
}
