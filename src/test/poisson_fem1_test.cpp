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
        fvec[ibas] = test_data_->f(p);
    }
    std::vector<double> ret = mass.mult_vec(fvec);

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
// Poisson2D
////////////////////////////////////////////////////////////////////////////////
class Poisson2D : public BaseProblem {
public:
    virtual ~Poisson2D() = default;
    Poisson2D(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, FemAssembler fem)
        : BaseProblem(grid, test_data, std::move(fem)) {}

private:
    std::vector<size_t> dirichlet_faces() const override {
        return grid_->boundary_faces();
    }
    std::vector<size_t> neumann_faces() const override {
        return {};
    }
};

////////////////////////////////////////////////////////////////////////////////
// Poisson2D_Quadratic
////////////////////////////////////////////////////////////////////////////////
class Poisson2D_Quadratic : public Poisson2D {
public:
    Poisson2D_Quadratic(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data)
        : Poisson2D(grid, test_data, build_fem(grid)) {}

private:
    static FemAssembler build_fem(std::shared_ptr<IGrid> grid);
};

FemAssembler Poisson2D_Quadratic::build_fem(std::shared_ptr<IGrid> grid) {
    constexpr int GAUSS_POLY = 4;
    // basis count in case of linear elements = number of cell points
    size_t n_bases = grid->n_points() + grid->n_faces();
    // finite elements vector
    std::vector<FemElement> elements;
    // local-to-global basis mapping
    std::vector<std::vector<size_t>> shape_to_basis;

    // set quadrature
    std::shared_ptr<const Quadrature> quad_tri = quadrature_triangle_gauss(GAUSS_POLY);
    std::shared_ptr<const Quadrature> quad_sqr = quadrature_square_gauss(GAUSS_POLY);
    // canonic shape functions are the same for all linear segment elements
    auto shape_tri = std::make_shared<TriangleQuadraticShape>();
    auto shape_sqr = std::make_shared<QuadrangleQuadraticShape>();
    // assemble internal elements
    for (size_t icell = 0; icell < grid->n_cells(); ++icell) {
        std::vector<size_t> ipoints = grid->tab_cell_point(icell);
        std::vector<size_t> ishapes = ipoints;
        for (size_t iface: grid->tab_cell_face(icell)) {
            ishapes.push_back(grid->n_points() + iface);
        }
        Point p0 = grid->point(ipoints[0]);
        Point p1 = grid->point(ipoints[1]);
        Point p2 = grid->point(ipoints[2]);

        if (ipoints.size() == 3) {
            auto geom = std::make_shared<TriangleLinearGeometry>(p0, p1, p2);
            elements.push_back(FemElement{.geometry = geom, .shape = shape_tri, .quadrature = quad_tri});
        } else if (ipoints.size() == 4) {
            Point p3 = grid->point(ipoints[3]);
            auto geom = std::make_shared<QuadrangleLinearGeometry>(p0, p1, p2, p3);
            elements.push_back(FemElement{.geometry = geom, .shape = shape_sqr, .quadrature = quad_sqr});
            ishapes.push_back(n_bases++);
        } else {
            _THROW_NOT_IMP_;
        }
        shape_to_basis.push_back(std::move(ishapes));
    }
    // build assembler for internal volume elements
    FemAssembler assem(n_bases, std::move(elements), std::move(shape_to_basis));

    // assemble boundary elements
    std::shared_ptr<const Quadrature> quad_bnd = quadrature_segment_gauss(GAUSS_POLY);
    for (size_t iface: grid->boundary_faces()) {
        assem.add_boundary_element(iface, *grid, quad_bnd);
    }

    return assem;
}

////////////////////////////////////////////////////////////////////////////////
// Poisson2D_Ser2
////////////////////////////////////////////////////////////////////////////////
class Poisson2D_Ser2 : public Poisson2D {
public:
    Poisson2D_Ser2(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data)
        : Poisson2D(grid, test_data, build_fem(grid)) {}

private:
    static FemAssembler build_fem(std::shared_ptr<IGrid> grid);
};

FemAssembler Poisson2D_Ser2::build_fem(std::shared_ptr<IGrid> grid) {
    constexpr int GAUSS_POLY = 4;
    // basis count in case of linear elements = number of cell points
    size_t n_bases = grid->n_points() + grid->n_faces();
    // finite elements vector
    std::vector<FemElement> elements;
    // local-to-global basis mapping
    std::vector<std::vector<size_t>> shape_to_basis;

    // set quadrature
    std::shared_ptr<const Quadrature> quad_sqr = quadrature_square_gauss(GAUSS_POLY);
    auto shape_sqr = std::make_shared<QuadrangleQuadratic8Shape>();
    // assemble internal elements
    for (size_t icell = 0; icell < grid->n_cells(); ++icell) {
        std::vector<size_t> ipoints = grid->tab_cell_point(icell);
        Point p0 = grid->point(ipoints[0]);
        Point p1 = grid->point(ipoints[1]);
        Point p2 = grid->point(ipoints[2]);
        Point p3 = grid->point(ipoints[3]);

        auto geom = std::make_shared<QuadrangleLinearGeometry>(p0, p1, p2, p3);
        elements.push_back(FemElement{.geometry = geom, .shape = shape_sqr, .quadrature = quad_sqr});

        for (size_t iface: grid->tab_cell_face(icell)) {
            ipoints.push_back(grid->n_points() + iface);
        }
        shape_to_basis.push_back(std::move(ipoints));
    }

    // build assembler for internal volume elements
    FemAssembler assem(n_bases, std::move(elements), std::move(shape_to_basis));

    // assemble boundary elements
    std::shared_ptr<const Quadrature> quad_bnd = quadrature_segment_gauss(GAUSS_POLY);
    for (size_t iface: grid->boundary_faces()) {
        assem.add_boundary_element(iface, *grid, quad_bnd);
    }

    return assem;
}

////////////////////////////////////////////////////////////////////////////////
// Poisson2D_Bubble
////////////////////////////////////////////////////////////////////////////////
class Poisson2D_Bubble : public Poisson2D {
public:
    Poisson2D_Bubble(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data)
        : Poisson2D(grid, test_data, build_fem(grid)) {}

private:
    static FemAssembler build_fem(std::shared_ptr<IGrid> grid);
};

FemAssembler Poisson2D_Bubble::build_fem(std::shared_ptr<IGrid> grid) {
    constexpr int GAUSS_POLY = 4;
    // basis count in case of linear elements = number of cell points
    size_t n_bases = grid->n_points() + grid->n_cells();
    // finite elements vector
    std::vector<FemElement> elements;
    // local-to-global basis mapping
    std::vector<std::vector<size_t>> shape_to_basis;

    // set quadrature
    std::shared_ptr<const Quadrature> quad_sqr = quadrature_square_gauss(GAUSS_POLY);
    auto shape_sqr = std::make_shared<QuadrangleBubbleShape>();
    // assemble internal elements
    for (size_t icell = 0; icell < grid->n_cells(); ++icell) {
        std::vector<size_t> ipoints = grid->tab_cell_point(icell);
        Point p0 = grid->point(ipoints[0]);
        Point p1 = grid->point(ipoints[1]);
        Point p2 = grid->point(ipoints[2]);
        Point p3 = grid->point(ipoints[3]);

        auto geom = std::make_shared<QuadrangleLinearGeometry>(p0, p1, p2, p3);
        elements.push_back(FemElement{.geometry = geom, .shape = shape_sqr, .quadrature = quad_sqr});

        ipoints.push_back(grid->n_points() + icell);
        shape_to_basis.push_back(std::move(ipoints));
    }

    // build assembler for internal volume elements
    FemAssembler assem(n_bases, std::move(elements), std::move(shape_to_basis));

    // assemble boundary elements
    std::shared_ptr<const Quadrature> quad_bnd = quadrature_segment_gauss(GAUSS_POLY);
    for (size_t iface: grid->boundary_faces()) {
        assem.add_boundary_element(iface, *grid, quad_bnd);
    }

    return assem;
}

////////////////////////////////////////////////////////////////////////////////
// Poisson2D_Linear
////////////////////////////////////////////////////////////////////////////////
class Poisson2D_Linear : public Poisson2D {
public:
    Poisson2D_Linear(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data)
        : Poisson2D(grid, test_data, build_fem(grid)) {}

private:
    static FemAssembler build_fem(std::shared_ptr<IGrid> grid);
};

FemAssembler Poisson2D_Linear::build_fem(std::shared_ptr<IGrid> grid) {
    // basis count in case of linear elements = number of cell points
    size_t n_bases = grid->n_points();
    // finite elements vector
    std::vector<FemElement> elements;
    // local-to-global basis mapping
    std::vector<std::vector<size_t>> shape_to_basis;

    // set quadrature
    int gauss_poly = 4;
    std::shared_ptr<const Quadrature> quad_tri = quadrature_triangle_gauss(gauss_poly);
    std::shared_ptr<const Quadrature> quad_sqr = quadrature_square_gauss(gauss_poly);
    // canonic shape functions are the same for all linear segment elements
    auto shape_tri = std::make_shared<TriangleLinearShape>();
    auto shape_sqr = std::make_shared<QuadrangleLinearShape>();
    // assemble internal elements
    for (size_t icell = 0; icell < grid->n_cells(); ++icell) {
        std::vector<size_t> ipoints = grid->tab_cell_point(icell);
        Point p0 = grid->point(ipoints[0]);
        Point p1 = grid->point(ipoints[1]);
        Point p2 = grid->point(ipoints[2]);

        if (ipoints.size() == 3) {
            auto geom = std::make_shared<TriangleLinearGeometry>(p0, p1, p2);
            elements.push_back(FemElement{.geometry = geom, .shape = shape_tri, .quadrature = quad_tri});
        } else if (ipoints.size() == 4) {
            Point p3 = grid->point(ipoints[3]);
            auto geom = std::make_shared<QuadrangleLinearGeometry>(p0, p1, p2, p3);
            elements.push_back(FemElement{.geometry = geom, .shape = shape_sqr, .quadrature = quad_sqr});
        } else {
            _THROW_NOT_IMP_;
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

} // namespace

TEST_CASE("Poisson-fem 2D solver, linear elements", "[poisson2-fem1]") {
    std::cout << std::endl << "--- [poisson2-fem1] --- " << std::endl;

    for (size_t n: {5, 10, 20, 50, 100, 200, 500}) {
        auto grid = std::make_shared<RegularGrid2D>(0, 1, 0, 1, n, n);
        auto test_data = std::make_shared<TestProblem2D>();
        Poisson2D_Linear worker(grid, test_data);
        double nrm = worker.solve();
        std::cout << grid->n_cells() << " " << nrm << std::endl;
    }
}
