#include "cfd/debug/printer.hpp"
#include "cfd/debug/saver.hpp"
#include "cfd/fem/elem1d/segment_cubic.hpp"
#include "cfd/fem/elem1d/segment_linear.hpp"
#include "cfd/fem/elem2d/quadrangle_linear.hpp"
#include "cfd/fem/fem_assembler.hpp"
#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/regular_grid2d.hpp"
#include "cfd/grid/ring_grid.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/csrmat.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd/mat/umfpack_solver.hpp"
#include "cfd/numeric_integration/numeric_integration.hpp"
#include "cfd27_test.hpp"
#include "test/utils/filesystem.hpp"

using namespace cfd;

namespace {

constexpr int GAUSS_POLY = 5;

class ITestData {
public:
    virtual ~ITestData() = default;
    virtual double exact_solution(Point p) const = 0;
    virtual double f(Point p) const = 0;
};

class BaseProblem {
public:
    virtual ~BaseProblem() = default;

    BaseProblem(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, double r0, const FemAssembler& fem);

    double solve();

    [[maybe_unused]] void save_vtk(const std::string& filename) const;

protected:
    std::shared_ptr<IGrid> grid_;
    std::shared_ptr<ITestData> test_data_;
    const double r0_;
    FemAssembler fem_;
    std::vector<double> u_;

    std::vector<double> element_mass_matrix(const FemElement& el) const;
    std::vector<double> element_stiffness_matrix(const FemElement& el) const;

    CsrMatrix approximate_lhs() const;
    std::vector<double> approximate_rhs() const;
    double compute_norm2() const;

    virtual double topology_factor(Point p) const = 0;
};

BaseProblem::BaseProblem(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, double r0,
                         const FemAssembler& fem)
    : grid_(grid),
      test_data_(test_data),
      r0_(r0),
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
    for (size_t iface: grid_->boundary_faces()) {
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

    // Dirichlet bc
    for (size_t iface: grid_->boundary_faces()) {
        auto [ielem, elem] = fem_.boundary_element(iface);
        for (size_t ibas: fem_.tab_elem_basis(ielem)) {
            Point p = fem_.reference_point(ibas);
            ret[ibas] = test_data_->exact_solution(p);
        }
    }

    return ret;
}

std::vector<double> BaseProblem::element_stiffness_matrix(const FemElement& el) const {
    auto fun = [&](Point p) -> std::vector<double> {
        const size_t n = el.shape->size();
        std::vector<double> ret(n * n, 0.0);
        auto val = FemElementValue(&el, p);
        double topology = topology_factor(el.geometry->to_physical(p));

        for (size_t ishape = 0; ishape < n; ++ishape) {
            for (size_t jshape = 0; jshape <= ishape; ++jshape) {
                const size_t k1 = ishape * n + jshape;
                Vector g1 = val.shape_physical_gradient(ishape);
                Vector g2 = val.shape_physical_gradient(jshape);
                ret[k1] = topology * dot_product(g1, g2) * val.modj();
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

std::vector<double> BaseProblem::element_mass_matrix(const FemElement& el) const {
    auto fun = [&](Point p) -> std::vector<double> {
        const size_t n = el.shape->size();
        std::vector<double> ret(n * n, 0.0);
        auto val = FemElementValue(&el, p);
        double topology = topology_factor(el.geometry->to_physical(p));

        for (size_t ishape = 0; ishape < n; ++ishape) {
            for (size_t jshape = 0; jshape <= ishape; ++jshape) {
                const size_t k1 = ishape * n + jshape;
                ret[k1] = topology * val.shape_value(ishape) * val.shape_value(jshape) * val.modj();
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

double BaseProblem::compute_norm2() const {
    double integral = 0.0;
    double full_area = 0.0;

    for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
        auto [ielem, el] = fem_.internal_element(icell);

        auto fun = [&](Point p) -> std::vector<double> {
            auto val = FemElementValue(&el, p);

            auto local_u = fem_.local_vector(ielem, u_);
            double uh = val.interpolate(local_u);

            Point p_phys = el.geometry->to_physical(p);
            double topology = topology_factor(p_phys);
            double diff = uh - test_data_->exact_solution(p_phys);
            double modj = val.modj();

            return {diff * diff * modj * topology, modj * topology};
        };

        // compute integral( (u - u_ex)^2 ) in cell
        auto local = el.quadrature->integrate(fun);
        integral += local[0];
        full_area += local[1];
    }

    return std::sqrt(integral / full_area);
}

////////////////////////////////////////////////////////////////////////////////
// PoissonRadial
////////////////////////////////////////////////////////////////////////////////
class PoissonRadial : public BaseProblem {
public:
    virtual ~PoissonRadial() = default;
    PoissonRadial(std::shared_ptr<Grid1D> grid, std::shared_ptr<ITestData> test_data, FemAssembler fem)
        : BaseProblem(grid, test_data, grid->point(0).x, std::move(fem)) {}

private:
    double topology_factor(Point p) const override {
        return 2 * std::numbers::pi * p.x;
    }
};

////////////////////////////////////////////////////////////////////////////////
// Poisson2D
////////////////////////////////////////////////////////////////////////////////
class Poisson2D : public BaseProblem {
public:
    virtual ~Poisson2D() = default;
    Poisson2D(std::shared_ptr<RingGrid> grid, std::shared_ptr<ITestData> test_data, FemAssembler fem)
        : BaseProblem(grid, test_data, grid->point(0).x, std::move(fem)) {}

private:
    double topology_factor(Point) const override {
        return 1.0;
    };
};

////////////////////////////////////////////////////////////////////////////////
// PoissonRadial_Linear
////////////////////////////////////////////////////////////////////////////////
class PoissonRadial_Linear : public PoissonRadial {
public:
    PoissonRadial_Linear(std::shared_ptr<Grid1D> grid, std::shared_ptr<ITestData> test_data)
        : PoissonRadial(grid, test_data, build_fem(grid)) {}

private:
    static FemAssembler build_fem(std::shared_ptr<IGrid> grid);
};

FemAssembler PoissonRadial_Linear::build_fem(std::shared_ptr<IGrid> grid) {
    // basis count in case of linear elements = number of cell points
    size_t n_bases = grid->n_points();
    // finite elements vector
    std::vector<FemElement> elements;
    // local-to-global basis mapping
    std::vector<std::vector<size_t>> shape_to_basis;

    // set quadrature
    std::shared_ptr<const Quadrature> quad = quadrature_segment_gauss(GAUSS_POLY);
    // canonic shape functions are the same for all linear segment elements
    auto shape = std::make_shared<SegmentLinearShape>();
    // assemble internal elements
    for (size_t icell = 0; icell < grid->n_cells(); ++icell) {
        std::vector<size_t> ipoints = grid->tab_cell_point(icell);
        Point p0 = grid->point(ipoints[0]);
        Point p1 = grid->point(ipoints[1]);

        // build geometry
        auto geom = std::make_shared<SegmentLinearGeometry>(p0, p1);
        // build element
        elements.push_back(FemElement{.geometry = geom, .shape = shape, .quadrature = quad});
        // add entry to local-to-global mapping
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
// SegmentExpGeometry
////////////////////////////////////////////////////////////////////////////////
class SegmentExpGeometry : public BasicSegmentGeometry {
public:
    SegmentExpGeometry(std::shared_ptr<BasicSegmentGeometry> basic_geom)
        : BasicSegmentGeometry(basic_geom->p0(), basic_geom->p1()),
          basic_geom_(basic_geom),
          singular_((vector_abs(p0()) + vector_abs(p1())) / (vector_abs(p0()) - vector_abs(p1()))),
          k_(0.5 * (std::log(1 - singular_) - std::log(-1 - singular_))),
          b_(0.5 * (std::log(1 - singular_) + std::log(-1 - singular_))) {}

    JacobiMatrix jacobi(Point xi) const override {
        JacobiMatrix jac = basic_geom_->jacobi(inner_map(xi));
        double dxi = k_ * std::exp(k_ * xi.x + b_);
        jac.j11 *= dxi;
        jac.modj *= dxi;
        return jac;
    }
    Point to_physical(Point xi) const override {
        return basic_geom_->to_physical(inner_map(xi));
    }

private:
    Point inner_map(Point xi) const {
        return Point{std::exp(k_ * xi.x + b_) + singular_};
    };

    std::shared_ptr<const BasicSegmentGeometry> basic_geom_;
    const double singular_;
    const double k_;
    const double b_;
};

class PoissonRadial_ExpGeometry : public PoissonRadial {
public:
    PoissonRadial_ExpGeometry(std::shared_ptr<Grid1D> grid, std::shared_ptr<ITestData> test_data, double exp_geom_r)
        : PoissonRadial(grid, test_data, build_fem(grid, exp_geom_r)) {}

private:
    static FemAssembler build_fem(std::shared_ptr<IGrid> grid, double exp_geom_r);
};

FemAssembler PoissonRadial_ExpGeometry::build_fem(std::shared_ptr<IGrid> grid, double exp_geom_r) {
    // basis count in case of linear elements = number of cell points
    size_t n_bases = grid->n_points();
    // finite elements vector
    std::vector<FemElement> elements;
    // local-to-global basis mapping
    std::vector<std::vector<size_t>> shape_to_basis;

    // set quadrature
    std::shared_ptr<const Quadrature> quad = quadrature_segment_gauss(GAUSS_POLY);
    // canonic shape functions are the same for all linear segment elements
    auto shape = std::make_shared<SegmentLinearShape>();
    // assemble internal elements
    for (size_t icell = 0; icell < grid->n_cells(); ++icell) {
        std::vector<size_t> ipoints = grid->tab_cell_point(icell);
        Point p0 = grid->point(ipoints[0]);
        Point p1 = grid->point(ipoints[1]);

        // build geometry
        double rc = vector_abs(grid->cell_center(icell));
        std::shared_ptr<BasicSegmentGeometry> geom = std::make_shared<SegmentLinearGeometry>(p0, p1);
        if (rc < exp_geom_r) {
            geom = std::make_shared<SegmentExpGeometry>(geom);
        }
        // build element
        elements.push_back(FemElement{.geometry = geom, .shape = shape, .quadrature = quad});
        // add entry to local-to-global mapping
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
// QuadrangleEnriched1Geometry
////////////////////////////////////////////////////////////////////////////////
class QuadrangleEnriched1Geometry : public BasicQuadrangleGeometry {
public:
    // one additional segment point: p4 in [p0, p1], p5 in [p2, p3]
    QuadrangleEnriched1Geometry(Point p0, Point p1, Point p2, Point p3, Point p4, Point p5)
        : BasicQuadrangleGeometry(p0, p1, p2, p3),
          p0_(p0),
          p1_(p1),
          p2_(p2),
          p3_(p3),
          p4_(p4),
          p5_(p5),
          orig_val_4_(orig_shape_.value({0, -1})),
          orig_val_5_(orig_shape_.value({0, 1})) {}

    JacobiMatrix jacobi(Point xi) const override {
        auto dN = shape_grad(xi);
        Vector dx = dN[0] * p0_.x + dN[1] * p1_.x + dN[2] * p2_.x + dN[3] * p3_.x + dN[4] * p4_.x + dN[5] * p5_.x;
        Vector dy = dN[0] * p0_.y + dN[1] * p1_.y + dN[2] * p2_.y + dN[3] * p3_.y + dN[4] * p4_.y + dN[5] * p5_.y;
        JacobiMatrix jac;
        jac.j11 = dx.x;
        jac.j12 = dx.y;
        jac.j21 = dy.x;
        jac.j22 = dy.y;
        jac.modj = jac.j11 * jac.j22 - jac.j21 * jac.j12;
        return jac;
    }

    Point to_physical(Point xi) const override {
        auto N = shape_value(xi);
        return N[0] * p0_ + N[1] * p1_ + N[2] * p2_ + N[3] * p3_ + N[4] * p4_ + N[5] * p5_;
    }

private:
    Point p0_, p1_, p2_, p3_, p4_, p5_;
    QuadrangleLinearShape orig_shape_;
    std::vector<double> orig_val_4_;
    std::vector<double> orig_val_5_;

    std::array<double, 6> shape_value(Point xi) const {
        std::array<double, 6> ret;
        double x = xi.x;
        double y = xi.y;
        std::vector<double> orig = orig_shape_.value(xi);

        ret[4] = (1 - x * x) * (1 - y) / 2.0;
        ret[5] = (1 - x * x) * (1 + y) / 2.0;
        for (size_t i = 0; i < 4; ++i) {
            ret[i] = orig[i] - orig_val_4_[i] * ret[4] - orig_val_5_[i] * ret[5];
        }
        return ret;
    }

    std::array<Vector, 6> shape_grad(Point xi) const {
        std::array<Vector, 6> ret;
        double x = xi.x;
        double y = xi.y;
        std::vector<Vector> orig = orig_shape_.grad(xi);

        ret[4] = {-2 * x * (1 - y) / 2.0, -(1 - x * x) / 2.0};
        ret[5] = {-2 * x * (1 + y) / 2.0, (1 - x * x) / 2.0};
        for (size_t i = 0; i < 4; ++i) {
            ret[i] = orig[i] - orig_val_4_[i] * ret[4] - orig_val_5_[i] * ret[5];
        }
        return ret;
    }
};

////////////////////////////////////////////////////////////////////////////////
// QuadrangleEnriched2Geometry
////////////////////////////////////////////////////////////////////////////////
// Cubic (8-point) geometry transformation: bilinear geometry enriched by two additional points on
// the lower (eta = -1) and on the upper (eta = +1) faces:
//   p4: xi = (-1/3, -1),  p5: xi = (1/3, -1)  -- lower face, between p0 and p1
//   p6: xi = (-1/3, +1),  p7: xi = (1/3, +1)  -- upper face, p6 is the closest to p3, p7 is the closest to p2
class QuadrangleEnriched2Geometry : public BasicQuadrangleGeometry {
public:
    QuadrangleEnriched2Geometry(Point p0, Point p1, Point p2, Point p3, Point p4, Point p5, Point p6, Point p7)
        : BasicQuadrangleGeometry(p0, p1, p2, p3),
          p_{p0, p1, p2, p3, p4, p5, p6, p7} {
        const std::array<Point, 4> xi_add = {Point(-1.0 / 3.0, -1.0), Point(1.0 / 3.0, -1.0), Point(-1.0 / 3.0, 1.0),
                                             Point(1.0 / 3.0, 1.0)};
        for (size_t k = 0; k < 4; ++k) {
            std::vector<double> v = orig_shape_.value(xi_add[k]);
            for (size_t i = 0; i < 4; ++i) {
                orig_val_[k][i] = v[i];
            }
        }
    }

    JacobiMatrix jacobi(Point xi) const override {
        auto dN = shape_grad(xi);
        Vector dx{0, 0};
        Vector dy{0, 0};
        for (size_t i = 0; i < 8; ++i) {
            dx += dN[i] * p_[i].x;
            dy += dN[i] * p_[i].y;
        }
        JacobiMatrix jac;
        jac.j11 = dx.x;
        jac.j12 = dx.y;
        jac.j21 = dy.x;
        jac.j22 = dy.y;
        fill_jacobi_modj_2d(jac);
        return jac;
    }

    Point to_physical(Point xi) const override {
        auto N = shape_value(xi);
        Point ret{0, 0};
        for (size_t i = 0; i < 8; ++i) {
            ret += N[i] * p_[i];
        }
        return ret;
    }

private:
    std::array<Point, 8> p_;
    QuadrangleLinearShape orig_shape_;
    // orig_val_[k][i] = bilinear basis N^_i at the additional point xi_{4+k}
    std::array<std::array<double, 4>, 4> orig_val_;

    std::array<double, 8> shape_value(Point xi) const {
        std::array<double, 8> ret;
        const double x = xi.x;
        const double y = xi.y;
        const double c = 9.0 / 32.0 * (1.0 - x * x);
        const double lm = (1.0 - 3.0 * x) * c; // equals 1 at x = -1/3, zero at x = -1, 1/3, 1
        const double lp = (1.0 + 3.0 * x) * c; // equals 1 at x = +1/3, zero at x = -1, -1/3, 1
        ret[4] = lm * (1.0 - y);
        ret[5] = lp * (1.0 - y);
        ret[6] = lm * (1.0 + y);
        ret[7] = lp * (1.0 + y);
        std::vector<double> orig = orig_shape_.value(xi);
        for (size_t i = 0; i < 4; ++i) {
            ret[i] = orig[i];
            for (size_t k = 0; k < 4; ++k) {
                ret[i] -= orig_val_[k][i] * ret[4 + k];
            }
        }
        return ret;
    }

    std::array<Vector, 8> shape_grad(Point xi) const {
        std::array<Vector, 8> ret;
        const double x = xi.x;
        const double y = xi.y;
        const double c = 9.0 / 32.0 * (1.0 - x * x);
        const double dc = -9.0 / 16.0 * x;
        const double lm = (1.0 - 3.0 * x) * c;
        const double lp = (1.0 + 3.0 * x) * c;
        const double dlm = -3.0 * c + (1.0 - 3.0 * x) * dc;
        const double dlp = 3.0 * c + (1.0 + 3.0 * x) * dc;
        ret[4] = {dlm * (1.0 - y), -lm};
        ret[5] = {dlp * (1.0 - y), -lp};
        ret[6] = {dlm * (1.0 + y), lm};
        ret[7] = {dlp * (1.0 + y), lp};
        std::vector<Vector> orig = orig_shape_.grad(xi);
        for (size_t i = 0; i < 4; ++i) {
            ret[i] = orig[i];
            for (size_t k = 0; k < 4; ++k) {
                ret[i] = ret[i] - orig_val_[k][i] * ret[4 + k];
            }
        }
        return ret;
    }
};

////////////////////////////////////////////////////////////////////////////////
// QuadrangleExpGeometry
////////////////////////////////////////////////////////////////////////////////
// Superposition of the base geometry xi -> x and the exponential transformation of the radial
// coordinate eta' -> eta = exp(k eta' + b) + s. Here eta' is the new radial model coordinate
// (the arc coordinate xi stays untouched). Any function A*ln(eta - s) + B becomes linear in eta'.
// Requirement: the base geometry has linear dependence of the radius on eta
// (true for QuadrangleLinearGeometry and for the arc-enriched geometries of the ring grid).
class QuadrangleExpGeometry : public BasicQuadrangleGeometry {
public:
    QuadrangleExpGeometry(std::shared_ptr<BasicQuadrangleGeometry> basic_geom)
        : BasicQuadrangleGeometry(basic_geom->p0(), basic_geom->p1(), basic_geom->p2(), basic_geom->p3()),
          basic_geom_(basic_geom),
          // p0 (lower face, eta = -1) has the inner radius, p3 (upper face, eta = 1) -- the outer one
          singular_((vector_abs(p0()) + vector_abs(p3())) / (vector_abs(p0()) - vector_abs(p3()))),
          k_(0.5 * (std::log(1 - singular_) - std::log(-1 - singular_))),
          b_(0.5 * (std::log(1 - singular_) + std::log(-1 - singular_))) {}

    JacobiMatrix jacobi(Point xi) const override {
        JacobiMatrix jac = basic_geom_->jacobi(inner_map(xi));
        const double deta = k_ * std::exp(k_ * xi.y + b_);
        // d/d(eta') = d/d(eta) * d(eta)/d(eta'): the second column of the Jacobi matrix is scaled
        jac.j12 *= deta;
        jac.j22 *= deta;
        jac.j32 *= deta;
        jac.modj *= deta;
        return jac;
    }

    Point to_physical(Point xi) const override {
        return basic_geom_->to_physical(inner_map(xi));
    }

private:
    Point inner_map(Point xi) const {
        return Point{xi.x, std::exp(k_ * xi.y + b_) + singular_};
    }

    std::shared_ptr<const BasicQuadrangleGeometry> basic_geom_;
    const double singular_;
    const double k_;
    const double b_;
};

// point on the circular arc [a, b] (|a| == |b|) located at the fraction t in [0, 1] of the arc angle
Point arc_point(Point a, Point b, double t) {
    const double angle = std::atan2(cross_product_2d(a, b), dot_product(a, b));
    return rotate(a, t * angle);
}

///////////////////////////////////////////////////////////////////////
// Poisson2D_Linear
///////////////////////////////////////////////////////////////////////
class Poisson2D_Linear : public Poisson2D {
public:
    // arc_enrichment: 0 -- 4-point geometry, 1 -- 6-point (quadratic), 2 -- 8-point (cubic)
    // exp_geom_r: if > 0, the exponential radial transformation is applied to the cells with the center radius <
    // exp_geom_r
    Poisson2D_Linear(std::shared_ptr<RingGrid> grid, std::shared_ptr<ITestData> test_data, int arc_enrichment,
                     double exp_geom_r = 0.0)
        : Poisson2D(grid, test_data, build_fem(grid, arc_enrichment, exp_geom_r)) {}

private:
    static FemAssembler build_fem(std::shared_ptr<RingGrid> grid, int arc_enrichment, double exp_geom_r);
};

FemAssembler Poisson2D_Linear::build_fem(std::shared_ptr<RingGrid> grid, int arc_enrichment, double exp_geom_r) {
    // basis count in case of linear elements = number of cell points
    size_t n_bases = grid->n_points();
    // finite elements vector
    std::vector<FemElement> elements;
    // local-to-global basis mapping
    std::vector<std::vector<size_t>> shape_to_basis;

    // set quadrature
    std::shared_ptr<const Quadrature> quad = quadrature_square_gauss(GAUSS_POLY);
    // canonic shape functions are the same for all linear segment elements
    auto shape = std::make_shared<QuadrangleLinearShape>();
    // assemble internal elements
    for (size_t icell = 0; icell < grid->n_cells(); ++icell) {
        std::vector<size_t> ipoints = grid->tab_cell_point(icell);
        Point p0 = grid->point(ipoints[0]);
        Point p1 = grid->point(ipoints[1]);
        Point p2 = grid->point(ipoints[2]);
        Point p3 = grid->point(ipoints[3]);

        // build geometry
        std::shared_ptr<BasicQuadrangleGeometry> geom;
        switch (arc_enrichment) {
        case 0:
            geom = std::make_shared<QuadrangleLinearGeometry>(p0, p1, p2, p3);
            break;
        case 1:
            geom = std::make_shared<QuadrangleEnriched1Geometry>(
                p0, p1, p2, p3, vector_abs(p0) * vector_normalize(p0 + p1), vector_abs(p2) * vector_normalize(p2 + p3));
            break;
        case 2:
            geom = std::make_shared<QuadrangleEnriched2Geometry>(
                p0, p1, p2, p3,                                             //
                arc_point(p0, p1, 1.0 / 3.0), arc_point(p0, p1, 2.0 / 3.0), // lower arc: xi = -1/3, 1/3
                arc_point(p3, p2, 1.0 / 3.0), arc_point(p3, p2, 2.0 / 3.0)  // upper arc: xi = -1/3, 1/3
            );
            break;
        default:
            _THROW_NOT_IMP_;
        }
        // exponential transformation of the radial coordinate near the singularity
        if (exp_geom_r > 0 && vector_abs(grid->cell_center(icell)) < exp_geom_r) {
            geom = std::make_shared<QuadrangleExpGeometry>(geom);
        }
        // build element
        elements.push_back(FemElement{.geometry = geom, .shape = shape, .quadrature = quad});
        // add entry to local-to-global mapping
        shape_to_basis.push_back(std::move(ipoints));
    }
    // build assembler for internal volume elements
    FemAssembler assem(n_bases, std::move(elements), std::move(shape_to_basis));

    // assemble boundary elements
    for (size_t iface: grid->boundary_faces()) {
        assem.add_boundary_element(iface, *grid, quadrature_segment_gauss(GAUSS_POLY));
    }

    return assem;
}

////////////////////////////////////////////////////////////////////////////////////
// TestProblemRadial
////////////////////////////////////////////////////////////////////////////////////
class TestProblemRadial : public ITestData {
public:
    TestProblemRadial() {}

    double exact_solution(Point p) const override {
        double r = vector_abs(p);
        return -std::log(r) + 0.25 * std::sin(4 * std::numbers::pi * r);
    }

    // -nabla2(u)
    double f(Point p) const override {
        double r = vector_abs(p);
        double a = 4 * std::numbers::pi * r;
        return std::numbers::pi * (4 * std::numbers::pi * std::sin(a) - 1.0 / r * std::cos(a));
    }
};

} // namespace

TEST_CASE("Poisson-fem radial, linear segment elements", "[poisson1-femlog-linear]") {
    std::cout << std::endl << "--- [poisson1-femlog-linear] --- " << std::endl;

    const double r0 = 1e-3;
    const double r1 = 1.0 + r0;

    auto test_data = std::make_shared<TestProblemRadial>();
    size_t n = 100;
    auto grid = std::make_shared<Grid1D>(r0, r1, n);
    PoissonRadial_Linear worker(grid, test_data);
    double nrm = worker.solve();
    std::cout << n << " " << nrm << std::endl;

    CHECK(nrm == Approx(0.0819201029).margin(1e-8));
}

TEST_CASE("Poisson-fem radial, exponent segment elements", "[poisson1-femlog-exp]") {
    std::cout << std::endl << "--- [poisson1-femlog-exp] --- " << std::endl;

    const double r0 = 1e-3;
    const double r1 = 1.0 + r0;
    const double exp_geom_r = 0.1;

    size_t n = 100;
    auto test_data = std::make_shared<TestProblemRadial>();
    auto grid = std::make_shared<Grid1D>(r0, r1, n);
    PoissonRadial_ExpGeometry worker(grid, test_data, exp_geom_r);
    double nrm = worker.solve();
    std::cout << n << " " << nrm << std::endl;

    CHECK(nrm == Approx(0.0040504828).margin(1e-8));
}

TEST_CASE("Poisson-fem radial, linear 2d elements", "[poisson2-femlog-linear]") {
    std::cout << std::endl << "--- [poisson2-femlog-linear] --- " << std::endl;

    const double r0 = 1e-3;
    const double r1 = 1.0 + r0;
    const int arc_enrichment = 1;
    const double narc = 16;

    auto test_data = std::make_shared<TestProblemRadial>();
    size_t nrad = 100;
    auto grid = std::make_shared<RingGrid>(r0, r1, narc, nrad);
    Poisson2D_Linear worker(grid, test_data, arc_enrichment);
    double nrm = worker.solve();
    std::cout << nrad << " " << nrm << std::endl;

    CHECK(nrm == Approx(0.0819011455).margin(1e-8));
}

////////////////////////////////////////////////////////////////////////////////////
// Geometry unit test
////////////////////////////////////////////////////////////////////////////////////
TEST_CASE("Ring sector geometries", "[femlog-geometry]") {
    std::cout << std::endl << "--- [femlog-geometry] --- " << std::endl;

    const double r0 = 1.0;
    const double r1 = 2.0;
    const double angle = std::numbers::pi / 8.0;
    const Point p0 = rotate({r0, 0}, angle);
    const Point p1 = Point{r0, 0};
    const Point p2 = Point{r1, 0};
    const Point p3 = rotate({r1, 0}, angle);
    // exact ring sector area
    const double exact_area = 0.5 * angle * (r1 * r1 - r0 * r0);

    auto quad = quadrature_square_gauss(GAUSS_POLY);
    auto area = [&](const IElementGeometry& geom) {
        auto fun = [&](Point xi) -> std::vector<double> { return {geom.jacobi(xi).modj}; };
        return quad->integrate(fun)[0];
    };

    QuadrangleLinearGeometry g0(p0, p1, p2, p3);
    QuadrangleEnriched1Geometry g1(p0, p1, p2, p3, arc_point(p0, p1, 0.5), arc_point(p3, p2, 0.5));
    auto pl = [&](double t) { return arc_point(p0, p1, t); };
    auto pu = [&](double t) { return arc_point(p3, p2, t); };
    auto g2_ptr = std::make_shared<QuadrangleEnriched2Geometry>(p0, p1, p2, p3, pl(1.0 / 3), pl(2.0 / 3), pu(1.0 / 3),
                                                                pu(2.0 / 3));
    const QuadrangleEnriched2Geometry& g2 = *g2_ptr;

    // interpolation properties: reference points go to the target points, arc points lie on circles
    CHECK(vector_abs(g2.to_physical({-1, -1}) - p0) < 1e-14);
    CHECK(vector_abs(g2.to_physical({1, -1}) - p1) < 1e-14);
    CHECK(vector_abs(g2.to_physical({1, 1}) - p2) < 1e-14);
    CHECK(vector_abs(g2.to_physical({-1, 1}) - p3) < 1e-14);
    CHECK(vector_abs(g2.to_physical({-1.0 / 3.0, -1})) == Approx(r0).margin(1e-14));
    CHECK(vector_abs(g2.to_physical({1.0 / 3.0, -1})) == Approx(r0).margin(1e-14));
    CHECK(vector_abs(g2.to_physical({-1.0 / 3.0, 1})) == Approx(r1).margin(1e-14));
    CHECK(vector_abs(g2.to_physical({1.0 / 3.0, 1})) == Approx(r1).margin(1e-14));
    CHECK(vector_abs(g2.to_physical({0.5, -1}) - pl(0.5 + 0.25)) < 1e-4);

    // Jacobi matrix vs finite differences
    for (Point xi: {Point(0.3, -0.4), Point(-0.7, 0.9)}) {
        const double h = 1e-6;
        Point dxi = (g2.to_physical({xi.x + h, xi.y}) - g2.to_physical({xi.x - h, xi.y})) / (2 * h);
        Point deta = (g2.to_physical({xi.x, xi.y + h}) - g2.to_physical({xi.x, xi.y - h})) / (2 * h);
        JacobiMatrix jac = g2.jacobi(xi);
        CHECK(jac.j11 == Approx(dxi.x).margin(1e-8));
        CHECK(jac.j21 == Approx(dxi.y).margin(1e-8));
        CHECK(jac.j12 == Approx(deta.x).margin(1e-8));
        CHECK(jac.j22 == Approx(deta.y).margin(1e-8));
    }

    // the higher the geometry order, the better the area
    const double e0 = std::abs(area(g0) - exact_area);
    const double e1 = std::abs(area(g1) - exact_area);
    const double e2 = std::abs(area(g2) - exact_area);
    std::cout << "area errors: " << e0 << " " << e1 << " " << e2 << std::endl;
    CHECK(e1 < e0);
    CHECK(e2 < e1);

    // exponential geometry: radius is exp-like in eta', the arc coordinate is untouched
    QuadrangleExpGeometry ge(g2_ptr);
    CHECK(vector_abs(ge.to_physical({0.2, -1}) - g2.to_physical({0.2, -1})) < 1e-13);
    CHECK(vector_abs(ge.to_physical({0.2, 1}) - g2.to_physical({0.2, 1})) < 1e-13);
    // ln(r) is linear in eta'
    auto lnr = [&](double eta) { return std::log(vector_abs(ge.to_physical({0.0, eta}))); };
    CHECK(lnr(0.0) == Approx(0.5 * (lnr(-1.0) + lnr(1.0))).margin(1e-12));
    CHECK(lnr(0.5) == Approx(0.75 * lnr(1.0) + 0.25 * lnr(-1.0)).margin(1e-12));
    // Jacobi matrix vs finite differences
    {
        const double h = 1e-6;
        Point xi{0.3, 0.2};
        Point dxi = (ge.to_physical({xi.x + h, xi.y}) - ge.to_physical({xi.x - h, xi.y})) / (2 * h);
        Point deta = (ge.to_physical({xi.x, xi.y + h}) - ge.to_physical({xi.x, xi.y - h})) / (2 * h);
        JacobiMatrix jac = ge.jacobi(xi);
        CHECK(jac.j11 == Approx(dxi.x).margin(1e-7));
        CHECK(jac.j21 == Approx(dxi.y).margin(1e-7));
        CHECK(jac.j12 == Approx(deta.x).margin(1e-7));
        CHECK(jac.j22 == Approx(deta.y).margin(1e-7));
    }
    // area is the same
    CHECK(area(ge) == Approx(area(g2)).margin(1e-10));
}

////////////////////////////////////////////////////////////////////////////////////
// Grid convergence studies
//
// Tests are hidden ([.]) because of long running time. Run them explicitly, for example
//   ./cfd27_test "[poisson1-femlog-conv]"
// Results are written to csv files in the current working directory and printed to stdout.
// Plot them by test_data/femlog_plot.py
////////////////////////////////////////////////////////////////////////////////////
namespace {

const std::vector<size_t>& conv_nrad() {
    static const std::vector<size_t> ret{10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000};
    return ret;
}

const std::vector<size_t>& conv_narc() {
    static const std::vector<size_t> ret{8, 16, 32, 64};
    return ret;
}

constexpr double R0 = 1e-3;
constexpr double R1 = 1.0 + R0;
constexpr double EXP_GEOM_R = 0.1;

} // namespace

TEST_CASE("Poisson-fem radial, grid convergence", "[.][poisson1-femlog-conv]") {
    std::cout << std::endl << "--- [poisson1-femlog-conv] --- " << std::endl;

    auto test_data = std::make_shared<TestProblemRadial>();
    std::ofstream fs("femlog_conv_1d.csv");
    fs << "basis,nrad,norm2" << std::endl;
    fs << std::setprecision(12);

    for (size_t nrad: conv_nrad()) {
        auto grid = std::make_shared<Grid1D>(R0, R1, nrad);
        double nrm_lin = PoissonRadial_Linear(grid, test_data).solve();
        double nrm_exp = PoissonRadial_ExpGeometry(grid, test_data, EXP_GEOM_R).solve();
        std::cout << nrad << " " << nrm_lin << " " << nrm_exp << std::endl;
        fs << "linear," << nrad << "," << nrm_lin << std::endl;
        fs << "exp," << nrad << "," << nrm_exp << std::endl;
    }
}

TEST_CASE("Poisson-fem 2d, linear basis, grid convergence", "[.][poisson2-femlog-conv]") {
    std::cout << std::endl << "--- [poisson2-femlog-conv] --- " << std::endl;

    auto test_data = std::make_shared<TestProblemRadial>();
    std::ofstream fs("femlog_conv_2d_linear.csv");
    fs << "arc_enrichment,narc,nrad,norm2" << std::endl;
    fs << std::setprecision(12);

    // 0 -- 4-point, 1 -- 6-point, 2 -- 8-point geometry
    for (int arc_enrichment: {0, 1, 2}) {
        for (size_t narc: conv_narc()) {
            for (size_t nrad: conv_nrad()) {
                auto grid = std::make_shared<RingGrid>(R0, R1, narc, nrad);
                double nrm = Poisson2D_Linear(grid, test_data, arc_enrichment).solve();
                std::cout << "enr=" << arc_enrichment << " narc=" << narc << " nrad=" << nrad << " " << nrm
                          << std::endl;
                fs << arc_enrichment << "," << narc << "," << nrad << "," << nrm << std::endl;
                fs.flush();
            }
        }
    }
}

TEST_CASE("Poisson-fem 2d, exponential basis, grid convergence", "[.][poisson2-femlog-conv-exp]") {
    std::cout << std::endl << "--- [poisson2-femlog-conv-exp] --- " << std::endl;

    auto test_data = std::make_shared<TestProblemRadial>();
    std::ofstream fs("femlog_conv_2d_exp.csv");
    fs << "arc_enrichment,narc,nrad,norm2" << std::endl;
    fs << std::setprecision(12);

    // exponential transformation is implemented for the 6-point and 8-point geometries
    for (int arc_enrichment: {1, 2}) {
        for (size_t narc: conv_narc()) {
            for (size_t nrad: conv_nrad()) {
                auto grid = std::make_shared<RingGrid>(R0, R1, narc, nrad);
                double nrm = Poisson2D_Linear(grid, test_data, arc_enrichment, EXP_GEOM_R).solve();
                std::cout << "enr=" << arc_enrichment << " narc=" << narc << " nrad=" << nrad << " " << nrm
                          << std::endl;
                fs << arc_enrichment << "," << narc << "," << nrad << "," << nrm << std::endl;
                fs.flush();
            }
        }
    }
}

TEST_CASE("Poisson-fem, save vtk for paraview", "[.][poisson-femlog-vtk]") {
    std::cout << std::endl << "--- [poisson-femlog-vtk] --- " << std::endl;

    auto test_data = std::make_shared<TestProblemRadial>();
    const size_t nrad = 50;
    const size_t narc = 32;

    auto grid1 = std::make_shared<Grid1D>(R0, R1, nrad);
    PoissonRadial_Linear w1(grid1, test_data);
    std::cout << "1d linear: " << w1.solve() << std::endl;
    w1.save_vtk("femlog_1d_linear.vtk");
    PoissonRadial_ExpGeometry w2(grid1, test_data, EXP_GEOM_R);
    std::cout << "1d exp:    " << w2.solve() << std::endl;
    w2.save_vtk("femlog_1d_exp.vtk");

    auto grid2 = std::make_shared<RingGrid>(R0, R1, narc, nrad);
    Poisson2D_Linear w3(grid2, test_data, 2);
    std::cout << "2d linear: " << w3.solve() << std::endl;
    w3.save_vtk("femlog_2d_linear.vtk");
    Poisson2D_Linear w4(grid2, test_data, 2, EXP_GEOM_R);
    std::cout << "2d exp:    " << w4.solve() << std::endl;
    w4.save_vtk("femlog_2d_exp.vtk");
}
