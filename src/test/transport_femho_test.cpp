#include "cfd/debug/printer.hpp"
#include "cfd/fem/elem1d/segment_linear.hpp"
#include "cfd/fem/fem_assembler.hpp"
#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/algebraic_bc.hpp"
#include "cfd/mat/lodmat.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd/numeric_integration/numeric_integration.hpp"
#include "cfd27_test.hpp"

using namespace cfd;

namespace {

class ITestData {
public:
    virtual ~ITestData() = default;
    virtual double init_solution(Point p) const = 0;

    double exact_solution(Point p, double t) const {
        return init_solution({p.x - t});
    }
};

class BaseProblem {
public:
    virtual ~BaseProblem() = default;

    BaseProblem(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, CsrMatrix cmat, double dt)
        : grid_(grid),
          test_data_(test_data),
          dt_(dt),
          cmat_(std::move(cmat)),
          u_(grid_->n_points(), 0) {

        // init solution
        for (size_t i = 0; i < u_.size(); ++i) {
            u_[i] = test_data_->init_solution(grid_->point(i));
        }
        u_.back() = u_[0];
    }

    double step() {
        auto add_scaled = [](const std::vector<double>& a, const std::vector<double>& b, double scale) {
            std::vector<double> ret(a.size());
            for (size_t i = 0; i < a.size(); ++i) {
                ret[i] = a[i] + scale * b[i];
            }
            return ret;
        };

        //// euler scheme
        // auto k1 = compute_rhs(u_);
        // u_ = add_scaled(u_, k1, dt_);

        // RK4 для du/dt = F(u)
        auto k1 = compute_rhs(u_);
        auto k2 = compute_rhs(add_scaled(u_, k1, 0.5 * dt_));
        auto k3 = compute_rhs(add_scaled(u_, k2, 0.5 * dt_));
        auto k4 = compute_rhs(add_scaled(u_, k3, dt_));

        for (size_t i = 0; i < u_.size(); ++i) {
            u_[i] += (dt_ / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }

        current_time_ += dt_;
        return current_time_;
    }

    void save_vtk(std::string filename) const {
        grid_->save_vtk(filename);
        VtkUtils::add_point_data(u_, "numerical", filename, grid_->n_points());

        // save exact solution
        std::vector<double> exact(grid_->n_points());
        for (size_t i = 0; i < grid_->n_points(); ++i) {
            exact[i] = test_data_->exact_solution(grid_->point(i), current_time_);
        }
        VtkUtils::add_point_data(exact, "exact", filename);
    }

    virtual double compute_norm2() const = 0;

protected:
    std::shared_ptr<const IGrid> grid_;
    std::shared_ptr<const ITestData> test_data_;
    const double dt_;
    CsrMatrix cmat_;
    std::vector<double> u_;
    double current_time_ = 0;

    virtual std::vector<double> compute_rhs(const std::vector<double>& y) const = 0;
};

///////////////////////////////////////////////////////////
// FDProblem
///////////////////////////////////////////////////////////
class FDProblem : public BaseProblem {
public:
    FDProblem(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, double dt)
        : BaseProblem(grid, test_data, build_cmat(grid), dt) {}

    double compute_norm2() const override {
        double ret = 0;
        double vol = 0;
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            double uh = 0.5 * (u_[icell] + u_[icell + 1]);
            double ue = test_data_->exact_solution(grid_->cell_center(icell), current_time_);
            double diff = uh - ue;
            double cell_vol = grid_->cell_volume(icell);
            ret += diff * diff * cell_vol;
            vol += cell_vol;
        }
        return std::sqrt(ret / vol);
    };

private:
    static CsrMatrix build_cmat(std::shared_ptr<IGrid> grid) {
        LodMatrix cmat(grid->n_points());
        double h = grid->point(1).x - grid->point(0).x;
        size_t n = grid->n_points();
        for (size_t i = 0; i < n; ++i) {
            size_t iprev = (i == 0) ? n - 2 : i - 1;
            cmat.set_value(i, i, -1.0 / h);
            cmat.set_value(i, iprev, 1.0 / h);
        }
        return cmat.to_csr();
    }

    std::vector<double> compute_rhs(const std::vector<double>& y) const override {
        return cmat_.mult_vec(y);
    }
};

///////////////////////////////////////////////////////////
// FemProblem
///////////////////////////////////////////////////////////
class FemProblem : public BaseProblem {
public:
    FemProblem(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, double dt, FemAssembler fem)
        : BaseProblem(grid, test_data, build_cmat(grid, fem), dt),
          fem_(std::move(fem)),
          slv_(build_solver(grid, fem_)) {}

    double compute_norm2() const override {
        double integral = 0.0;
        double full_area = 0.0;

        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            auto [ielem, elem] = fem_.internal_element(icell);

            auto fun = [&](Point p) -> std::vector<double> {
                auto val = FemElementValue(&elem, p);

                auto local_u = fem_.local_vector(ielem, u_);
                double uh = val.interpolate(local_u);

                Point p_phys = elem.geometry->to_physical(p);
                double diff = uh - test_data_->exact_solution(p_phys, current_time_);
                double modj = val.modj();

                return {diff * diff * modj, modj};
            };

            std::shared_ptr<const Quadrature> quadrature = quadrature_segment_gauss(5);

            // compute integral( (u - u_ex)^2 ) in cell
            auto local = quadrature->integrate(fun);
            integral += local[0];
            full_area += local[1];
        }

        return std::sqrt(integral / full_area);
    };

protected:
    static CsrMatrix build_cmat(std::shared_ptr<IGrid> grid, const FemAssembler& fem) {
        CsrMatrix cmat = fem.zero_matrix();
        std::vector<Vector> v1(fem.n_bases(), Point{1.0});

        for (size_t icell = 0; icell < grid->n_cells(); ++icell) {
            auto [ielem, elem] = fem.internal_element(icell);

            auto fun = [&](Point p) -> std::vector<double> {
                const size_t n = elem.shape->size();
                const std::vector<Vector> element_velocity = fem.local_vector(ielem, v1);

                std::vector<double> ret(n * n, 0.0);
                FemElementValue val(&elem, p);

                for (size_t ishape = 0; ishape < n; ++ishape) {
                    for (size_t jshape = 0; jshape < n; ++jshape) {
                        const size_t k1 = ishape * n + jshape;
                        Vector vel = val.interpolate(element_velocity);
                        Vector g2 = val.shape_physical_gradient(jshape);
                        ret[k1] = -dot_product(vel, g2) * val.shape_value(ishape) * val.modj();
                    }
                }

                return ret;
            };

            std::vector<double> local_transport = elem.quadrature->integrate(fun);
            fem.add_to_global_matrix(ielem, local_transport, cmat.vals);
        }

        return cmat;
    }

    static AmgcMatrixSolver build_solver(std::shared_ptr<IGrid> grid, const FemAssembler& fem) {
        CsrMatrix mass = fem.zero_matrix();

        for (size_t icell = 0; icell < grid->n_cells(); ++icell) {
            auto [ielem, elem] = fem.internal_element(icell);

            auto fun = [&](Point p) -> std::vector<double> {
                const size_t n = elem.shape->size();
                std::vector<double> ret(n * n, 0.0);
                FemElementValue val(&elem, p);
                for (size_t ishape = 0; ishape < n; ++ishape) {
                    for (size_t jshape = 0; jshape < n; ++jshape) {
                        const size_t k1 = ishape * n + jshape;
                        ret[k1] = val.shape_value(ishape) * val.shape_value(jshape) * val.modj();
                    }
                }
                return ret;
            };

            std::vector<double> local = elem.quadrature->integrate(fun);
            fem.add_to_global_matrix(ielem, local, mass.vals);
        }

        size_t per_row = grid->n_points() - 1;
        change_csr_row(mass, per_row, {{0, -1.0}, {per_row, 1.0}});

        AmgcMatrixSolver slv;
        slv.set_matrix(mass);
        return slv;
    }

    std::vector<double> compute_rhs(const std::vector<double>& y) const override {
        std::vector<double> delta(y.size(), 0.0);
        slv_.solve(cmat_.mult_vec(y), delta);
        return delta;
    }

    FemAssembler fem_;
    AmgcMatrixSolver slv_;
};

class LinearFemProblem : public FemProblem {
public:
    LinearFemProblem(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, double dt)
        : FemProblem(grid, test_data, dt, build_fem(grid)) {}

protected:
    static FemAssembler build_fem(std::shared_ptr<IGrid> grid) {
        constexpr int GAUSS_POLY = 2;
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
            if (icell == grid->n_cells() - 1) {
                // periodic
                ipoints[1] = 0;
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
};

class LinearTvdFemProblem : public LinearFemProblem {
public:
    LinearTvdFemProblem(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, double dt)
        : LinearFemProblem(grid, test_data, dt),
          AlgebraicTvd(cmat_, limiter<UPWIND>) {

        // low order transport: L = K + D
        for (size_t i = 0; i < cmat_.vals.size(); ++i) {
            cmat_.vals[i] += transport_diffusion.vals[i];
        }

        // lumped_mass
        lumped_mass_.resize(fem_.n_bases(), 0.0);
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            auto [ielem, elem] = fem_.internal_element(icell);

            auto fun = [&](Point p) -> std::vector<double> {
                const size_t n = elem.shape->size();
                std::vector<double> ret(n, 0.0);
                FemElementValue val(&elem, p);
                for (size_t ishape = 0; ishape < n; ++ishape) {
                    ret[ishape] = val.shape_value(ishape) * val.modj();
                }
                return ret;
            };

            std::vector<double> local = elem.quadrature->integrate(fun);
            fem_.add_to_global_vector(ielem, local, lumped_mass_);
        }
    }

private:
    std::vector<double> lumped_mass_;

    std::vector<double> compute_rhs(const std::vector<double>& y) const override {
        std::vector<double> rhs = cmat_.mult_vec(y);
        std::vector<double> delta(y.size(), 0.0);
        for (size_t i = 0; i < y.size() - 1; ++i) {
            delta[i] = rhs[i] / lumped_mass_[i];
        }
        delta.back() = delta[0];
        return delta;
    }
};

//////////////////////////////////////////////////////////////////
// TestData
//////////////////////////////////////////////////////////////////
class SinTestData : public ITestData {
    double init_solution(Point p) const override {
        return std::sin(2 * std::numbers::pi * p.x);
    }
};

class StepTestData : public ITestData {
public:
    double init_solution(Point p) const override {
        double x = p.x;
        if (x < 0.0) {
            return init_solution({p.x + 1.0});
        } else if (x >= 1.0) {
            return init_solution({p.x - 1.0});
        } else if (x <= 0.1) {
            return 1.0;
        } else {
            return 0.0;
        }
    }
};

} // namespace

TEST_CASE("Sinwave", "[transport1-fdm]") {
    double CFL = 0.5;
    double tend = 1.0;
    double save_time = 0.05;
    // for (size_t n: {1000}){

    for (size_t n: {10, 100, 1000, 10'000}) {

        auto test_problem = std::make_shared<SinTestData>();
        auto grid = std::make_shared<Grid1D>(0, 1.0, n);
        double dt = CFL * (grid->point(1).x - grid->point(0).x);
        FDProblem worker(grid, test_problem, dt);

        auto writer = std::make_unique<VtkUtils::TimeSeriesWriter>("transport");
        writer->set_time_step(save_time);
        worker.save_vtk(writer->add(0));

        double tm = 0.0;
        while (tm < tend - 1e-12) {
            tm = worker.step();
            if (std::string fn = writer->add(tm); !fn.empty()) {
                worker.save_vtk(fn);
            }
        }

        std::cout << n << " " << worker.compute_norm2() << std::endl;
    }
}

TEST_CASE("Sinwave", "[transport1-fem]") {
    double CFL = 0.5;
    double tend = 1.0;
    double save_time = 0.05;
    // for (size_t n: {1000}){

    for (size_t n: {10, 100, 1000, 10'000}) {

        auto test_problem = std::make_shared<SinTestData>();
        // auto test_problem = std::make_shared<StepTestData>();
        auto grid = std::make_shared<Grid1D>(0, 1.0, n);
        double dt = CFL * (grid->point(1).x - grid->point(0).x);
        LinearUpwindFemProblem worker(grid, test_problem, dt);

        auto writer = std::make_unique<VtkUtils::TimeSeriesWriter>("transport");
        writer->set_time_step(save_time);
        worker.save_vtk(writer->add(0));

        double tm = 0.0;
        while (tm < tend - 1e-12) {
            tm = worker.step();
            if (std::string fn = writer->add(tm); !fn.empty()) {
                worker.save_vtk(fn);
            }
        }

        std::cout << n << " " << worker.compute_norm2() << std::endl;
    }
}
