#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/csrmat.hpp"
#include "cfd/mat/lodmat.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd27_test.hpp"
#include "utils/tvd_limiter.hpp"
#include <ranges>

using namespace cfd;

namespace {

class ITestData {
public:
    virtual ~ITestData() = default;

    virtual double init_solution(double x) const = 0;

    double exact_solution(double x, double t) const {
        return init_solution(x - t);
    }
};

////////////////////////////////////////////////////////////////////////////////
// BaseProblem
////////////////////////////////////////////////////////////////////////////////
class BaseProblem {
public:
    virtual ~BaseProblem() {}

    BaseProblem(size_t n_cells, double dt, std::shared_ptr<ITestData> test_data)
        : grid_(0, 1, n_cells),
          h_(1.0 / static_cast<double>(n_cells)),
          dt_(dt),
          test_data_(test_data),
          u_(grid_.n_points()) {
        for (size_t i = 0; i < grid_.n_points(); ++i) {
            u_[i] = test_data_->init_solution(grid_.point(i).x);
        }
    }

    void step() {
        time_ += dt_;
        impl_step();
    }

    void save_vtk(const std::string& filename) {
        // save grid
        grid_.save_vtk(filename);

        // save numerical solution
        VtkUtils::add_point_data(u_, "numerical", filename);

        // save exact solution
        std::vector<double> exact(grid_.n_points());
        for (size_t i = 0; i < grid_.n_points(); ++i) {
            exact[i] = test_data_->exact_solution(grid_.point(i).x, time_);
        }
        VtkUtils::add_point_data(exact, "exact", filename);
    }

    double current_time() const {
        return time_;
    }

    double compute_norm2() const {
        std::vector<double> diff(u_.size());
        for (size_t i = 0; i < grid_.n_points(); ++i) {
            diff[i] = u_[i] - test_data_->exact_solution(grid_.point(i).x, time_);
        }
        return compute_norm2(diff);
    }

    double compute_norm2(const std::vector<double>& v) const {
        // weights
        std::vector<double> w(grid_.n_points(), h_);
        w.front() = w.back() = h_ / 2.0;

        // sum
        double sum = 0;
        for (size_t i = 0; i < w.size(); ++i) {
            sum += w[i] * pow2(v[i]);
        }

        double len = grid_.point(grid_.n_points() - 1).x - grid_.point(0).x;
        return std::sqrt(sum / len);
    }

protected:
    const Grid1D grid_;
    const double h_;
    const double dt_;
    const std::shared_ptr<ITestData> test_data_;
    std::vector<double> u_;
    double time_ = 0;

private:
    virtual void impl_step() = 0;
};

class GaussData : public ITestData {
    static constexpr double SIGMA = 0.1;

public:
    double init_solution(double x) const override {
        return std::exp(-pow2(x / SIGMA));
    };
};

///////////////////////////////////////////////////////////////////////////////
// Explicit transport 1D solver
///////////////////////////////////////////////////////////////////////////////

template<Limiter L>
class ExplicitScheme : public BaseProblem {
    constexpr static double U = 1.0;

public:
    ExplicitScheme(size_t n_cells, double dt, std::shared_ptr<ITestData> test_data)
        : BaseProblem(n_cells, dt, test_data) {}

private:
    void impl_step() override {
        // 1. compute tvd-fluxes
        std::vector<double> fp(grid_.n_points(), 0.0);
        // 1.1 upwind
        for (size_t i = 0; i < fp.size(); ++i) {
            double fl = U * u_[i];
            fp[i] = fl;
        }
        // 1.2 antidiffusion
        for (size_t i = 1; i < fp.size() - 1; ++i) {
            // slope ratio
            double r = compute_slope_ratio(u_[i - 1], u_[i], u_[i + 1]);
            // Limiter
            double P = limiter<L>(r);

            // Low and High order fluxes
            double fl = U * u_[i];
            double fh = U * (u_[i] + u_[i + 1]) / 2.0;

            // antidiffuxion flux
            fp[i] += P * (fh - fl);
        }

        // 2. BC
        u_[0] = test_data_->exact_solution(grid_.point(0).x, time_);
        u_.back() = test_data_->exact_solution(grid_.point(grid_.n_points() - 1).x, time_);

        // 3. Explicit Solve
        for (size_t i = 1; i < grid_.n_points() - 1; ++i) {
            u_[i] = u_[i] - dt_ / h_ * (fp[i] - fp[i - 1]);
        }
    }
};

///////////////////////////////////////////////////////////////////////////////
// Implicit transport 1D solver, Full Preconditioner
///////////////////////////////////////////////////////////////////////////////
template<Limiter L>
class ThetaScheme_FullPreconditioner : public BaseProblem {
    constexpr static double ITERATION_EPS = 1e-6;
    constexpr static size_t SOLVER_MAX_ITER = 100;
    constexpr static double SOLVER_EPS = 1e-8;
    constexpr static size_t MAX_ITER = 100;

public:
    ThetaScheme_FullPreconditioner(size_t n_cells, double dt, double theta, std::shared_ptr<ITestData> test_data)
        : BaseProblem(n_cells, dt, test_data),
          theta_(theta),
          E_(init_build_e()),
          L_(init_build_l()),
          B_(init_build_b()) {}

private:
    const double theta_;
    const LodMatrix E_;
    const LodMatrix L_;
    const LodMatrix B_;

    void impl_step() override {
        // right side
        std::vector<double> rhs = build_rhs(u_);

        // update boundary values
        u_.front() = test_data_->exact_solution(grid_.point(0).x, time_);
        u_.back() = test_data_->exact_solution(grid_.point(grid_.n_points() - 1).x, time_);

        double r;
        for (size_t iter = 0; iter < MAX_ITER; ++iter) {
            // left side
            LodMatrix lhs = build_lhs(u_);
            // residual and exit condition
            std::vector<double> residual = compute_residual(lhs, rhs, u_);
            r = compute_norm2(residual);
            if (r < ITERATION_EPS) {
                return;
            }
            // current iteration solution
            std::vector<double> delta(u_.size(), 0.0);
            AmgcMatrixSolver::solve_slae(lhs.to_csr(), residual, delta, SOLVER_MAX_ITER, SOLVER_EPS);
            std::ranges::transform(u_, delta, u_.begin(), std::plus<double>());
        }
        throw std::runtime_error("Max iteration reached with r = " + std::to_string(r));
    }

    LodMatrix init_build_e() const {
        LodMatrix ret(grid_.n_points());
        for (size_t i = 0; i < ret.n_rows(); ++i) {
            ret.set_value(i, i, 1.0);
        }
        return ret;
    };

    LodMatrix init_build_l() const {
        LodMatrix ret(grid_.n_points());
        for (size_t i = 1; i < ret.n_rows(); ++i) {
            ret.set_value(i, i, -1.0 / h_);
            ret.set_value(i, i - 1, 1.0 / h_);
        }
        return ret;
    };

    LodMatrix init_build_b() const {
        auto ret = LodMatrix::sum(1.0, -dt_ * theta_, E_, L_);
        // bc
        ret.set_unit_row(0);
        ret.set_unit_row(grid_.n_points() - 1);
        return ret;
    };

    LodMatrix build_antidiffusion(const std::vector<double>& u) const {
        LodMatrix ret(grid_.n_points());

        // F(r)
        std::vector<double> lim_values(grid_.n_points(), 0.0);
        for (size_t i = 1; i < grid_.n_points() - 1; ++i) {
            double r = compute_slope_ratio(u[i - 1], u[i], u[i + 1]);
            lim_values[i] = limiter<L>(r);
        }

        for (size_t i = 1; i < grid_.n_points() - 1; ++i) {
            ret.set_value(i, i, (lim_values[i] + lim_values[i - 1]) / 2.0 / h_);
            ret.set_value(i, i - 1, -(lim_values[i - 1]) / 2.0 / h_);
            ret.set_value(i, i + 1, -(lim_values[i]) / 2.0 / h_);
        }

        return ret;
    }

    std::vector<double> build_rhs(const std::vector<double>& u_old) const {
        LodMatrix r1 = LodMatrix::sum(1.0, dt_ * (1 - theta_), E_, L_);
        LodMatrix fa = build_antidiffusion(u_old);
        LodMatrix r2 = LodMatrix::sum(1.0, dt_ * (1 - theta_), r1, fa);
        std::vector<double> ret = r2.mult_vec(u_old);
        // bc
        ret.front() = test_data_->exact_solution(grid_.point(0).x, time_);
        ret.back() = test_data_->exact_solution(grid_.point(grid_.n_points() - 1).x, time_);

        return ret;
    };

    LodMatrix build_lhs(const std::vector<double>& u) const {
        LodMatrix fa = build_antidiffusion(u);
        return LodMatrix::sum(1, -dt_ * theta_, B_, fa);
    }

    std::vector<double> compute_residual(const IMatrix& lhs, const std::vector<double>& rhs,
                                         const std::vector<double>& u) const {
        std::vector<double> ret(u.size());
        std::ranges::transform(rhs, lhs.mult_vec(u), ret.begin(), std::minus<double>());
        return ret;
    }
};

} // namespace

void compute(BaseProblem& worker, std::string out_file, double save_dt, double tend) {
    // non-stationary saver
    std::unique_ptr<VtkUtils::TimeSeriesWriter> writer;
    if (!out_file.empty()) {
        writer = std::make_unique<VtkUtils::TimeSeriesWriter>(out_file);
        writer->set_time_step(save_dt);
        std::string out_filename = writer->add(0);
        worker.save_vtk(out_filename);
    }

    while (worker.current_time() < tend - 1e-6) {
        // solve problem
        worker.step();

        // export solution to vtk
        if (writer) {
            if (auto fn = writer->add(worker.current_time()); !fn.empty()) {
                worker.save_vtk(fn);
            }
        }
    }
}

TEST_CASE("Transport 1D fdm solver task_1", "[transport1-fdm-task1]") {
    std::cout << std::endl << "--- cfd_test [transport1-fdm-task1] --- " << std::endl;
    
    const double tend = 0.5;
    const double dt = 1e-2;
    const double save_dt = 0.05;
    const size_t n_cells = 20;

    auto test = std::make_shared<GaussData>();

    {
        // EXPLICIT + UPWIND
        ExplicitScheme<Limiter::UPWIND> worker(n_cells, dt, test);
        compute(worker, "explicit_upwind", save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
    }

    {
        // IMPLICIT + UPWIND
        ThetaScheme_FullPreconditioner<Limiter::UPWIND> worker(n_cells, dt, 1.0, test);
        compute(worker, "implicit_upwind", save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
    }

    {
        // CRANK-NICOLSON + MINMOD
        ThetaScheme_FullPreconditioner<Limiter::MINMOD> worker(n_cells, dt, 0.5, test);
        compute(worker, "crank-nicolson_minmod", save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
    }

    {
        // CRANK-NICOLSON + CENTRAL
        ThetaScheme_FullPreconditioner<Limiter::CENTRAL> worker(n_cells, dt, 0.5, test);
        compute(worker, "crank-nicolson_central", save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
    }
}
TEST_CASE("Transport 1D fdm solver task_2", "[transport1-fdm-task2]") {

}

TEST_CASE("Transport 1D fdm solver", "[transport1-fdm]") {
    std::cout << std::endl << "--- cfd_test [transport1-fdm] --- " << std::endl;
    // parameters
    const double tend = 0.5;
    const double dt = 1e-2;
    const double save_dt = 0.05;
    const size_t n_cells = 20;

    auto test = std::make_shared<GaussData>();

    // =========== EXPLICIT worker
    {
        // UPWIND
        ExplicitScheme<Limiter::UPWIND> worker(n_cells, dt, test);
        compute(worker, "transport1", save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
        CHECK(norm == Approx(0.193719381).margin(1e-5));
    }
    {
        // MINMOD
        ExplicitScheme<Limiter::MINMOD> worker(n_cells, dt, test);
        compute(worker, "transport1", save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
        CHECK(norm == Approx(0.1172775615).margin(1e-5));
    }

    // =========== THETA worker
    {
        // EXPLICIT + UPWIND
        ThetaScheme_FullPreconditioner<Limiter::UPWIND> worker(n_cells, dt, 0.0, test);
        compute(worker, "transport1", save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
        CHECK(norm == Approx(0.193719381).margin(1e-5));
    }

    {
        // EXPLICIT + MINMOD
        ThetaScheme_FullPreconditioner<Limiter::MINMOD> worker(n_cells, dt, 0.0, test);
        compute(worker, "transport1", save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
        CHECK(norm == Approx(0.1172775615).margin(1e-5));
    }

    {
        // IMPLICIT + UPWIND
        ThetaScheme_FullPreconditioner<Limiter::UPWIND> worker(n_cells, dt, 1.0, test);
        compute(worker, "transport1", save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
        CHECK(norm == Approx(0.2235033611).margin(1e-5));
    }

    {
        // CRANK-NICOLSON + UPWIND
        ThetaScheme_FullPreconditioner<Limiter::UPWIND> worker(n_cells, dt, 0.5, test);
        compute(worker, "transport1", save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
        CHECK(norm == Approx(0.2101423661).margin(1e-5));
    }

    {
        // CRANK-NICOLSON + MINMOD
        double dt1 = 1e-3;
        size_t n_cells1 = 100;
        ThetaScheme_FullPreconditioner<Limiter::MINMOD> worker(n_cells1, dt1, 0.5, test);
        compute(worker, "transport1", save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
        CHECK(norm == Approx(0.0235738243).margin(1e-5));
    }
}
