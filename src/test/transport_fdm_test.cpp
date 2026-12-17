#include "cfd/debug/tictoc.hpp"
#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/csrmat.hpp"
#include "cfd/mat/lodmat.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd27_test.hpp"
#include "utils/tvd_limiter.hpp"
#include <ranges>
#include <numbers>
#include <format>
#include <filesystem>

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

    const std::vector<double>& solution() const {
        return u_;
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
    void set_boundary_values(std::vector<double>& values) const {
        values.front() = test_data_->exact_solution(grid_.point(0).x, time_);
        values.back() = test_data_->exact_solution(grid_.point(grid_.n_points() - 1).x, time_);
    }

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

class SinData : public ITestData { // task_3

public:
    double init_solution(double x) const override {
        return std::sin(4.0 * std::numbers::pi * x);
    };
};

class StepData : public ITestData { // task_3
    static constexpr double SIGMA = 0.1;
public:
    double init_solution(double x) const override {
        return (x <= SIGMA && x >= -SIGMA) ? 1.0 : 0.0;
    };
};

///////////////////////////////////////////////////////////////////////////////
// Explicit transport 1D solver
///////////////////////////////////////////////////////////////////////////////

// Unit transport velocity, as in ITestData::exact_solution.
template<Limiter L>
double antidiffusive_flux(const std::vector<double>& u, size_t i) {
    double r = compute_slope_ratio(u[i - 1], u[i], u[i + 1]);
    return limiter<L>(r) * ((u[i] + u[i + 1]) / 2.0 - u[i]);
}

enum class FluxMode { Standard, SkipZeroAntidiffusion };

template<Limiter L, FluxMode mode = FluxMode::Standard>
class ExplicitScheme : public BaseProblem {
public:
    ExplicitScheme(size_t n_cells, double dt, std::shared_ptr<ITestData> test_data)
        : BaseProblem(n_cells, dt, test_data) {}

private:
    void impl_step() override {
        std::vector<double> fp = u_;
        if constexpr (mode == FluxMode::Standard || L != Limiter::UPWIND) {
            for (size_t i = 1; i + 1 < fp.size(); ++i) {
                fp[i] += antidiffusive_flux<L>(u_, i);
            }
        }

        set_boundary_values(u_);
        for (size_t i = 1; i < grid_.n_points() - 1; ++i) {
            u_[i] = u_[i] - dt_ / h_ * (fp[i] - fp[i - 1]);
        }
    }
};

///////////////////////////////////////////////////////////////////////////////
// Common time step for all theta schemes
///////////////////////////////////////////////////////////////////////////////
class ThetaSchemeBase : public BaseProblem {
public:
    ThetaSchemeBase(size_t n_cells, double dt, double theta, std::shared_ptr<ITestData> test_data)
        : BaseProblem(n_cells, dt, test_data), theta_(theta) {}

    size_t max_iters() const {
        return max_iters_;
    }

    double mean_iters() const {
        return time_steps_ ? static_cast<double>(total_iters_) / static_cast<double>(time_steps_) : 0.0;
    }

protected:
    const double theta_;

private:
    static constexpr double ITERATION_EPS = 1e-6;
    static constexpr size_t MAX_ITER = 100;
    size_t time_steps_ = 0;
    size_t total_iters_ = 0;
    size_t max_iters_ = 0;

    virtual std::vector<double> build_rhs() const = 0;
    virtual std::vector<double> compute_residual(const std::vector<double>& rhs) = 0;
    virtual void solve_correction(const std::vector<double>& residual, std::vector<double>& delta) = 0;

    void impl_step() override final {
        // Form the right-hand side before updating the boundary values.
        auto rhs = build_rhs();
        set_boundary_values(rhs);
        u_.front() = rhs.front();
        u_.back() = rhs.back();

        double norm = 0.0;
        for (size_t iter = 0; iter < MAX_ITER; ++iter) {
            const auto residual = compute_residual(rhs);
            norm = compute_norm2(residual);
            if (norm < ITERATION_EPS) {
                ++time_steps_;
                total_iters_ += iter;
                max_iters_ = std::max(max_iters_, iter);
                return;
            }

            std::vector<double> delta(u_.size(), 0.0);
            solve_correction(residual, delta);
            std::ranges::transform(u_, delta, u_.begin(), std::plus<double>());
        }
        throw std::runtime_error("Max iteration reached with r = " + std::to_string(norm));
    }
};

///////////////////////////////////////////////////////////////////////////////
// Matrix assembly shared by the two original preconditioners
///////////////////////////////////////////////////////////////////////////////
template<Limiter L>
class MatrixThetaScheme : public ThetaSchemeBase {
public:
    MatrixThetaScheme(size_t n_cells, double dt, double theta, std::shared_ptr<ITestData> test_data)
        : ThetaSchemeBase(n_cells, dt, theta, test_data),
          E_(init_build_e()),
          L_(init_build_l()),
          B_(init_build_b()) {}

protected:
    static constexpr int SOLVER_MAX_ITER = 100;
    static constexpr double SOLVER_EPS = 1e-8;
    const LodMatrix E_;
    const LodMatrix L_;
    const LodMatrix B_;
    LodMatrix lhs_{0};

private:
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

    std::vector<double> build_rhs() const override {
        LodMatrix r1 = LodMatrix::sum(1.0, dt_ * (1 - theta_), E_, L_);
        LodMatrix fa = build_antidiffusion(u_);
        LodMatrix r2 = LodMatrix::sum(1.0, dt_ * (1 - theta_), r1, fa);
        return r2.mult_vec(u_);
    }

    std::vector<double> compute_residual(const std::vector<double>& rhs) override {
        LodMatrix fa = build_antidiffusion(u_);
        lhs_ = LodMatrix::sum(1.0, -dt_ * theta_, B_, fa);
        std::vector<double> residual(u_.size());
        std::ranges::transform(rhs, lhs_.mult_vec(u_), residual.begin(), std::minus<double>());
        return residual;
    }
};

template<Limiter L>
class ThetaScheme_UpwindPreconditioner : public MatrixThetaScheme<L> {
public:
    ThetaScheme_UpwindPreconditioner(size_t n_cells, double dt, double theta, std::shared_ptr<ITestData> test_data)
        : MatrixThetaScheme<L>(n_cells, dt, theta, test_data),
          solver_(this->SOLVER_MAX_ITER, this->SOLVER_EPS) {
        solver_.set_matrix(this->B_.to_csr());
    }

private:
    AmgcMatrixSolver solver_;

    void solve_correction(const std::vector<double>& residual, std::vector<double>& delta) override {
        solver_.solve(residual, delta);
    }
};

template<Limiter L>
class ThetaScheme_FullPreconditioner : public MatrixThetaScheme<L> {
public:
    using MatrixThetaScheme<L>::MatrixThetaScheme;

private:
    void solve_correction(const std::vector<double>& residual, std::vector<double>& delta) override {
        AmgcMatrixSolver::solve_slae(this->lhs_.to_csr(), residual, delta,
                                     this->SOLVER_MAX_ITER, this->SOLVER_EPS);
    }
};

///////////////////////////////////////////////////////////////////////////////
// Task 5. Matrix-free theta scheme with the upwind preconditioner (section 2.5.4.3)
///////////////////////////////////////////////////////////////////////////////
template<Limiter L>
class MatrixFreeUpwindScheme : public ThetaSchemeBase {
public:
    MatrixFreeUpwindScheme(size_t n_cells, double dt, double theta, std::shared_ptr<ITestData> test_data)
        : ThetaSchemeBase(n_cells, dt, theta, test_data) {
        if constexpr (L != Limiter::UPWIND) {
            antidiffusion_.resize(u_.size());
            update_antidiffusion();
        }
    }

private:
    // Antidiffusive flux at i + 1/2. The flux at the left boundary is zero.
    std::vector<double> antidiffusion_;

    void update_antidiffusion() {
        for (size_t i = 1; i + 1 < u_.size(); ++i) {
            antidiffusion_[i] = antidiffusive_flux<L>(u_, i);
        }
    }

    // Apply one row of K(u) = L + F^a(u) without assembling a matrix.
    double transport(size_t i) const {
        double value = u_[i - 1] - u_[i];
        if constexpr (L != Limiter::UPWIND) {
            value += antidiffusion_[i - 1] - antidiffusion_[i];
        }
        return value / h_;
    }

    std::vector<double> build_rhs() const override {
        // The last residual evaluation saved the fluxes of the converged layer.
        std::vector<double> rhs = u_;
        for (size_t i = 1; i + 1 < u_.size(); ++i) {
            rhs[i] += (1.0 - theta_) * dt_ * transport(i);
        }
        return rhs;
    }

    std::vector<double> compute_residual(const std::vector<double>& rhs) override {
        if constexpr (L != Limiter::UPWIND) {
            update_antidiffusion();
        }
        std::vector<double> residual(u_.size(), 0.0);
        for (size_t i = 1; i + 1 < u_.size(); ++i) {
            residual[i] = rhs[i] - u_[i] + theta_ * dt_ * transport(i);
        }
        return residual;
    }

    void solve_correction(const std::vector<double>& residual, std::vector<double>& delta) override {
        // Fixed SOR sweeps for B delta = residual, B = I - theta * dt * L.
        // Dirichlet corrections stay zero. Each row uses the updated left neighbour.
        constexpr size_t SOR_SWEEPS = 4;
        constexpr double OMEGA = 1.01;
        const double lower = -theta_ * dt_ / h_;
        const double diagonal = 1.0 - lower;
        for (size_t sweep = 0; sweep < SOR_SWEEPS; ++sweep) {
            for (size_t i = 1; i + 1 < delta.size(); ++i) {
                double b_delta = lower * delta[i - 1] + diagonal * delta[i];
                delta[i] += OMEGA * (residual[i] - b_delta) / diagonal;
            }
        }
    }
};

} // namespace

void compute(BaseProblem& worker, const std::string& out_file, double save_dt, double tend) { // task_1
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

void dynamic_view(const std::shared_ptr<ITestData>& test, const std::string& prefix) {
    
    const double tend = 0.5;
    const double dt = 1e-2;
    const double save_dt = 0.05;
    const size_t n_cells = 20;

    {
        // EXPLICIT + UPWIND
        ExplicitScheme<Limiter::UPWIND> worker(n_cells, dt, test);
        compute(worker, std::format("explicit_upwind_{}", prefix), save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
    }

    {
        // IMPLICIT + UPWIND
        ThetaScheme_FullPreconditioner<Limiter::UPWIND> worker(n_cells, dt, 1.0, test);
        compute(worker, std::format("implicit_upwind_{}", prefix), save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
    }

    {
        // CRANK-NICOLSON + MINMOD
        ThetaScheme_FullPreconditioner<Limiter::MINMOD> worker(n_cells, dt, 0.5, test);
        compute(worker, std::format("crank-nicolson_minmod_{}", prefix), save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
    }

    {
        // CRANK-NICOLSON + CENTRAL
        ThetaScheme_FullPreconditioner<Limiter::CENTRAL> worker(n_cells, dt, 0.5, test);
        compute(worker, std::format("crank-nicolson_central_{}", prefix), save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
    }
}

void grid_convergence(const std::shared_ptr<ITestData>& test, const std::string& prefix) {// task_2

    const double tend = 0.5;
    const double dt = 1e-4;
    const double save_dt = 0.05;
    
    const std::vector<size_t> cell_counts = {10, 16, 32, 64, 128, 256, 512, 1028, 2000, 3000, 4000, 5000, 5100, 7000, 8000, 9000, 10000};
    std::string folder = "convergence/" + prefix;
    std::filesystem::create_directories(folder);
    {
        std::ofstream file(folder + "/explicit_upwind.csv");
        file << "N Error" << std::endl;
        for(auto n_cells : cell_counts) {
            // EXPLICIT + UPWIND
            ExplicitScheme<Limiter::UPWIND> worker(n_cells, dt, test);
            compute(worker, "", save_dt, tend);
            double norm = worker.compute_norm2();
            file << n_cells << " " << norm << std::endl;
        }
        file.close();
        
    }

    {
        std::ofstream file(folder + "/implicit_upwind.csv");
        file << "N Error" << std::endl;
        for (auto n_cells : cell_counts) {
            // IMPLICIT + UPWIND
            ThetaScheme_FullPreconditioner<Limiter::UPWIND> worker(n_cells, dt, 1.0, test);
            compute(worker, "", save_dt, tend);
            double norm = worker.compute_norm2();
            file << n_cells << " " << norm << std::endl;
        }
        file.close();
        
    }

    {
        std::ofstream file(folder + "/explicit_minmod.csv");
        file << "N Error" << std::endl;
        for (auto n_cells : cell_counts) {
            // EXPLICIT + MINMOD 
            ExplicitScheme<Limiter::MINMOD> worker(n_cells, dt, test);
            compute(worker, "", save_dt, tend);
            double norm = worker.compute_norm2();
            file << n_cells << " " << norm << std::endl;
        }
        file.close();
        
    }

    {
        std::ofstream file(folder + "/explicit_superbee.csv");
        file << "N Error" << std::endl;
        for (auto n_cells : cell_counts) {
            // EXPLICIT + SUPERBEE
            ExplicitScheme<Limiter::SUPERBEE> worker(n_cells, dt, test);
            compute(worker, "", save_dt, tend);
            double norm = worker.compute_norm2();
            file << n_cells << " " << norm << std::endl;
        }
        file.close();
        
    }

    {
        std::ofstream file(folder + "/crank-nicolson_minmod.csv");
        file << "N Error" << std::endl;
        for (auto n_cells : cell_counts) {
            // CRANK-NICOLSON + MINMOD
            ThetaScheme_FullPreconditioner<Limiter::MINMOD> worker(n_cells, dt, 0.5, test);
            compute(worker, "", save_dt, tend);
            double norm = worker.compute_norm2();
            file << n_cells << " " << norm << std::endl;
        }
        file.close();
        
    }

}

TEST_CASE("Transport 1D fdm solver task_1", "[transport1-fdm-task1]") {
    std::cout << std::endl << "--- cfd_test [transport1-fdm-task1] --- " << std::endl;
    auto test = std::make_shared<GaussData>();
    dynamic_view(test, "gauss");
}

TEST_CASE("Transport 1D fdm solver task_3", "[transport1-fdm-task3]") {
    std::cout << std::endl << "--- cfd_test [transport1-fdm-task3] --- " << std::endl;
    auto test_sin = std::make_shared<SinData>();
    auto test_step = std::make_shared<StepData>();
    dynamic_view(test_sin, "sin");
    dynamic_view(test_step, "step");

    grid_convergence(test_sin,"sin"); // после того как тест упадет, запустить этот тест, но закомментировав эту строку
    grid_convergence(test_step,"step");
}

TEST_CASE("Transport 1D fdm solver task_2", "[transport1-fdm-task2]") {
    auto test = std::make_shared<GaussData>();
    grid_convergence(test,"gauss");
}

TEST_CASE("Transport 1D fdm solver task_4", "[transport1-fdm-task4]") {
    auto test = std::make_shared<GaussData>();
    double tend = 0.5;
    double save_dt = 0.05;
    
    auto run = [&](size_t n, double dt, double theta) {
        ThetaScheme_FullPreconditioner<Limiter::MINMOD> full(n, dt, theta, test);
        ThetaScheme_UpwindPreconditioner<Limiter::MINMOD> upw(n, dt, theta, test);
        CHECK_NOTHROW(compute(full, "", save_dt, tend));
        CHECK_NOTHROW(compute(upw, "", save_dt, tend));
        
        std::cout << std::endl << "N=" << n << " dt=" << dt << " theta=" << theta << std::endl;
        std::cout << "upw: mean_iters=" << upw.mean_iters() << std::endl;
        std::cout << "      max_iters=" << upw.max_iters() << std::endl;
        std::cout << "      norm=" << upw.compute_norm2() << std::endl;
        std::cout << "full: mean_iters=" << full.mean_iters() << std::endl;
        std::cout << "      max_iters=" << full.max_iters() << std::endl;
        std::cout << "      norm=" << full.compute_norm2() << std::endl;
    };
    run(10, 1e-4, 0.5);
    run(1000, 1e-4, 0.5);
    run(2000, 1e-4, 0.5);
    run(3000, 1e-4, 0.5);
    run(5000, 1e-4, 0.5);
    run(6000, 1e-4, 0.5);
    run(7000, 1e-4, 0.5);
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

TEST_CASE("Transport 1D fdm solver task_5", "[transport1-fdm-task5]") {
    auto test = std::make_shared<GaussData>();
    constexpr double dt = 1e-4;
    constexpr double tend = 0.5;
    constexpr double save_dt = 0.05;

    // Time only the integration. An empty output path disables VTK export.
    auto measure = [&](BaseProblem& scheme, const std::string& name) {
        dbg::ScopedTic timer(name);
        compute(scheme, "", save_dt, tend);
    };

    for (size_t n: {500, 1000}) {
        auto compare = [&](const std::string& name, BaseProblem& before, BaseProblem& after) {
            const auto label = std::format("{} N={}", name, n);
            measure(before, label + " before");
            measure(after, label + " after");

            INFO(label);
            std::vector<double> diff(before.solution().size());
            std::ranges::transform(before.solution(), after.solution(), diff.begin(), std::minus<double>());
            CHECK(before.compute_norm2(diff) < 1e-5);
        };

        {
            ExplicitScheme<Limiter::UPWIND> before(n, dt, test);
            ExplicitScheme<Limiter::UPWIND, FluxMode::SkipZeroAntidiffusion> after(n, dt, test);
            compare("Explicit-UPWIND", before, after);
        }
        {
            ThetaScheme_UpwindPreconditioner<Limiter::UPWIND> before(n, dt, 1.0, test);
            MatrixFreeUpwindScheme<Limiter::UPWIND> after(n, dt, 1.0, test);
            compare("Implicit-UPWIND", before, after);
        }
        for (double theta: {0.5, 1.0}) {
            ThetaScheme_UpwindPreconditioner<Limiter::MINMOD> before(n, dt, theta, test);
            MatrixFreeUpwindScheme<Limiter::MINMOD> after(n, dt, theta, test);
            compare(theta < 1.0 ? "CN-MINMOD" : "Implicit-MINMOD", before, after);
        }
    }
}
