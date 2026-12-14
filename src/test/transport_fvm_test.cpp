#include "cfd/fvm/fvm_extended_collocations.hpp"
#include "cfd/fvm/fvm_gradient.hpp"
#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/regular_grid2d.hpp"
#include "cfd/grid/ring_grid.hpp"
#include "cfd/grid/unstructured_grid2d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/csrmat.hpp"
#include "cfd/mat/lodmat.hpp"
#include "cfd/mat/nonlinear_solver.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd27_test.hpp"
#include "utils/tvd_limiter.hpp"
#include <algorithm>

using namespace cfd;

namespace {

class ITestData {
public:
    virtual ~ITestData() = default;

    virtual Vector velocity(Point p) const = 0;
    virtual double init_solution(Point x) const = 0;
    double exact_solution(Point p, double t) const {
        return init_solution(p - t * velocity(p));
    }
};

////////////////////////////////////////////////////////////////////////////////
// BaseProblem
////////////////////////////////////////////////////////////////////////////////
class BaseProblem {
public:
    virtual ~BaseProblem() = default;

    BaseProblem(std::shared_ptr<IGrid> grid, double dt, std::shared_ptr<ITestData> test_data)
        : grid_(grid),
          ecol_(*grid_),
          grad_computer_(std::make_shared<GaussLinearFvmCellGradient>(*grid_, ecol_)),
          dt_(dt),
          test_data_(test_data),
          u_(ecol_.size(), 0.0),
          un_(grid_->n_faces(), 0.0) {

        for (size_t icolloc = 0; icolloc < ecol_.size(); ++icolloc) {
            u_[icolloc] = test_data_->init_solution(ecol_.points[icolloc]);
        }

        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            Point p = grid_->face_center(iface);
            Vector n_ij = grid_->face_normal(iface);
            un_[iface] = dot_product(test_data_->velocity(p), n_ij);
        }

        update_bc();
    }

    void step() {
        time_ += dt_;
        impl_step();
    }

    void save_vtk(const std::string& filename) const {
        grid_->save_vtk(filename);
        VtkUtils::add_cell_data(u_, "numerical", filename, grid_->n_cells());

        std::vector<double> exact(grid_->n_cells());
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            exact[icell] = test_data_->exact_solution(grid_->cell_center(icell), time_);
        }
        VtkUtils::add_cell_data(exact, "exact", filename, grid_->n_cells());
    }

    double current_time() const {
        return time_;
    }

    double compute_norm2() const {
        double norm2 = 0.0;
        double full_vol = 0.0;
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            double diff = u_[icell] - test_data_->exact_solution(grid_->cell_center(icell), time_);
            double vol = grid_->cell_volume(icell);
            norm2 += vol * pow2(diff);
            full_vol += vol;
        }
        return std::sqrt(norm2 / full_vol);
    }

protected:
    std::shared_ptr<IGrid> grid_;
    const FvmExtendedCollocations ecol_;
    const std::shared_ptr<IFvmCellGradient> grad_computer_;
    const double dt_;
    const std::shared_ptr<ITestData> test_data_;
    std::vector<double> u_;
    std::vector<double> un_;
    double time_ = 0.0;

    void update_bc() {
        for (size_t iface: grid_->boundary_faces()) {
            size_t icol = ecol_.boundary_colloc(iface);
            u_[icol] = test_data_->exact_solution(grid_->face_center(iface), time_);
        }
    }

    virtual void impl_step() = 0;
};

////////////////////////////////////////////////////////////////////////////////
// ExplicitSolver
////////////////////////////////////////////////////////////////////////////////
template<Limiter L>
class ExplicitSolver : public BaseProblem {
public:
    ExplicitSolver(std::shared_ptr<IGrid> grid, double dt, std::shared_ptr<ITestData> data)
        : BaseProblem(grid, dt, data) {}

private:
    virtual void impl_step() override {
        // fluxes
        std::vector<double> fluxes = compute_face_fluxes(u_);

        // solve
        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            auto [cell_left, cell_right] = grid_->tab_face_cell(iface);
            double f = fluxes[iface] * grid_->face_area(iface);
            if (cell_left != INVALID_INDEX) {
                u_[cell_left] -= dt_ / grid_->cell_volume(cell_left) * f;
            }
            if (cell_right != INVALID_INDEX) {
                u_[cell_right] += dt_ / grid_->cell_volume(cell_right) * f;
            }
        }
        update_bc();
    }

    std::vector<double> compute_face_fluxes(const std::vector<double>& u) const {
        std::vector<Vector> grad = grad_computer_->compute(u);

        std::vector<double> fluxes(grid_->n_faces(), 0.0);
        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            auto [left, right] = ecol_.tab_face_colloc(iface);
            double un = un_[iface];
            if (un < 0) {
                std::swap(left, right);
            }

            double r = 0;
            if (ecol_.is_internal_colloc(left) && ecol_.is_internal_colloc(right)) {
                Vector ci = ecol_.points[left];
                Vector cj = ecol_.points[right];
                double u_prev = u[right] - 2 * dot_product(cj - ci, grad[left]);
                r = compute_slope_ratio(u_prev, u[left], u[right]);
            }
            double phi = limiter<L>(r);
            double f_i = u[left];
            double f_j = u[right];
            fluxes[iface] = un * (f_i + 0.5 * phi * (f_j - f_i));
        }
        return fluxes;
    }
};

/////////////////////////////////////////////////////////
// GaussData
/////////////////////////////////////////////////////////
class GaussData : public ITestData {
    static constexpr double SIGMA = 0.1;

public:
    double init_solution(Point p) const override {
        return std::exp(-pow2(p.x / SIGMA));
    };
    Vector velocity(Point) const override {
        return {1, 0, 0};
    }
};

} // namespace

TEST_CASE("Transport 1D FVM solver", "[transport1-fvm-explicit]") {
    std::cout << std::endl << "--- cfd_test [transport1-fvm-explicit] --- " << std::endl;
    const double tend = 0.4;
    const double save_dt = 0.05;
    const size_t n_cells = 50;

    auto compute = [&](BaseProblem& worker, const std::string& out_file) {
        std::unique_ptr<VtkUtils::TimeSeriesWriter> writer;
        if (!out_file.empty()) {
            writer = std::make_unique<VtkUtils::TimeSeriesWriter>(out_file);
            writer->set_time_step(save_dt);
            worker.save_vtk(writer->add(0.0));
        }
        while (worker.current_time() < tend - 1e-9) {
            worker.step();
            if (writer) {
                if (auto fn = writer->add(worker.current_time()); !fn.empty()) {
                    worker.save_vtk(fn);
                }
            }
        }
    };

    auto data = std::make_shared<GaussData>();
    {
        const double dt = 2e-3;
        auto grid = std::make_shared<Grid1D>(0, 1, n_cells);
        ExplicitSolver<Limiter::MINMOD> worker(grid, dt, data);
        compute(worker, "transport1");
        double norm2 = worker.compute_norm2();
        std::cout << "norm2 = " << norm2 << std::endl;
        CHECK(norm2 == Approx(0.0339889995).margin(1e-6));
    }
}
