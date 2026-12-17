#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/csrmat.hpp"
#include "cfd/mat/lodmat.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd27_test.hpp"
#include "cfd/grid/regular_grid2d.hpp"

using namespace cfd;

///////////////////////////////////////////////////////////////////////////////
// Poisson 1D solver
///////////////////////////////////////////////////////////////////////////////

namespace {

enum class BoundaryCondition {
    FIRST,
    SECOND_1,
    SECOND_2,
};

class PoissonProblemBase {
public:
    virtual ~PoissonProblemBase() = default;

    // returns norm2(u - u_exact)
    double solve() {
        CsrMatrix mat = approximate_lhs();
        std::vector<double> rhs = approximate_rhs();

        AmgcMatrixSolver solver;
        solver.set_matrix(mat);
        solver.solve(rhs, u_);

        return compute_norm2();
    }

    // saves numerical and exact solution into the vtk format
    void save_vtk(const std::string& filename) {
        const IGrid& g = grid();
        g.save_vtk(filename);
        VtkUtils::add_point_data(u_, "numerical", filename);

        std::vector<double> exact(g.n_points());
        for (size_t i = 0; i < exact.size(); ++i) {
            exact[i] = exact_solution(g.point(i));
        }
        VtkUtils::add_point_data(exact, "exact", filename);
    }

    virtual double exact_solution(Point p) const = 0;

protected:
    double weighted_norm2(const std::vector<double>& weights, double measure) const {
        const IGrid& g = grid();
        double sum = 0;
        for (size_t i = 0; i < weights.size(); ++i) {
            double diff = u_[i] - exact_solution(g.point(i));
            sum += weights[i] * diff * diff;
        }
        return std::sqrt(sum / measure);
    }

private:
    std::vector<double> u_;

    virtual const IGrid& grid() const = 0;
    virtual CsrMatrix approximate_lhs() const = 0;
    virtual std::vector<double> approximate_rhs() const = 0;
    virtual double compute_norm2() const = 0;
};

class Problem : public PoissonProblemBase {
public:
    // u(x) = sin(10*x^2)
    double exact_solution(Point p) const override {
        double x = p.x;
        return sin(10 * x * x);
    }

    // du/dx = 20*x*cos(10*x^2)
    double dudx(Point p) const {
        double x = p.x;
        return 20 * x * cos(10 * x * x);
    }

    // -d^2 u(x)/d x^2
    double rhs(Point p) const {
        double x = p.x;
        return 400 * x * x * sin(10 * x * x) - 20 * cos(10 * x * x);
    }

    Problem(size_t n_cells, BoundaryCondition bc = BoundaryCondition::FIRST) : grid_(0, 1, n_cells), bc_(bc) {}

private:
    const Grid1D grid_;
    BoundaryCondition bc_;

    const IGrid& grid() const override {
        return grid_;
    }

    CsrMatrix approximate_lhs() const override {
        // constant h = x[1] - x[0]
        double h = grid_.point(1).x - grid_.point(0).x;

        // fill using 'easy-to-construct' sparse matrix format
        LodMatrix mat(grid_.n_points());
        // internal
        double diag = 2.0 / h / h;
        double nondiag = -1.0 / h / h;
        for (size_t i = 1; i < grid_.n_points() - 1; ++i) {
            mat.add_value(i, i - 1, nondiag);
            mat.add_value(i, i + 1, nondiag);
            mat.add_value(i, i, diag);
        }
        // bc
        if (bc_ == BoundaryCondition::FIRST) {
            mat.add_value(0, 0, 1);
        } else if (bc_ == BoundaryCondition::SECOND_1) {
            mat.add_value(0, 0, 1.0 / h);
            mat.add_value(0, 1, -1.0 / h);
        } else if (bc_ == BoundaryCondition::SECOND_2) {
            mat.add_value(0, 0, 1.0 / (h * h));
            mat.add_value(0, 1, -1.0 / (h * h));
        } 
        mat.add_value(grid_.n_points() - 1, grid_.n_points() - 1, 1);
           
        // return 'easy-to-use' sparse matrix format
        return mat.to_csr();
    }

    std::vector<double> approximate_rhs() const override {
        // constant h = x[1] - x[0]
        double h = grid_.point(1).x - grid_.point(0).x;
        std::vector<double> ret(grid_.n_points());
        // internal
        for (size_t i = 1; i < grid_.n_points() - 1; ++i) {
            ret[i] = rhs(grid_.point(i));
        }
        // bc
        if (bc_ == BoundaryCondition::FIRST) {
            ret[0] = exact_solution(grid_.point(0));
        } else if (bc_ == BoundaryCondition::SECOND_1) {
            ret[0] = -dudx(grid_.point(0));
        } else if (bc_ == BoundaryCondition::SECOND_2) {
            ret[0] = -dudx(grid_.point(0)) / h + 0.5 * rhs(grid_.point(0));
        } 
        ret[grid_.n_points() - 1] = exact_solution(grid_.point(grid_.n_points() - 1));

        return ret;
    }

    double compute_norm2() const override {
        // weights
        double h = grid_.point(1).x - grid_.point(0).x;
        std::vector<double> w(grid_.n_points(), h);
        w[0] = w[grid_.n_points() - 1] = h / 2;

        double len = grid_.point(grid_.n_points() - 1).x - grid_.point(0).x;
        return weighted_norm2(w, len);
    }
};
} // namespace

TEST_CASE("Poisson 1D solver, Finite Difference Method", "[poisson1-fdm][ex3-1]") {
    std::cout << std::endl << "--- [poisson1-fdm] --- " << std::endl;

    // precalculated norm2 results for some n_cells values
    // used for CHECK procedures
    std::map<size_t, double> norm2_for_compare{
        {10, 0.179124},
        {100, 0.00158055},
        {1000, 1.57849e-05},
    };

    // loop over n_cells value
    for (size_t n_cells: {10, 20, 50, 100, 200, 500, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 90000, 100000, 110000, 120000, 130000, 150000, 170000, 190000,200000, 210000, 230000, 250000, 270000, 290000, 400000, 450000, 500000, 550000, 600000, 650000, 700000, 800000, 900000,1000000}) {
        
        // build test solver
        Problem problem(n_cells);

        // solve and find norm2
        double n2 = problem.solve();

        // save into poisson1_ncells={n_cells}.vtk
       // problem.save_vtk(std::format("poisson1_fdm_n={}.vtk", n_cells));

        // print (N_CELLS, NORM2) table entry
        std::cout << n_cells << " " << n2 << std::endl;

        // CHECK if result for this n_cells
        // presents in the norm2_for_compare dictionary
        auto found = norm2_for_compare.find(n_cells);
        if (found != norm2_for_compare.end()) {
            CHECK(n2 == Approx(found->second).margin(1e-6));
        }
    }
}
// Task 2. Neumann boundary conditions
TEST_CASE("Poisson 1D solver, Neumann boundary conditions",
          "[poisson1-fdm-neumann][ex3-1]") {

    std::cout << "--- [poisson1-fdm-neumann] --- " << std::endl;
    std::cout << "N norm_first norm_second" << std::endl;
    
    for (size_t n_cells: {
        10, 20, 50, 100, 200, 500, 1000,
        2000, 4000, 8000, 16000, 32000, 64000
    }) {
        Problem problem1(n_cells, BoundaryCondition::SECOND_1);
        Problem problem2(n_cells, BoundaryCondition::SECOND_2);

        double norm1 = problem1.solve();
        double norm2 = problem2.solve();

        std::cout << n_cells << " "
                  << norm1 << " "
                  << norm2 << std::endl;
    }
}

// Task 3. Poisson 2D solver
namespace {

class Problem2D : public PoissonProblemBase {
public:
    // u(x,y) = sin(10*(x^2 + y^2))
    double exact_solution(Point p) const override {
        double r2 = p.x * p.x + p.y * p.y;
        return sin(10 * r2);
    }

    // -d^2u/dx^2 - d^2u/dy^2
    double rhs(Point p) const {
        double r2 = p.x * p.x + p.y * p.y;
        return 400 * r2 * sin(10 * r2) - 40 * cos(10 * r2);
    }

    Problem2D(size_t nx, size_t ny)
        : nx_(nx), ny_(ny), grid_(0, 1, 0, 1, nx, ny) {}

private:
    size_t nx_;
    size_t ny_;
    const RegularGrid2D grid_;

    const IGrid& grid() const override {
        return grid_;
    }

    bool is_boundary(size_t i, size_t j) const {
        return i == 0 || i == nx_ || j == 0 || j == ny_;
    }

    CsrMatrix approximate_lhs() const override {
        double hx = 1.0 / static_cast<double>(nx_);
        double hy = 1.0 / static_cast<double>(ny_);

        LodMatrix mat(grid_.n_points());

        double diag = 2.0 / (hx * hx) + 2.0 / (hy * hy);
        double nondiag_x = -1.0 / (hx * hx);
        double nondiag_y = -1.0 / (hy * hy);

        for (size_t j = 0; j <= ny_; ++j) {
            for (size_t i = 0; i <= nx_; ++i) {
                size_t k = grid_.to_linear_point_index({i, j});

                if (is_boundary(i, j)) {
                    // bc
                    mat.add_value(k, k, 1);
                } else {
                    // internal, formula (1.30)
                    size_t left = grid_.to_linear_point_index({i - 1, j});
                    size_t right = grid_.to_linear_point_index({i + 1, j});
                    size_t bottom = grid_.to_linear_point_index({i, j - 1});
                    size_t top = grid_.to_linear_point_index({i, j + 1});

                    mat.add_value(k, k, diag);
                    mat.add_value(k, left, nondiag_x);
                    mat.add_value(k, right, nondiag_x);
                    mat.add_value(k, bottom, nondiag_y);
                    mat.add_value(k, top, nondiag_y);
                }
            }
        }

        return mat.to_csr();
    }

    std::vector<double> approximate_rhs() const override {
        std::vector<double> ret(grid_.n_points());

        for (size_t j = 0; j <= ny_; ++j) {
            for (size_t i = 0; i <= nx_; ++i) {
                size_t k = grid_.to_linear_point_index({i, j});

                if (is_boundary(i, j)) {
                    ret[k] = exact_solution(grid_.point(k));
                } else {
                    ret[k] = rhs(grid_.point(k));
                }
            }
        }

        return ret;
    }

    double compute_norm2() const override {
        double hx = 1.0 / static_cast<double>(nx_);
        double hy = 1.0 / static_cast<double>(ny_);

        // weights
        std::vector<double> w(grid_.n_points(), hx * hy);

        for (size_t j = 0; j <= ny_; ++j) {
            for (size_t i = 0; i <= nx_; ++i) {
                size_t k = grid_.to_linear_point_index({i, j});

                if (i == 0 || i == nx_) {
                    w[k] /= 2;
                }

                if (j == 0 || j == ny_) {
                    w[k] /= 2;
                }
            }
        }

        return weighted_norm2(w, 1.0);
    }
};

} // namespace

// Task 3. Poisson 2D test
TEST_CASE("Poisson 2D solver, Finite Difference Method",
          "[poisson2-fdm][ex3-1]") {

    std::cout << std::endl
              << "--- [poisson2-fdm] --- "
              << std::endl;

    std::cout << "N norm" << std::endl;

    for (size_t n: {
        10, 20, 50, 100, 200, 400, 800, 1000
    }) {
        Problem2D problem(n, n);

        double n2 = problem.solve();

        if (n <= 100) {
            problem.save_vtk(
                std::format("poisson2_fdm_n={}.vtk", n)
            );
        }

        std::cout << n << " "
                  << n * n << " "
                  << n2 << std::endl;
    }
}
