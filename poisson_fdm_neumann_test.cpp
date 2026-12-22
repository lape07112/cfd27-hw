#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/csrmat.hpp"
#include "cfd/mat/lodmat.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd27_test.hpp"

using namespace cfd;

///////////////////////////////////////////////////////////////////////////////
// Poisson 1D solver with Neumann boundary condition
///////////////////////////////////////////////////////////////////////////////

namespace {

enum class NeumannOrder {
    First,
    Second
};

class Problem {
public:
    // u(x) = sin(10*x^2)
    double exact_solution(Point p) const {
        double x = p.x;
        return sin(10 * x * x);
    }

    // du/dx
    double exact_solution_derivative(Point p) const {
        double x = p.x;
        return 20 * x * cos(10 * x * x);
    }

    // -d^2 u(x) / dx^2
    double rhs(Point p) const {
        double x = p.x;
        return 400 * x * x * sin(10 * x * x)
             - 20 * cos(10 * x * x);
    }

    Problem(size_t n_cells, NeumannOrder order)
        : grid_(0, 1, n_cells)
        , order_(order)
    {}

    // returns norm2(u - u_exact)
    double solve() {
        // 1. build SLAE
        CsrMatrix mat = approximate_lhs();
        std::vector<double> rhs = approximate_rhs();

        // 2. solve SLAE
        AmgcMatrixSolver solver;
        solver.set_matrix(mat);
        solver.solve(rhs, u_);

        // 3. compute norm2
        return compute_norm2();
    }

    // saves numerical and exact solution into the vtk format
    void save_vtk(const std::string& filename) {
        // save grid
        grid_.save_vtk(filename);

        // save numerical solution
        VtkUtils::add_point_data(u_, "numerical", filename);

        // save exact solution
        std::vector<double> exact(grid_.n_points());

        for (size_t i = 0; i < grid_.n_points(); ++i) {
            exact[i] = exact_solution(grid_.point(i));
        }

        VtkUtils::add_point_data(exact, "exact", filename);
    }

private:
    const Grid1D grid_;
    const NeumannOrder order_;
    std::vector<double> u_;

    CsrMatrix approximate_lhs() const {
        // constant h = x[1] - x[0]
        double h = grid_.point(1).x - grid_.point(0).x;

        // fill using 'easy-to-construct' sparse matrix format
        LodMatrix mat(grid_.n_points());

        // internal points
        double diag = 2.0 / h / h;
        double nondiag = -1.0 / h / h;

        for (size_t i = 1; i < grid_.n_points() - 1; ++i) {
            mat.add_value(i, i - 1, nondiag);
            mat.add_value(i, i + 1, nondiag);
            mat.add_value(i, i, diag);
        }

        // left Neumann boundary condition
        if (order_ == NeumannOrder::First) {
            // Formula (1.21):
            //
            // A_00 = 1/h
            // A_01 = -1/h
            //
            mat.add_value(0, 0, 1.0 / h);
            mat.add_value(0, 1, -1.0 / h);
        }
        else {
            // Formula (1.23):
            //
            // A_00 = 1/h^2
            // A_01 = -1/h^2
            //
            mat.add_value(0, 0, 1.0 / h / h);
            mat.add_value(0, 1, -1.0 / h / h);
        }

        // right Dirichlet boundary condition
        mat.add_value(
            grid_.n_points() - 1,
            grid_.n_points() - 1,
            1
        );

        // return 'easy-to-use' sparse matrix format
        return mat.to_csr();
    }

    std::vector<double> approximate_rhs() const {
        std::vector<double> ret(grid_.n_points());

        // internal points
        for (size_t i = 1; i < grid_.n_points() - 1; ++i) {
            ret[i] = rhs(grid_.point(i));
        }

        // Neumann boundary condition on the left
        //
        // q_a = -du/dn
        //
        // At x = 0 the outward normal points in the negative x direction,
        // therefore q_a = du/dx at x = 0.
        double qa = exact_solution_derivative(grid_.point(0));

        if (order_ == NeumannOrder::First) {
            // Formula (1.21):
            //
            // A_00*u_0 + A_01*u_1 = -q_a
            //
            ret[0] = -qa;
        }
        else {
            // Formula (1.23):
            //
            // A_00*u_0 + A_01*u_1 =
            // -q_a/h + f_0/2
            //
            double h = grid_.point(1).x - grid_.point(0).x;

            ret[0] = -qa / h + rhs(grid_.point(0)) / 2.0;
        }

        // right Dirichlet boundary condition
        ret[grid_.n_points() - 1] =
            exact_solution(grid_.point(grid_.n_points() - 1));

        return ret;
    }

    double compute_norm2() const {
        // weights
        double h = grid_.point(1).x - grid_.point(0).x;

        std::vector<double> w(grid_.n_points(), h);

        w[0] = h / 2;
        w[grid_.n_points() - 1] = h / 2;

        // sum
        double sum = 0;

        for (size_t i = 0; i < grid_.n_points(); ++i) {
            double diff =
                u_[i] - exact_solution(grid_.point(i));

            sum += w[i] * diff * diff;
        }

        double len =
            grid_.point(grid_.n_points() - 1).x
            - grid_.point(0).x;

        return std::sqrt(sum / len);
    }
};

} // namespace

///////////////////////////////////////////////////////////////////////////////
// First-order Neumann approximation: formula (1.21)
///////////////////////////////////////////////////////////////////////////////

TEST_CASE(
    "Poisson 1D solver, Neumann BC, first order",
    "[poisson1-fdm-neumann-first]"
) {
    std::cout
        << std::endl
        << "--- [poisson1-fdm-neumann-first] --- "
        << std::endl;

    std::map<size_t, double> norm2_for_compare{
    {10, 0.757130},
    {100, 0.0592135},
    {1000, 0.00578809},
    };

    for (size_t n_cells :
         {10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000}) {

        Problem problem(n_cells, NeumannOrder::First);

        double n2 = problem.solve();

        problem.save_vtk(
            std::format(
                "poisson1_fdm_neumann_first_n={}.vtk",
                n_cells
            )
        );

        std::cout << n_cells << " " << n2 << std::endl;

        auto found = norm2_for_compare.find(n_cells);
        if (found != norm2_for_compare.end()) {
        CHECK(n2 == Approx(found->second).margin(1e-6));
        }
    }
}

///////////////////////////////////////////////////////////////////////////////
// Second-order Neumann approximation: formula (1.23)
///////////////////////////////////////////////////////////////////////////////

TEST_CASE(
    "Poisson 1D solver, Neumann BC, second order",
    "[poisson1-fdm-neumann-second]"
) {
    std::cout
        << std::endl
        << "--- [poisson1-fdm-neumann-second] --- "
        << std::endl;

    std::map<size_t, double> norm2_for_compare{
    {10, 0.231433},
    {100, 0.00206905},
    {1000, 2.06647e-05},
    };

    for (size_t n_cells :
         {10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000}) {

        Problem problem(n_cells, NeumannOrder::Second);

        double n2 = problem.solve();

        problem.save_vtk(
            std::format(
                "poisson1_fdm_neumann_second_n={}.vtk",
                n_cells
            )
        );

        std::cout << n_cells << " " << n2 << std::endl;
        
        auto found = norm2_for_compare.find(n_cells);
        if (found != norm2_for_compare.end()) {
        CHECK(n2 == Approx(found->second).margin(1e-6));
        }
    }
}