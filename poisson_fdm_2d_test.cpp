#include "cfd/grid/regular_grid2d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/csrmat.hpp"
#include "cfd/mat/lodmat.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd27_test.hpp"

using namespace cfd;

namespace {

class Problem2D {
public:
    Problem2D(size_t n)
        : grid_(0, 1, 0, 1, n, n)
    {}

    double exact_solution(Point p) const {
        double x = p.x;
        double y = p.y;

        return sin(10 * x * x) * sin(10 * y * y);
    }

    double rhs(Point p) const {
        double x = p.x;
        double y = p.y;

        double sx = sin(10 * x * x);
        double sy = sin(10 * y * y);

        double cx = cos(10 * x * x);
        double cy = cos(10 * y * y);

        double uxx =
            (20 * cx - 400 * x * x * sx) * sy;

        double uyy =
            sx * (20 * cy - 400 * y * y * sy);

        return -(uxx + uyy);
    }

    double solve() {
        CsrMatrix mat = approximate_lhs();
        std::vector<double> rhs_vector = approximate_rhs();

        AmgcMatrixSolver solver;
        solver.set_matrix(mat);
        solver.solve(rhs_vector, u_);

        return compute_norm2();
    }

    void save_vtk(const std::string& filename) {
        grid_.save_vtk(filename);

        VtkUtils::add_point_data(
            u_,
            "numerical",
            filename
        );

        std::vector<double> exact(grid_.n_points());

        for (size_t i = 0; i < grid_.n_points(); ++i) {
            exact[i] = exact_solution(grid_.point(i));
        }

        VtkUtils::add_point_data(
            exact,
            "exact",
            filename
        );
    }

private:
    const RegularGrid2D grid_;
    std::vector<double> u_;

    CsrMatrix approximate_lhs() const {
        double hx = grid_.Lx() / static_cast<double>(grid_.nx());
        double hy = grid_.Ly() / static_cast<double>(grid_.ny());

        LodMatrix mat(grid_.n_points());

        double diag =
            2.0 / hx / hx
            + 2.0 / hy / hy;

        double x_neighbour =
            -1.0 / hx / hx;

        double y_neighbour =
            -1.0 / hy / hy;

        for (size_t j = 0; j < grid_.ny() + 1; ++j) {
            for (size_t i = 0; i < grid_.nx() + 1; ++i) {

                size_t center =
                    grid_.to_linear_point_index({i, j});

                bool boundary =
                    i == 0
                    || i == grid_.nx()
                    || j == 0
                    || j == grid_.ny();

                if (boundary) {
                    mat.add_value(center, center, 1.0);
                    continue;
                }

                size_t left =
                    grid_.to_linear_point_index({i - 1, j});

                size_t right =
                    grid_.to_linear_point_index({i + 1, j});

                size_t bottom =
                    grid_.to_linear_point_index({i, j - 1});

                size_t top =
                    grid_.to_linear_point_index({i, j + 1});

                mat.add_value(center, center, diag);

                mat.add_value(center, left, x_neighbour);
                mat.add_value(center, right, x_neighbour);

                mat.add_value(center, bottom, y_neighbour);
                mat.add_value(center, top, y_neighbour);
            }
        }

        return mat.to_csr();
    }

    std::vector<double> approximate_rhs() const {
        std::vector<double> ret(grid_.n_points());

        for (size_t j = 1; j < grid_.ny(); ++j) {
            for (size_t i = 1; i < grid_.nx(); ++i) {

                size_t index =
                    grid_.to_linear_point_index({i, j});

                ret[index] = rhs(grid_.point(index));
            }
        }

        for (size_t i = 0; i < grid_.nx() + 1; ++i) {
            size_t bottom =
                grid_.to_linear_point_index({i, 0});

            size_t top =
                grid_.to_linear_point_index({i, grid_.ny()});

            ret[bottom] =
                exact_solution(grid_.point(bottom));

            ret[top] =
                exact_solution(grid_.point(top));
        }

        for (size_t j = 0; j < grid_.ny() + 1; ++j) {
            size_t left =
                grid_.to_linear_point_index({0, j});

            size_t right =
                grid_.to_linear_point_index({grid_.nx(), j});

            ret[left] =
                exact_solution(grid_.point(left));

            ret[right] =
                exact_solution(grid_.point(right));
        }

        return ret;
    }

    double compute_norm2() const {
        double hx = grid_.Lx() / static_cast<double>(grid_.nx());
        double hy = grid_.Ly() / static_cast<double>(grid_.ny());

        double sum = 0.0;

        for (size_t j = 0; j < grid_.ny() + 1; ++j) {
            for (size_t i = 0; i < grid_.nx() + 1; ++i) {

                size_t index =
                    grid_.to_linear_point_index({i, j});

                double diff =
                    u_[index]
                    - exact_solution(grid_.point(index));

                double weight = hx * hy;

                if (i == 0 || i == grid_.nx()) {
                    weight *= 0.5;
                }

                if (j == 0 || j == grid_.ny()) {
                    weight *= 0.5;
                }

                sum += weight * diff * diff;
            }
        }

        return std::sqrt(sum);
    }
};

} // namespace

TEST_CASE(
    "Poisson 2D solver, Finite Difference Method",
    "[poisson2-fdm]"
) {
    std::cout
        << std::endl
        << "--- [poisson2-fdm] --- "
        << std::endl;

    std::map<size_t, double> norm2_for_compare{
        {8, 0.175576},
        {16, 0.0381212},
        {32, 0.00912646},
    };
    
    for (size_t n : {4, 8, 16, 32, 64}) {
        Problem2D problem(n);

        double n2 = problem.solve();

        problem.save_vtk(
            std::format(
                "poisson2_fdm_n={}.vtk",
                n
            )
        );

        std::cout << n << " " << n2 << std::endl;

        auto found = norm2_for_compare.find(n);
        if (found != norm2_for_compare.end()) {
        CHECK(n2 == Approx(found->second).margin(1e-6));
        }
    }
}