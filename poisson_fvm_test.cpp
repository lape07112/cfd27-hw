#include "cfd/fvm/fvm_dfdn.hpp"
#include "cfd/fvm/fvm_extended_collocations.hpp"
#include "cfd/fvm/fvm_gradient.hpp"
#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/unstructured_grid2d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/csrmat.hpp"
#include "cfd/mat/lodmat.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd27_test.hpp"
#include "utils/filesystem.hpp"
#include <cfd/grid/regular_grid2d.hpp>

using namespace cfd;

namespace {

class BaseProblem {
public:
    virtual ~BaseProblem() = default;
    virtual double exact_solution(Point p) const = 0;
    virtual double f(Point p) const = 0;

    const std::vector<double>& u() const {
        return u_;
    }

    // returns norm2(u - u_exact)
    double solve() {
        // 1. build SLAE
        CsrMatrix mat = approximate_lhs();
        std::vector<double> rhs = approximate_rhs();

        // 2. solve SLAE
        AmgcMatrixSolver solver; // iterative SLAE solver
        solver.set_matrix(mat);
        u_ = std::vector<double>(grid_->n_cells(), 0.0); // initial approximation for iterative solver
        solver.solve(rhs, u_);

        // 3. compute norm2
        return compute_norm2();
    }

    // saves numerical and exact solution into the vtk format
    void save_vtk(const std::string& filename) const {
        // save grid
        grid_->save_vtk(filename);

        // save numerical solution
        VtkUtils::add_cell_data(u_, "numerical", filename, grid_->n_cells());

        // save exact solution
        std::vector<double> exact(grid_->n_cells());
        for (size_t i = 0; i < grid_->n_cells(); ++i) {
            exact[i] = exact_solution(grid_->cell_center(i));
        }
        VtkUtils::add_cell_data(exact, "exact", filename);
    }

    std::shared_ptr<const IGrid> grid() const {
        return grid_;
    }

protected:
    BaseProblem(std::shared_ptr<IGrid> grid) : grid_(grid) {};

    std::shared_ptr<IGrid> grid_;
    std::vector<double> u_;

    virtual CsrMatrix approximate_lhs() const {
        LodMatrix mat(grid_->n_cells());

        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            for (size_t iface: grid_->tab_cell_face(icell)) {
                auto [cell_left, cell_right] = grid_->tab_face_cell(iface);
                size_t jcell = (cell_left == icell) ? cell_right : cell_left;

                if (jcell != INVALID_INDEX) {
                    // icell and jcell exist => internal face
                    Point xi = grid_->cell_center(icell);
                    Point xj = grid_->cell_center(jcell);
                    double h = vector_abs(xj - xi);
                    double coef = grid_->face_area(iface) / h;
                    mat.add_value(icell, icell, coef);
                    mat.add_value(icell, jcell, -coef);
                } else {
                    // jcell doesn't exist => boundary face
                    Point gs = grid_->face_center(iface);
                    Point xi = grid_->cell_center(icell);
                    double h = vector_abs(gs - xi);
                    double coef = grid_->face_area(iface) / h;
                    mat.add_value(icell, icell, coef);
                }
            }
        }

        return mat.to_csr();
    }

    virtual std::vector<double> approximate_rhs() const {
        std::vector<double> rhs(grid_->n_cells(), 0.0);
        // internal
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            double value = f(grid_->cell_center(icell));
            double volume = grid_->cell_volume(icell);
            rhs[icell] = value * volume;
        }
        // boundary
        for (size_t iface: grid_->boundary_faces()) {
            size_t icell = grid_->boundary_face_info(iface).icell;
            Point gs = grid_->face_center(iface);
            Point xi = grid_->cell_center(icell);
            double h = vector_abs(gs - xi);
            double coef = grid_->face_area(iface) / h;
            rhs[icell] += exact_solution(gs) * coef;
        }
        return rhs;
    }

    double compute_norm2() const {
        double norm2 = 0;
        double full_area = 0;
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            double diff = u_[icell] - exact_solution(grid_->cell_center(icell));
            norm2 += grid_->cell_volume(icell) * diff * diff;
            full_area += grid_->cell_volume(icell);
        }
        return std::sqrt(norm2 / full_area);
    }
};

/////////////////////////////////////////////////
// 1D Worker
/////////////////////////////////////////////////
class Problem1D : public BaseProblem {
public:
    Problem1D(std::shared_ptr<IGrid1D> grid) : BaseProblem(grid) {}

    // u(x) = sin(10*x^2)
    double exact_solution(Point p) const override {
        double x = p.x;
        return sin(10 * x * x);
    }

    // -d^2 u(x)/d x^2
    double f(Point p) const override {
        double x = p.x;
        return 400 * x * x * sin(10 * x * x) - 20 * cos(10 * x * x);
    }
};

/////////////////////////////////////////////////
// 2D Worker
/////////////////////////////////////////////////
class Problem2D : public BaseProblem {
public:
    Problem2D(std::shared_ptr<IGrid2D> grid) : BaseProblem(grid) {}

    // u(x) = sin(10*x^2) * sin(10*y^2)
    double exact_solution(Point p) const override {
        double x = p.x;
        double y = p.y;
        return sin(10 * x * x) * sin(10 * y * y);
    }

    // -(d^2 u/d x^2 + d^2 u/d y^2)
    double f(Point p) const override {
        double x = p.x;
        double y = p.y;
        double fx = 400 * x * x * sin(10 * x * x) - 20 * cos(10 * x * x);
        double fy = 400 * y * y * sin(10 * y * y) - 20 * cos(10 * y * y);
        return fx * sin(10 * y * y) + sin(10 * x * x) * fy;
    }
};

/////////////////////////////////////////////////
// 2D Worker - face-based assembly
/////////////////////////////////////////////////

class Problem2DFaceAssembly : public Problem2D {
public:
    Problem2DFaceAssembly(std::shared_ptr<IGrid2D> grid) : Problem2D(grid) {}

protected:
    CsrMatrix approximate_lhs() const override {
        LodMatrix mat(grid_->n_cells());

        // internal
        for (size_t iface: grid_->internal_faces()) {
            auto [icell, jcell] = grid_->tab_face_cell(iface);
            Point xi = grid_->cell_center(icell);
            Point xj = grid_->cell_center(jcell);
            double h = vector_abs(xj - xi);
            double coef = grid_->face_area(iface) / h;
            mat.add_value(icell, icell, coef);
            mat.add_value(jcell, jcell, coef);
            mat.add_value(icell, jcell, -coef);
            mat.add_value(jcell, icell, -coef);
        }

        // boundary
        for (size_t iface: grid_->boundary_faces()) {
            size_t icell = grid_->boundary_face_info(iface).icell;
            Point gs = grid_->face_center(iface);
            Point xi = grid_->cell_center(icell);
            double h = vector_abs(gs - xi);
            double coef = grid_->face_area(iface) / h;
            mat.add_value(icell, icell, coef);
        }

        return mat.to_csr();
    }

    std::vector<double> approximate_rhs() const override {
        std::vector<double> rhs(grid_->n_cells(), 0.0);

        // boundary
        for (size_t iface: grid_->boundary_faces()) {
            size_t icell = grid_->boundary_face_info(iface).icell;
            Point gs = grid_->face_center(iface);
            Point xi = grid_->cell_center(icell);
            double h = vector_abs(gs - xi);
            double coef = grid_->face_area(iface) / h;
            rhs[icell] += exact_solution(gs) * coef;
        }

        // rhs
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            rhs[icell] += grid_->cell_volume(icell) * f(grid_->cell_center(icell));
        }

        return rhs;
    }
};

/////////////////////////////////////////////////
// 2D Worker - Neumann
/////////////////////////////////////////////////

class Problem2DNeumann : public Problem2D {
public:
    Problem2DNeumann(std::shared_ptr<IGrid2D> grid, bool fix_first_cell)
        : Problem2D(grid),
          fix_first_cell_(fix_first_cell) {}

    double solve_with_initial_value(double u0) {
        CsrMatrix mat = approximate_lhs();
        std::vector<double> rhs = approximate_rhs();

        AmgcMatrixSolver solver;
        solver.set_matrix(mat);
        u_ = std::vector<double>(grid_->n_cells(), u0);
        solver.solve(rhs, u_);

        return compute_norm2();
    }

protected:
    double q_face(size_t iface) const {
        Point p = grid_->face_center(iface);
        double x = p.x;
        double y = p.y;
        double fx = 20 * x * cos(10 * x * x) * sin(10 * y * y);
        double fy = 20 * y * sin(10 * x * x) * cos(10 * y * y);
        if (p.y < 1e-6) {
            return fy; // bottom: n = (0, -1)
        } else if (p.x > 1 - 1e-6) {
            return -fx; // right: n = (1, 0)
        } else if (p.y > 1 - 1e-6) {
            return -fy; // top: n = (0, 1)
        } else {
            return fx; // left: n = (-1, 0)
        }
    }

    CsrMatrix approximate_lhs() const override {
        LodMatrix mat(grid_->n_cells());

        for (size_t iface: grid_->internal_faces()) {
            auto [icell, jcell] = grid_->tab_face_cell(iface);
            Point xi = grid_->cell_center(icell);
            Point xj = grid_->cell_center(jcell);
            double h = vector_abs(xj - xi);
            double coef = grid_->face_area(iface) / h;
            mat.add_value(icell, icell, coef);
            mat.add_value(jcell, jcell, coef);
            mat.add_value(icell, jcell, -coef);
            mat.add_value(jcell, icell, -coef);
        }

        if (fix_first_cell_) {
            mat.set_unit_row(0);
        }

        return mat.to_csr();
    }

    std::vector<double> approximate_rhs() const override {
        std::vector<double> rhs(grid_->n_cells(), 0.0);

        // boundary
        for (size_t iface: grid_->boundary_faces()) {
            size_t icell = grid_->boundary_face_info(iface).icell;
            rhs[icell] -= q_face(iface) * grid_->face_area(iface);
        }

        // rhs
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            rhs[icell] += grid_->cell_volume(icell) * f(grid_->cell_center(icell));
        }

        // in the first cell
        if (fix_first_cell_) {
            rhs[0] = exact_solution(grid_->cell_center(0));
        }

        return rhs;
    }

private:
    bool fix_first_cell_;
};

} // namespace

TEST_CASE("Poisson 1D solver, Finite Volume Method", "[poisson1-fvm]") {
    std::cout << std::endl << "--- [poisson1-fvm] --- " << std::endl;

    // precalculated norm2 results for some n_cells values
    // used for CHECK procedures
    std::map<size_t, double> norm2_for_compare{
        {10, 0.106539},
        {100, 0.00101714},
        {1000, 1.01641e-05},
    };

    // loop over n_cells value
    for (size_t n_cells: {10, 20, 50, 100, 200, 500, 1000}) {
        // build test solver
        auto grid = std::make_shared<Grid1D>(0, 1, n_cells);
        Problem1D worker(grid);

        // solve and find norm2
        double n2 = worker.solve();

        // save into poisson1_ncells={n_cells}.vtk
        worker.save_vtk("poisson1_fvm_n=" + std::to_string(n_cells) + ".vtk");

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

TEST_CASE("Poisson 2D solver, Finite Volume Method, structured grid", "[poisson2-fvm-struct]") {
    std::cout << std::endl << "--- [poisson2-fvm-struct] --- " << std::endl;

    // precalculated norm2 results for some n values (n x n cells)
    // used for CHECK procedures
    std::map<size_t, double> norm2_for_compare{
        {10, 0.067584}, {20, 0.0173648}, {40, 0.00435839}, {80, 0.00109041}, {160, 0.00027265}, {320, 6.81648e-05},
    };

    std::cout << "N_CELLS NORM2_CELLS NORM2_FACES" << std::endl;

    // loop over linear grid partition n (grid has n x n cells)
    for (size_t n: {10, 20, 40, 80, 160, 320}) {
        // build test solver on the [0, 1] x [0, 1] domain
        auto grid = std::make_shared<RegularGrid2D>(0, 1, 0, 1, n, n);

        Problem2D worker_cells(grid);
        double n2_cells = worker_cells.solve();
        worker_cells.save_vtk("poisson2_fvm_cells_n=" + std::to_string(n) + ".vtk");

        Problem2DFaceAssembly worker_faces(grid);
        double n2_faces = worker_faces.solve();
        worker_faces.save_vtk("poisson2_fvm_faces_n=" + std::to_string(n) + ".vtk");

        // print (N, NORM2_CELLS, NORM2_FACES) table entry
        std::cout << n << "     " << n2_cells << "     " << n2_faces << std::endl;

        // CHECK1
        auto found_cells = norm2_for_compare.find(n);
        if (found_cells != norm2_for_compare.end()) {
            CHECK(n2_cells == Approx(found_cells->second).margin(1e-6));
        }

        // CHECK2
        auto found_faces = norm2_for_compare.find(n);
        if (found_faces != norm2_for_compare.end()) {
            CHECK(n2_faces == Approx(found_faces->second).margin(1e-6));
        }

        // CHECK3 решения cells и faces совпадают покомпонентно
        const std::vector<double>& u_cells = worker_cells.u();
        const std::vector<double>& u_faces = worker_faces.u();

        REQUIRE(u_cells.size() == u_faces.size());

        double max_u_diff = 0;
        for (size_t i = 0; i < u_cells.size(); ++i) {
            max_u_diff = std::max(max_u_diff, std::abs(u_cells[i] - u_faces[i]));
        }
        
        std::cout << "n=" << n << " max_u_diff=" << max_u_diff << std::endl;

        CHECK(max_u_diff < 1e-10);
    }
}

TEST_CASE("Poisson 2D solver, Finite Volume Method, tetragrid", "[poisson2-fvm-tetra]") {
    std::cout << std::endl << "--- [poisson2-fvm-tetra] --- " << std::endl;

    // precalculated norm2 results for some N_cells values
    // used for CHECK procedures
    std::map<size_t, double> norm2_for_compare{
        {101, 0.158813}, {379, 0.0550465}, {1578, 0.02657}, {6232, 0.0155505}, {25540, 0.010018}, {101192, 0.00492071},
    };

    std::cout << "N_CELLS  NORM2" << std::endl;

    // loop over N_cells values matching tetragrid_{N}.vtk files
    for (std::string N: {"100", "400", "1600", "6400", "25600", "102400"}) {
        // read skewed grid from test_data/tetragrid_{N}.vtk
        std::string filename = test_directory_file("tetragrid_" + N + ".vtk");
        auto grid = std::make_shared<UnstructuredGrid2D>(UnstructuredGrid2D::vtk_read(filename));

        Problem2D worker(grid);
        double n2 = worker.solve();
        worker.save_vtk("poisson2_fvm_tetra_N=" + N + ".vtk");

        std::cout << grid->n_cells() << "     " << n2 << std::endl;

        auto found = norm2_for_compare.find(grid->n_cells());
        if (found != norm2_for_compare.end()) {
            CHECK(n2 == Approx(found->second).margin(1e-6));
        }
    }
}

TEST_CASE("Poisson 2D solver, Finite Volume Method, pebigrid", "[poisson2-fvm-pebi]") {
    std::cout << std::endl << "--- [poisson2-fvm-pebi] --- " << std::endl;

    std::map<size_t, double> norm2_for_compare{
        {107, 0.170904},    {420, 0.0390254},    {1571, 0.0130223},
        {6307, 0.00497609}, {24417, 0.00219645}, {96957, 0.0010866},
    };

    std::cout << "N_CELLS  NORM2" << std::endl;

    // loop over N_cells values matching pebigrid_{N}.vtk files
    for (std::string N: {"100", "400", "1600", "6400", "25600", "102400"}) {
        // read pebi grid from test_data/pebigrid_{N}.vtk
        std::string filename = test_directory_file("pebigrid_" + N + ".vtk");
        auto grid = std::make_shared<UnstructuredGrid2D>(UnstructuredGrid2D::vtk_read(filename));

        Problem2D worker(grid);
        double n2 = worker.solve();
        worker.save_vtk("poisson2_fvm_pebi_N=" + N + ".vtk");

        std::cout << grid->n_cells() << "     " << n2 << std::endl;

        auto found = norm2_for_compare.find(grid->n_cells());
        if (found != norm2_for_compare.end()) {
            CHECK(n2 == Approx(found->second).margin(1e-6));
        }
    }
}

TEST_CASE("Poisson 2D solver, Neumann, const", "[poisson2-fvm-neumann-const]") {
    std::cout << std::endl << "--- [poisson2-fvm-neumann-const] --- " << std::endl;

    std::cout << "N_CELLS  NORM2" << std::endl;

    for (size_t n: {10, 20, 40, 80}) {
        auto grid = std::make_shared<RegularGrid2D>(0, 1, 0, 1, n, n);

        // для разных начальных приближений
        Problem2DNeumann worker_a(grid, /*fix_first_cell=*/false);
        Problem2DNeumann worker_b(grid, /*fix_first_cell=*/false);

        double n2_a = worker_a.solve_with_initial_value(0.0);
        double n2_b = worker_b.solve_with_initial_value(100.0);

        const std::vector<double>& ua = worker_a.u();
        const std::vector<double>& ub = worker_b.u();

        REQUIRE(ua.size() == ub.size());

        double diff_0 = ua[0] - ub[0];
        double max_deviation = 0;
        for (size_t i = 0; i < ua.size(); ++i) {
            max_deviation = std::max(max_deviation, std::abs((ua[i] - ub[i]) - diff_0));
        }

        std::cout << "n=" << n << "  n2_a=" << n2_a << "  n2_b=" << n2_b << "  diff=" << diff_0
                  << "  max_dev=" << max_deviation << std::endl;

        // все разности равны одной константе
        CHECK(max_deviation < 1e-8);

        CHECK(n2_a != Approx(n2_b).margin(1e-8));
    }
}

TEST_CASE("Poisson 2D solver, Neumann with fixed point", "[poisson2-fvm-neumann-fixed]") {
    std::cout << std::endl << "--- [poisson2-fvm-neumann-fixed] --- " << std::endl;

    std::cout << "N_CELLS  NORM2" << std::endl;

    auto u_exact = [](Point p) { return sin(10 * p.x * p.x) * sin(10 * p.y * p.y); };

    for (size_t n: {10, 20, 40, 80, 160, 320}) {
        auto grid = std::make_shared<RegularGrid2D>(0, 1, 0, 1, n, n);

        // с фиксацией первой ячейки
        Problem2DNeumann worker_a(grid, /*fix_first_cell=*/true);
        Problem2DNeumann worker_b(grid, /*fix_first_cell=*/true);

        double n2_a = worker_a.solve_with_initial_value(0.0);
        worker_b.solve_with_initial_value(10.0);

        const std::vector<double>& ua = worker_a.u();
        const std::vector<double>& ub = worker_b.u();

        REQUIRE(ua.size() == ub.size());

        // первая ячейка зафиксирована
        double fix_err = std::abs(ua[0] - u_exact(grid->cell_center(0)));

        // решение не зависит от начального приближения
        double max_diff = 0;
        for (size_t i = 0; i < ua.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(ua[i] - ub[i]));
        }

        std::cout << grid->n_cells() << "  " << n2_a << std::endl;
        
        worker_a.save_vtk("poisson2_fvm_neumann_fixed_N=" + std::to_string(n) + ".vtk");

        // CHECK(n2_a < 1e-8);
        CHECK(fix_err < 1e-6);
        CHECK(max_diff < 1e-6);
    }
}
