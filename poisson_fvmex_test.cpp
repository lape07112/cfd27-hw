#include "cfd/debug/printer.hpp"
#include "cfd/fvm/fvm_extended_collocations.hpp"
#include "cfd/fvm/fvm_gradient.hpp"
#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/regular_grid2d.hpp"
#include "cfd/grid/unstructured_grid2d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/csrmat.hpp"
#include "cfd/mat/lodmat.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd27_test.hpp"
#include "utils/filesystem.hpp"

#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace cfd;

namespace {

enum class GradientMethod {
    Gauss,
    LeastSquares
};
enum class SkewMethod {
    Rotation,
    Projection,       // проекция
    InverseProjection // обратная проекция
};

class IProblem {
public:
    virtual ~IProblem() = default;
    virtual double exact_solution(Point p) const = 0;
    virtual double f(Point p) const = 0;

    virtual double solve() {
        CsrMatrix mat = approximate_lhs();
        std::vector<double> rhs = approximate_rhs();

        AmgcMatrixSolver solver;
        solver.set_matrix(mat);
        solver.solve(rhs, u_);
        return compute_norm2();
    }

    void save_vtk(const std::string& filename) const {
        grid_->save_vtk(filename);
        VtkUtils::add_cell_data(u_, "numerical", filename, grid_->n_cells());
        std::vector<double> exact(grid_->n_cells());
        for (size_t i = 0; i < grid_->n_cells(); ++i)
            exact[i] = exact_solution(grid_->cell_center(i));
        VtkUtils::add_cell_data(exact, "exact", filename);
    }

    std::shared_ptr<const IGrid> grid() const {
        return grid_;
    }

protected:
    IProblem(std::shared_ptr<IGrid> grid) : grid_(grid), ecol_(*grid), u_(ecol_.size(), 0.0) {}

    std::shared_ptr<IGrid> grid_;
    const FvmExtendedCollocations ecol_;
    std::vector<double> u_;

    virtual CsrMatrix approximate_lhs() const {
        LodMatrix mat(ecol_.size());
        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            auto [icolloc, jcolloc] = ecol_.tab_face_colloc(iface);
            double h = vector_abs(ecol_.points[jcolloc] - ecol_.points[icolloc]);
            if (h < 1e-14)
                continue;
            double v = grid_->face_area(iface) / h;
            mat.add_value(icolloc, icolloc, v);
            mat.add_value(jcolloc, jcolloc, v);
            mat.add_value(icolloc, jcolloc, -v);
            mat.add_value(jcolloc, icolloc, -v);
        }
        for (size_t icolloc: ecol_.face_collocations)
            mat.set_unit_row(icolloc);
        return mat.to_csr();
    }

    virtual std::vector<double> approximate_rhs() const {
        std::vector<double> rhs(ecol_.size(), 0.0);     // сначала 0
        for (size_t icolloc: ecol_.cell_collocations) { // проход по внутренним ячейкам
            size_t icell = ecol_.cell_index(icolloc);
            rhs[icell] = f(ecol_.points[icolloc]) * grid_->cell_volume(icell);
        }
        for (size_t iface: grid_->boundary_faces()) { // грани
            size_t icolloc = ecol_.boundary_colloc(iface);
            rhs[icolloc] = exact_solution(grid_->face_center(iface));
        }
        return rhs;
    }

    double compute_norm2() const {
        double norm2 = 0, area = 0;
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            double d = u_[icell] - exact_solution(grid_->cell_center(icell));
            double v = grid_->cell_volume(icell);
            norm2 += v * d * d;
            area += v;
        }
        return std::sqrt(norm2 / area);
    }
};

// 2D задача Пуассона
class Problem2D : public IProblem {
public:
    Problem2D(std::shared_ptr<IGrid2D> grid) : IProblem(grid) {}
    // точное решение
    double exact_solution(Point p) const override {
        return sin(2 * M_PI * p.x + 3) + cos(10 * p.y * p.y);
    }

    double f(Point p) const override {
        return 20.0 * sin(10 * p.y * p.y) + 400.0 * p.y * p.y * cos(10 * p.y * p.y) +
               4.0 * M_PI * M_PI * sin(2 * M_PI * p.x + 3);
    }
};

// задача с учётом неортогональности
class Problem2DSkew : public Problem2D {
public:
    Problem2DSkew(std::shared_ptr<IGrid2D> grid, GradientMethod grad_method, SkewMethod skew_method, size_t n_iter = 5)
        : Problem2D(grid),
          grad_method_(grad_method),
          skew_method_(skew_method),
          n_iter_(n_iter) {

        if (grad_method_ == GradientMethod::Gauss)
            grad_computer_ = std::make_shared<GaussLinearFvmFaceGradient>(*grid, ecol_);
        else
            grad_computer_ = std::make_shared<LeastSquaresFvmFaceGradient>(*grid, ecol_);
    }

    double solve() override {
        const size_t n_faces = grid_->n_faces(); // кол-во граней
        std::vector<double> c_prime_mag(n_faces, 1.0);
        std::vector<Vector> a_vecs(n_faces, Vector(0, 0, 0));

        for (size_t iface = 0; iface < n_faces; ++iface) {
            auto [icolloc, jcolloc] = ecol_.tab_face_colloc(iface); // центры двух соседних ячеек
            Vector cij = ecol_.points[jcolloc] - ecol_.points[icolloc];
            double c_len = vector_abs(cij);
            if (c_len < 1e-14)
                continue;

            Vector n = grid_->face_normal(iface);
            double n_dot_c = dot_product(n, cij);
            double cos_theta = n_dot_c / c_len;

            // пересчет с' для кадого метода

            Vector c_prime;
            switch (skew_method_) {
            case SkewMethod::Rotation:
                c_prime_mag[iface] = 1.0;
                c_prime = cij / c_len;
                break;
            case SkewMethod::Projection:
                c_prime_mag[iface] = std::abs(cos_theta);
                c_prime = (n_dot_c / (c_len * c_len)) * cij;
                break;
            case SkewMethod::InverseProjection:
                if (std::abs(cos_theta) > 1e-12) {
                    c_prime_mag[iface] = 1.0 / std::abs(cos_theta);
                    c_prime = cij / n_dot_c;
                } else {
                    c_prime_mag[iface] = 1.0;
                    c_prime = cij / c_len;
                }
                break;
            }
            a_vecs[iface] = n - c_prime;
        }

        // сборка матрицы левой части с учётом |c'|

        LodMatrix mat(ecol_.size());
        for (size_t iface = 0; iface < n_faces; ++iface) {
            auto [icolloc, jcolloc] = ecol_.tab_face_colloc(iface);
            double h = vector_abs(ecol_.points[jcolloc] - ecol_.points[icolloc]);
            if (h < 1e-14)
                continue;
            double v = c_prime_mag[iface] * grid_->face_area(iface) / h;
            mat.add_value(icolloc, icolloc, v);
            mat.add_value(jcolloc, jcolloc, v);
            mat.add_value(icolloc, jcolloc, -v);
            mat.add_value(jcolloc, icolloc, -v);
        }
        for (size_t icolloc: ecol_.face_collocations)
            mat.set_unit_row(icolloc);
        CsrMatrix A = mat.to_csr();

        // правая часть (с граничными условиями)

        std::vector<double> b0 = approximate_rhs();

        AmgcMatrixSolver solver;
        solver.set_matrix(A);

        // Решение без поправки (n_iter_ == 0 )
        solver.solve(b0, u_);

        // итерационный цикл поправки на скошенность

        for (size_t iter = 0; iter < n_iter_; ++iter) {
            // вычисляем градиенты из u_, который уже посчитали
            std::vector<Vector> face_grad = grad_computer_->compute(u_);

            // базовая правая часть
            std::vector<double> rhs = b0;

            for (size_t iface = 0; iface < n_faces; ++iface) {
                double corr = dot_product(face_grad[iface], a_vecs[iface]); // градиент*а_vecs
                double val = corr * grid_->face_area(iface); // домножаем на площадь грани и получаем добавку

                auto [icolloc, jcolloc] = ecol_.tab_face_colloc(iface);
                // закон сохранения
                if (icolloc < grid_->n_cells())
                    rhs[icolloc] += val;
                if (jcolloc < grid_->n_cells())
                    rhs[jcolloc] -= val; // ← минус
            }

            solver.solve(rhs, u_); // пересчитываем с нашими попровками
        }

        return compute_norm2();
    }

private:
    GradientMethod grad_method_;
    SkewMethod skew_method_;
    size_t n_iter_;
    std::shared_ptr<IFvmFaceGradient> grad_computer_;
};

// порядок сходимости
double convergence_rate(double h1, double e1, double h2, double e2) {
    if (e1 <= 0 || e2 <= 0)
        return 0.0;
    return std::log(e1 / e2) / std::log(h1 / h2);
}

} // namespace

TEST_CASE("Poisson 2D solver, Finite Volume Method", "[poisson2-fvmex]") {
    std::cout << "\n--- [poisson2-fvmex] ---\n";
    auto grid = UnstructuredGrid2D::vtk_read_p(test_directory_file("tetragrid_500.vtk"), true);
    Problem2D worker(grid);
    double n2 = worker.solve();
    worker.save_vtk("poisson2_fvmex.vtk");
    std::cout << "n2 = " << n2 << "\n";
    CHECK(n2 == Approx(0.0633017).margin(1e-6));
}

TEST_CASE("Poisson 2D Skew FVM, all 6 variants", "[poisson2-all-variants]") {
    std::cout << "\n--- [poisson2-all-variants] ---\n";
    auto grid = UnstructuredGrid2D::vtk_read_p(test_directory_file("tetragrid_500.vtk"), true);

    std::vector<GradientMethod> gms = {GradientMethod::Gauss, GradientMethod::LeastSquares};
    std::vector<SkewMethod> sms = {SkewMethod::Rotation, SkewMethod::Projection, SkewMethod::InverseProjection};

    for (auto gm: gms) {
        for (auto sm: sms) {
            std::string gs = (gm == GradientMethod::Gauss) ? "Gauss" : "LeastSquares";
            std::string ss = (sm == SkewMethod::Rotation)     ? "Rotation"
                             : (sm == SkewMethod::Projection) ? "Projection"
                                                              : "InverseProj";

            Problem2DSkew worker(grid, gm, sm, 5);
            double n2 = worker.solve();
            std::cout << "Grad=" << gs << " Skew=" << ss << " n2=" << n2 << "\n";
        }
    }
}

TEST_CASE("Poisson 2D Skew FVM, convergence study", "[poisson2-convergence]") {
    std::cout << "\n--- [poisson2-convergence] ---\n";

    std::vector<std::string> files = {"tetragrid_100.vtk", "tetragrid_500.vtk", "tetragrid_1000.vtk",
                                      "tetragrid_2000.vtk"};
    std::vector<GradientMethod> gms = {GradientMethod::Gauss, GradientMethod::LeastSquares};
    std::vector<SkewMethod> sms = {SkewMethod::Rotation, SkewMethod::Projection, SkewMethod::InverseProjection};
    std::vector<size_t> iters = {0, 1, 3, 5};

    for (auto gm: gms) {
        for (auto sm: sms) {
            std::string gs = (gm == GradientMethod::Gauss) ? "Gauss" : "LeastSquares";
            std::string ss = (sm == SkewMethod::Rotation)     ? "Rotation"
                             : (sm == SkewMethod::Projection) ? "Projection"
                                                              : "InverseProj";
            std::cout << "\n=== " << gs << " / " << ss << " ===\n";

            for (size_t ni: iters) {
                std::cout << "  iters=" << ni << ":\n";
                double prev_h = 0, prev_e = 0;
                for (const auto& file: files) {
                    auto grid = UnstructuredGrid2D::vtk_read_p(test_directory_file(file), true);
                    Problem2DSkew w(grid, gm, sm, ni);
                    double e = w.solve();

                    double h = std::sqrt(1.0 / static_cast<double>(grid->n_cells()));
                    std::string rate_str;
                    if (prev_h > 0)
                        rate_str = " rate=" + std::to_string(convergence_rate(prev_h, prev_e, h, e));
                    std::cout << "    " << file << " N=" << grid->n_cells() << " h=" << h << " err=" << e << rate_str
                              << "\n";
                    prev_h = h;
                    prev_e = e;
                }
            }
        }
    }
}

TEST_CASE("Poisson 2D Skew FVM, export for ParaView", "[poisson2-export-paraview]") {
    auto grid = UnstructuredGrid2D::vtk_read_p(test_directory_file("tetragrid_500.vtk"), true);

    {
        Problem2DSkew w(grid, GradientMethod::LeastSquares, SkewMethod::Rotation, 0);
        w.solve();
        w.save_vtk("poisson2_no_correction.vtk");
    }
    {
        Problem2DSkew w(grid, GradientMethod::LeastSquares, SkewMethod::Rotation, 5);
        w.solve();
        w.save_vtk("poisson2_with_correction.vtk");
    }
    std::cout << "VTK files saved.\n";
}
