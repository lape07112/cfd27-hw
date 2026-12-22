#include "cfd/fvm/fvm_extended_collocations.hpp"
#include "cfd/fvm/fvm_gradient.hpp"
#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/regular_grid2d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/nonlinear_solver.hpp" // bisection_solver и golden_section_max_solver
#include "cfd27_test.hpp"
#include "utils/tvd_limiter.hpp" //формулы для лимитеров

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace cfd;

namespace {

// -----------------------------------------------------------------------------
// Общие вспомогательные функции
// -----------------------------------------------------------------------------

bool finite_vector(const Vector& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

template<typename Index>
bool is_valid_cell_index(Index index, size_t n_cells) { // проверяет, существует ли ячейка с данным индексом
    if constexpr (std::is_signed_v<Index>) {
        return index >= 0 && static_cast<size_t>(index) < n_cells;
    } else {
        return static_cast<size_t>(index) < n_cells;
    }
}

Vector normalized_direction(const Vector& direction) { // Нормирует вектор направления гравитаци
    const double length = vector_abs(direction);
    if (!std::isfinite(length) || length <= 1e-14) {
        throw std::invalid_argument("Gravity direction must be a finite non-zero vector");
    }
    return direction / length;
}
double safe_slope_ratio(double s_prev, double si, double sj) { // Вычисляет индикатор гладкости r
    if (!std::isfinite(s_prev) || !std::isfinite(si) || !std::isfinite(sj)) {
        throw std::runtime_error("Non-finite value while computing TVD slope ratio");
    }

    const double denominator = sj - si;
    const double scale = std::max({1.0, std::abs(s_prev), std::abs(si), std::abs(sj)});
    if (std::abs(denominator) <= 1e-13 * scale) {
        return 0.0;
    }

    const double ratio = (si - s_prev) / denominator;
    if (!std::isfinite(ratio)) {
        throw std::runtime_error("Non-finite TVD slope ratio");
    }
    return ratio;
}

template<Limiter L>
double checked_limiter(double r) { // Функция принимает индикатор гладкости r и возвращает значение ограничителя Phi(r).
    if (!std::isfinite(r)) {
        throw std::runtime_error("Non-finite argument passed to TVD limiter");
    }
    const double phi = limiter<L>(r);
    if (!std::isfinite(phi)) {
        throw std::runtime_error("TVD limiter returned NaN/Inf");
    }
    return std::clamp(phi, 0.0, 2.0);
}

class BaseTestData {
public:
    virtual ~BaseTestData() = default;

    explicit BaseTestData(double m) : m_(m) {
        if (!std::isfinite(m_) || m_ <= 0.0) {
            throw std::invalid_argument("Viscosity ratio m must be finite and positive");
        }
    }

    virtual double flux(double s) const { // функция потока старой задачи Баклея–Леверетта
        s = std::clamp(s, 0.0, 1.0);
        const double s2 = pow2(s);
        return s2 / (s2 + m_ * pow2(1.0 - s));
    }

    virtual double dflux_ds(double s) const { // Производная потока
        s = std::clamp(s, 0.0, 1.0);
        const double denominator = pow2(s) + m_ * pow2(1.0 - s);
        return (2.0 * m_ * s * (1.0 - s)) / pow2(denominator);
    }
    // Начальные условия
    virtual double init_solution(Point p) const { // Начальную насыщенность
        return exact_solution(p, 0.0);
    }

    virtual Vector velocity(Point p) const = 0;                      // Вектор скорости переноса
    virtual double exact_solution(Point p, double t) const = 0;      // Точное значение насыщенности
    virtual std::optional<double> boundary_value(Point p) const = 0; // Граничное значение или его отсутствие

    virtual double max_dflux_ds(double s0, double s1) const {
        if (s_inf_ < 0.0) {
            s_inf_ = golden_section_max_solver([&](double s) { return std::abs(dflux_ds(s)); }, 0.0, 1.0);
        }

        const double lo = std::clamp(std::min(s0, s1), 0.0, 1.0);
        const double hi = std::clamp(std::max(s0, s1), 0.0, 1.0);
        double result = std::max(std::abs(dflux_ds(lo)), std::abs(dflux_ds(hi)));
        if (s_inf_ > lo && s_inf_ < hi) {
            result = std::max(result, std::abs(dflux_ds(s_inf_)));
        }
        return result;
    }

protected:
    const double m_; // mu_w / mu_o
    mutable double s_inf_ = -1.0;
};

class TestData1D : public BaseTestData {
public:
    explicit TestData1D(double m = 0.5)
        : BaseTestData(m),
          s_shock_(std::sqrt(m / (1.0 + m))),
          v_shock_(dflux_ds(s_shock_)) {}

    Vector velocity(Point) const override {
        return {1.0, 0.0, 0.0};
    }

    double exact_solution(Point p, double t) const override {
        const double x = p.x;
        if (x <= 0.0) {
            return 1.0;
        }
        if (t <= 1e-14) {
            return 0.0;
        }

        const double xi = x / t;
        if (xi > v_shock_) {
            return 0.0;
        }
        return bisection_solver([&](double s) { return dflux_ds(s) - xi; }, s_shock_, 1.0);
    }

    std::optional<double> boundary_value(Point p) const override {
        return (p.x < 1e-8) ? std::optional<double>(1.0) : std::nullopt;
    }

private:
    const double s_shock_;
    const double v_shock_;
};

// Задача о гравитационной сегрегации

class GravitySegregationData : public BaseTestData {
public:
    GravitySegregationData(
        double m = 1.0, double g_num = 1.0,
        Vector g_dir = {-1.0, 0.0,
                        0.0}) // отношение вязкостей,интенсивность гравитационного переноса и направление гравитации
        : BaseTestData(m),
          g_num_(g_num),
          g_dir_(normalized_direction(g_dir)) {
        if (!std::isfinite(g_num_) || g_num_ <= 0.0) {
            throw std::invalid_argument("Gravity magnitude G must be finite and positive");
        }

        // положение максимума функции потока
        const double cbrt_m = std::cbrt(m_);
        const double s_max = cbrt_m / (1.0 + cbrt_m);

        // Ударные состояния слева и справа.
        s1_shock_ = bisection_solver([&](double s) { return dflux_ds(s) - flux(s) / s; }, 1e-6, s_max);
        v1_shock_ = dflux_ds(s1_shock_);

        s2_shock_ = bisection_solver([&](double s) { return dflux_ds(s) + flux(s) / (1.0 - s); }, s_max, 1.0 - 1e-6);
        v2_shock_ = -dflux_ds(s2_shock_);
    }

    double flux(double s) const override {
        s = std::clamp(s, 0.0, 1.0);
        const double s2 = pow2(s);
        const double one_minus_s2 = pow2(1.0 - s);
        return (s2 * one_minus_s2) / (s2 + m_ * one_minus_s2);
    }

    double dflux_ds(double s) const override { // дифференцирование дроби
        s = std::clamp(s, 0.0, 1.0);
        const double one_minus_s = 1.0 - s;
        const double numerator = pow2(s) * pow2(one_minus_s);
        const double denominator = pow2(s) + m_ * pow2(one_minus_s);
        const double dnumerator = 2.0 * s * one_minus_s * (1.0 - 2.0 * s);
        const double ddenominator = 2.0 * s - 2.0 * m_ * one_minus_s;
        return (dnumerator * denominator - numerator * ddenominator) / pow2(denominator);
    }

    Vector velocity(Point) const override { // коэффициент в функции потока
        return g_num_ * g_dir_;
    }

    double exact_solution(Point p, double t) const override { // возвращает точное значение насыщенности воды в заданной
                                                              // точке пространства в заданный момент времени.
        const double h = p.x - 0.5;
        if (t <= 1e-14) {
            return (h < 0.0) ? 0.0 : 1.0;
        }

        const double xi = h / (g_num_ * t);
        if (xi <= -v1_shock_) {
            return 0.0;
        }
        if (xi >= v2_shock_) {
            return 1.0;
        }
        return bisection_solver([&](double s) { return -dflux_ds(s) - xi; }, s1_shock_, s2_shock_);
    }

    std::optional<double> boundary_value(Point) const override {
        // Непроницаемые стенки: поток на граничных гранях равен нулю.
        return std::nullopt;
    }

    double max_dflux_ds(double s0, double s1) const override { // ищем 2 точки максимума
        if (s_inf1_ < 0.0) {
            const double cbrt_m = std::cbrt(m_);
            const double s_max = cbrt_m / (1.0 + cbrt_m);
            s_inf1_ = golden_section_max_solver([&](double s) { return std::abs(dflux_ds(s)); }, 0.0, s_max);
            s_inf2_ = golden_section_max_solver([&](double s) { return std::abs(dflux_ds(s)); }, s_max, 1.0);
        }

        const double lo = std::clamp(std::min(s0, s1), 0.0, 1.0); // определяет нужный интервал
        const double hi = std::clamp(std::max(s0, s1), 0.0, 1.0);
        double result = std::max(std::abs(dflux_ds(lo)), std::abs(dflux_ds(hi))); // максимум производной на концах
        if (s_inf1_ > lo && s_inf1_ < hi) {
            result = std::max(result, std::abs(dflux_ds(s_inf1_)));
        }
        if (s_inf2_ > lo && s_inf2_ < hi) {
            result = std::max(result, std::abs(dflux_ds(s_inf2_)));
        }
        return result;
    }

private:
    const double g_num_;
    const Vector g_dir_;

    double s1_shock_ = 0.0;
    double s2_shock_ = 1.0;
    double v1_shock_ = 0.0;
    double v2_shock_ = 0.0;
    mutable double s_inf1_ = -1.0;
    mutable double s_inf2_ = -1.0;
};

// класс отвечает за хранение решения и выполнение одного временного шага
class BaseProblem {
public:
    virtual ~BaseProblem() = default;

    BaseProblem(std::shared_ptr<IGrid> grid, double dt,
                std::shared_ptr<BaseTestData>
                    test_data) // Конструктор принимает сетку, временной шаг и математические данные задачи.
        : grid_(std::move(grid)),
          ecol_(*grid_),
          grad_computer_(std::make_shared<GaussLinearFvmCellGradient>(*grid_, ecol_)),
          dt_(dt),
          test_data_(std::move(test_data)),
          s_(ecol_.size(), 0.0),
          un_(grid_->n_faces(), 0.0) {
        if (!std::isfinite(dt_) || dt_ <= 0.0) {
            throw std::invalid_argument("Time step dt must be finite and positive");
        }
        // Инициализация насыщенности
        for (size_t icolloc = 0; icolloc < ecol_.size(); ++icolloc) {
            s_[icolloc] = test_data_->init_solution(ecol_.points[icolloc]);
            if (!std::isfinite(s_[icolloc])) {
                throw std::runtime_error("Non-finite initial saturation");
            }
        }
        // Вычисление нормальной скорости
        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) { // iface - индекс грани
            const Point p = grid_->face_center(iface);
            const Vector normal = grid_->face_normal(iface);
            un_[iface] = dot_product(test_data_->velocity(p), normal);
            if (!std::isfinite(un_[iface])) {
                throw std::runtime_error("Non-finite normal velocity on face " + std::to_string(iface));
            }
        }

        update_bc();
    }
    // Функция выполняет один временной шаг численного метода
    void step() {
        // Сначала вычисляем потоки на старом временном слое.
        const std::vector<double> fluxes = compute_face_fluxes(s_);
        if (fluxes.size() != grid_->n_faces()) {
            throw std::runtime_error("compute_face_fluxes returned an invalid array size");
        }

        // цикл по граням
        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            if (!std::isfinite(fluxes[iface])) {
                throw std::runtime_error("Non-finite numerical flux on face " + std::to_string(iface));
            }

            const double face_flux = fluxes[iface] * grid_->face_area(iface);

            // не обновляем если поток практически нулевой
            if (std::abs(face_flux) <= 1e-30) {
                continue;
            }

            const auto [cell_left, cell_right] = grid_->tab_face_cell(iface); // Получение соседних ячеек
            const size_t n_cells = grid_->n_cells();
            const bool left_valid = is_valid_cell_index(cell_left, n_cells);
            const bool right_valid = is_valid_cell_index(cell_right, n_cells);
            // Консервативное обновление насыщенности (МКО)
            if (!left_valid && !right_valid) {
                std::ostringstream msg;
                msg << "Face " << iface << " has non-zero flux but no valid adjacent cell; "
                    << "left=" << cell_left << ", right=" << cell_right << ", n_cells=" << n_cells;
                throw std::runtime_error(msg.str());
            }
            // поток по границам, а не ячейкам
            if (left_valid) {
                const double volume = grid_->cell_volume(static_cast<size_t>(cell_left));
                if (!std::isfinite(volume) || volume <= 0.0) {
                    std::ostringstream msg;
                    msg << "Invalid cell volume for left cell at face " << iface << ": cell=" << cell_left
                        << ", volume=" << volume << ", n_cells=" << n_cells;
                    throw std::runtime_error(msg.str());
                }
                s_[static_cast<size_t>(cell_left)] -= dt_ / volume * face_flux;
            }

            if (right_valid) {
                const double volume = grid_->cell_volume(static_cast<size_t>(cell_right));
                if (!std::isfinite(volume) || volume <= 0.0) {
                    std::ostringstream msg;
                    msg << "Invalid cell volume for right cell at face " << iface << ": cell=" << cell_right
                        << ", volume=" << volume << ", n_cells=" << n_cells;
                    throw std::runtime_error(msg.str());
                }
                s_[static_cast<size_t>(cell_right)] += dt_ / volume * face_flux;
            }
        }

        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            if (!std::isfinite(s_[icell])) {
                throw std::runtime_error("Non-finite cell saturation after update, cell " + std::to_string(icell));
            }
        }

        time_ += dt_;
        update_bc();
    }

    void save_vtk(const std::string& filename, bool include_exact = true) const {
        if (filename.empty()) {
            throw std::invalid_argument("Empty VTK output filename");
        }

        grid_->save_vtk(filename);

        std::vector<double> numerical(grid_->n_cells(),
                                      0.0); // Создаёт массив численного решения только для физических ячеек
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            numerical[icell] = s_[icell];
            if (!std::isfinite(numerical[icell])) {
                throw std::runtime_error("Cannot save VTK: non-finite saturation in cell " + std::to_string(icell));
            }
        }
        VtkUtils::add_cell_data(numerical, "numerical", filename, grid_->n_cells());

        if (include_exact) {
            std::vector<double> exact(grid_->n_cells(), 0.0);
            std::vector<double> abs_error(grid_->n_cells(), 0.0);
            for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
                exact[icell] = test_data_->exact_solution(grid_->cell_center(icell), time_);
                abs_error[icell] = std::abs(numerical[icell] - exact[icell]);
                if (!std::isfinite(exact[icell]) || !std::isfinite(abs_error[icell])) {
                    throw std::runtime_error("Cannot save VTK: exact solution is not valid at this time");
                }
            }
            VtkUtils::add_cell_data(exact, "exact", filename, grid_->n_cells());
            VtkUtils::add_cell_data(abs_error, "abs_error", filename, grid_->n_cells());
        }
    }

    double current_time() const {
        return time_;
    }

    double compute_norm1() const { // средняя абсолютная ошибка, взвешенная по объёмам ячеек
        double norm1 = 0.0;
        double full_volume = 0.0;
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            const double volume = grid_->cell_volume(icell);
            const double exact = test_data_->exact_solution(grid_->cell_center(icell), time_);
            const double diff = s_[icell] - exact;
            if (!std::isfinite(volume) || volume <= 0.0 || !std::isfinite(diff)) {
                throw std::runtime_error("Invalid value while computing L1 norm");
            }
            norm1 += volume * std::abs(diff);
            full_volume += volume;
        }
        if (!std::isfinite(full_volume) || full_volume <= 0.0) {
            throw std::runtime_error("Total grid volume is zero or non-finite in L1 norm");
        }
        return norm1 / full_volume;
    }

    double compute_norm2() const { // среднеквадратичная ошибка
        double norm2 = 0.0;
        double full_volume = 0.0;
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            const double volume = grid_->cell_volume(icell);
            const double exact = test_data_->exact_solution(grid_->cell_center(icell), time_);
            const double diff = s_[icell] - exact;
            if (!std::isfinite(volume) || volume <= 0.0 || !std::isfinite(diff)) {
                throw std::runtime_error("Invalid value while computing L2 norm");
            }
            norm2 += volume * pow2(diff);
            full_volume += volume;
        }
        if (!std::isfinite(full_volume) || full_volume <= 0.0) {
            throw std::runtime_error("Total grid volume is zero or non-finite in L2 norm");
        }
        return std::sqrt(norm2 / full_volume);
    }

    const std::vector<double>& solution() const { // возвращает константную ссылку
        return s_;
    }

    double compute_segregation() const { // вычисляет степень близости к установившемуся профилю
        double error = 0.0;
        double full_volume = 0.0;
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            const double target = (grid_->cell_center(icell).x < 0.5) ? 1.0 : 0.0;
            const double volume = grid_->cell_volume(icell);
            if (!std::isfinite(s_[icell]) || !std::isfinite(volume) || volume <= 0.0) {
                throw std::runtime_error("Invalid value while computing segregation measure");
            }
            error += volume * std::abs(s_[icell] - target);
            full_volume += volume;
        }
        if (!std::isfinite(full_volume) || full_volume <= 0.0) {
            throw std::runtime_error("Total grid volume is zero in segregation measure");
        }
        return error / full_volume;
    }

protected:
    std::shared_ptr<IGrid> grid_; // общий интерфейс сетки
    const FvmExtendedCollocations ecol_;
    const std::shared_ptr<IFvmCellGradient> grad_computer_;
    const double dt_;
    const std::shared_ptr<BaseTestData> test_data_;
    std::vector<double> s_; // размер s_ равен ecol_.size(), не просто количеству ячеек, а + гранич.знач.
    std::vector<double> un_;
    double time_ = 0.0;

    void update_bc() { // функция обновляет значения насыщенности в дополнительных расчётных точках на границе области
        for (size_t iface: grid_->boundary_faces()) {
            const auto value = test_data_->boundary_value(grid_->face_center(iface));
            const size_t icol = ecol_.boundary_colloc(iface);
            if (value.has_value()) {
                s_[icol] = value.value();
            } else {
                s_[icol] = s_[ecol_.near_boundary_colloc(iface)];
            }
            if (!std::isfinite(s_[icol])) {
                throw std::runtime_error("Non-finite boundary collocation value");
            } // Если задано граничное значение, оно записывается в s_.
            // Если значение не задано, копируется насыщенность ближайшей внутренней ячейки.
        }
    }

    virtual std::vector<double> compute_face_fluxes(const std::vector<double>& s) const = 0;
};

template<Limiter L>
class ExplicitSolver : public BaseProblem {
public:
    ExplicitSolver(std::shared_ptr<IGrid> grid, double dt, std::shared_ptr<BaseTestData> data)
        : BaseProblem(std::move(grid), dt, std::move(data)) {}

private:
    std::vector<double> compute_face_fluxes(const std::vector<double>& s) const override {
        const std::vector<Vector> grad = grad_computer_->compute(s);
        std::vector<double> fluxes(grid_->n_faces(), 0.0);

        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            auto [left, right] = ecol_.tab_face_colloc(iface);
            double un = un_[iface];
            if (un < 0.0) {
                std::swap(left, right);
            }

            double r = 0.0;
            if (ecol_.is_internal_colloc(left) && ecol_.is_internal_colloc(right)) {
                const Vector ci = ecol_.points[left];
                const Vector cj = ecol_.points[right];
                const double s_prev = s[right] - 2.0 * dot_product(cj - ci, grad[left]);
                r = safe_slope_ratio(s_prev, s[left], s[right]);
            }
            const double phi = checked_limiter<L>(r);
            const double fi = test_data_->flux(s[left]);
            const double fj = test_data_->flux(s[right]);
            fluxes[iface] = un * (fi + 0.5 * phi * (fj - fi));
        }
        return fluxes;
    }
};

// GravitySolver: симметричная схема Русанова с TVD-ограничителями
template<Limiter L> // выбирается ограничитель
class GravitySolver : public BaseProblem {
public:
    GravitySolver(std::shared_ptr<IGrid> grid, double dt, std::shared_ptr<BaseTestData> data)
        : BaseProblem(std::move(grid), dt, std::move(data)) {}

private:
    std::vector<double> compute_face_fluxes(const std::vector<double>& s)
        const override { // здесь обеспечивается непроницаемость. Функция принимает старый вектор насыщенности и
                         // возвращает вектор численных потоков через грани.
        const std::vector<Vector> grad = grad_computer_->compute(s); // вычисл.град.
        std::vector<double> fluxes(grid_->n_faces(), 0.0);           // все граничные потоки равны нулю

        for (size_t iface: grid_->internal_faces()) {
            const double un = un_[iface];

            if (std::abs(un) <= 1e-14) {
                continue;
            }

            const auto [i, j] = ecol_.tab_face_colloc(iface); // Получение данных соседних ячеек
            if (i >= s.size() || j >= s.size() || i >= grad.size() || j >= grad.size()) {
                throw std::runtime_error("Invalid collocation index on face " + std::to_string(iface));
            }

            const double si = s[i];
            const double sj = s[j];
            if (!std::isfinite(si) || !std::isfinite(sj)) {
                throw std::runtime_error("Non-finite saturation at face " + std::to_string(iface));
            }

            const double fi = test_data_->flux(si);
            const double fj = test_data_->flux(sj);
            const double ds = sj - si;
            const double ds_scale = std::max({1.0, std::abs(si), std::abs(sj)});

            // На плоском участке ds=0: высокопорядковая поправка равна нулю.
            if (std::abs(ds) <= 1e-13 * ds_scale) {
                fluxes[iface] = un * fi;
                continue;
            }

            if (!finite_vector(grad[i]) || !finite_vector(grad[j])) {
                throw std::runtime_error("Non-finite cell gradient at face " + std::to_string(iface));
            }

            const Vector ci = ecol_.points[i];
            const Vector cj = ecol_.points[j];

            // Восстановленные значения за ячейками i и j соответственно.
            const double s_prev_i = sj - 2.0 * dot_product(cj - ci, grad[i]);
            const double s_prev_j = si - 2.0 * dot_product(ci - cj, grad[j]);

            // Два индикатора гладкости для противоположных направлений.
            const double r_plus = safe_slope_ratio(s_prev_i, si, sj);  // i -> j
            const double r_minus = safe_slope_ratio(s_prev_j, sj, si); // j -> i
            const double phi_plus = checked_limiter<L>(r_plus);
            const double phi_minus = checked_limiter<L>(r_minus);

            // Локальная скорость Роу и коэффициент расщепления Русанова.
            const double a_ij =
                un * (fj - fi) / ds; // характеризует среднюю скорость изменения потока между двумя состояниями
            const double alpha =
                std::abs(un) *
                test_data_->max_dflux_ds(si, sj); // оценка максимальной по модулю характеристической скорости
            if (!std::isfinite(a_ij) || !std::isfinite(alpha) || alpha < 0.0) {
                throw std::runtime_error("Invalid Rusanov wave speed on face " + std::to_string(iface));
            }

            // Численная вязкость (локальное расщепление Русанова). зависит от гладкости.
            const double nu = 0.5 * a_ij * (phi_minus - phi_plus) + 0.5 * alpha * (2.0 - phi_plus - phi_minus);

            // Итоговый численный поток F_ij = un*(f_i+f_j)/2 - nu*(s_j-s_i)/2.
            const double numerical_flux = 0.5 * un * (fi + fj) - 0.5 * nu * ds;
            if (!std::isfinite(nu) || !std::isfinite(numerical_flux)) {
                throw std::runtime_error("Non-finite Rusanov flux on face " + std::to_string(iface));
            }
            fluxes[iface] = numerical_flux;
        }
        return fluxes;
    }
};

// Временной шаг: CFL = dt * max_i[ sum_f alpha_f |u_n| A_f / (2 V_i) ]
struct TimeStepping {
    double dt = 0.0;
    size_t nsteps = 0;
};

TimeStepping make_time_stepping(const IGrid& grid, const BaseTestData& data, double tend,
                                double cfl) { // Возвращает структуру с временным шагом и количеством шагов
    if (!std::isfinite(tend) || tend <= 0.0 || !std::isfinite(cfl) || cfl <= 0.0) {
        throw std::invalid_argument("tend and CFL must be finite and positive");
    }

    const double alpha_max = data.max_dflux_ds(0.0, 1.0);
    if (!std::isfinite(alpha_max) || alpha_max <= 0.0) {
        throw std::runtime_error("Invalid maximum characteristic speed");
    }

    std::vector<double> sum(grid.n_cells(), 0.0); // Суммирование вкладов граней
    for (size_t iface: grid.internal_faces()) {
        const double un = std::abs(dot_product(data.velocity(grid.face_center(iface)), grid.face_normal(iface)));
        const double area = grid.face_area(iface);
        const auto [left, right] = grid.tab_face_cell(iface);
        if (!is_valid_cell_index(left, grid.n_cells()) || !is_valid_cell_index(right, grid.n_cells())) {
            std::ostringstream msg;
            msg << "Invalid neighboring cell indices in CFL calculation on face " << iface << ": left=" << left
                << ", right=" << right << ", n_cells=" << grid.n_cells();
            throw std::runtime_error(msg.str());
        }
        if (!std::isfinite(un) || !std::isfinite(area) || area < 0.0) {
            throw std::runtime_error("Invalid face data in CFL calculation");
        }
        const double contribution = un * alpha_max * area;
        sum[left] += contribution;
        sum[right] += contribution;
    }

    double c_max = 0.0; // Поиск максимального коэффициента CFL. ограничивает временной шаг для обеспечения устойчивости
    for (size_t icell = 0; icell < grid.n_cells(); ++icell) {
        const double volume = grid.cell_volume(icell);
        if (!std::isfinite(volume) || volume <= 0.0) {
            const Point center = grid.cell_center(icell);
            std::ostringstream msg;
            msg << "Invalid cell volume in CFL calculation: cell=" << icell << ", volume=" << volume << ", center=("
                << center.x << ", " << center.y << ", " << center.z << ")"
                << ", n_cells=" << grid.n_cells();
            throw std::runtime_error(msg.str());
        }
        c_max = std::max(c_max, 0.5 * sum[icell] / volume); // максимальный коэффициент, ограничивающий временной шаг с
                                                            // учётом геометрии сетки и направления переноса.
    }

    if (!std::isfinite(c_max) || c_max <= 0.0) {
        throw std::runtime_error("Maximum CFL speed is zero or non-finite");
    }

    const double dt_limit = cfl / c_max; // Точное достижение конечного времени
    const size_t nsteps = std::max<size_t>(1, static_cast<size_t>(std::ceil(tend / dt_limit - 1e-12)));
    return {tend / static_cast<double>(nsteps), nsteps};
}

// Пункт 2: расчёт сеточной сходимости и CSV-таблицы
struct NormPair {
    double l1 = 0.0;
    double l2 = 0.0;
};

template<Limiter L> // функция выполняет один одномерный численный эксперимент.
NormPair run_gravity_1d(size_t n, double tend, double cfl, const std::shared_ptr<BaseTestData>& data) {
    auto grid = std::make_shared<Grid1D>(0.0, 1.0, n);
    const TimeStepping ts = make_time_stepping(*grid, *data, tend, cfl);
    GravitySolver<L> worker(grid, ts.dt, data);
    for (size_t k = 0; k < ts.nsteps; ++k) {
        worker.step();
    }
    return {worker.compute_norm1(), worker.compute_norm2()};
}

struct ConvergencePoint { // Хранит одну точку исследования сходимости
    size_t n = 0;
    double h = 0.0;
    double l1 = 0.0;
    double l2 = 0.0;
    double p1 = std::numeric_limits<double>::quiet_NaN();
    double p2 = std::numeric_limits<double>::quiet_NaN();
};

template<Limiter L>
std::vector<ConvergencePoint> compute_convergence_series(const std::string& name, double tend, double cfl,
                                                         const std::shared_ptr<BaseTestData>& data) {
    std::cout << name << " (CFL = " << cfl << ")\n";
    std::cout << std::setw(6) << "N" << std::setw(13) << "L1" << std::setw(13) << "L2" << std::setw(8) << "p1"
              << std::setw(8) << "p2" << '\n';

    std::vector<ConvergencePoint> result;
    double previous_l1 = -1.0;
    double previous_l2 = -1.0;
    for (size_t n: {25, 50, 100, 200, 400, 800, 1600}) {
        const NormPair error = run_gravity_1d<L>(n, tend, cfl, data);
        ConvergencePoint point;
        point.n = n;
        point.h = 1.0 / static_cast<double>(n);
        point.l1 = error.l1;
        point.l2 = error.l2;
        if (previous_l1 > 0.0 && error.l1 > 0.0 && previous_l2 > 0.0 && error.l2 > 0.0) {
            point.p1 = std::log(previous_l1 / error.l1) / std::log(2.0);
            point.p2 = std::log(previous_l2 / error.l2) / std::log(2.0);
        }

        std::cout << std::setw(6) << n << std::scientific << std::setprecision(3) << std::setw(13) << point.l1
                  << std::setw(13) << point.l2 << std::fixed << std::setprecision(2);
        if (std::isfinite(point.p1) && std::isfinite(point.p2)) {
            std::cout << std::setw(8) << point.p1 << std::setw(8) << point.p2;
        }
        std::cout << '\n';

        result.push_back(point);
        previous_l1 = point.l1;
        previous_l2 = point.l2;
    } // Сохраняем текущую точку и запоминаем ошибки для следующей сетки
    std::cout << std::defaultfloat << std::setprecision(6);
    return result;
}

void write_convergence_csv(const std::vector<ConvergencePoint>& upwind, const std::vector<ConvergencePoint>& minmod,
                           const std::vector<ConvergencePoint>& vanleer) { // записываем результаты сходимости
    if (upwind.size() != minmod.size() || upwind.size() != vanleer.size()) {
        throw std::runtime_error("Convergence series have different sizes");
    }

    std::ofstream csv_l1("gravity_convergence_L1.csv");
    std::ofstream csv_l2("gravity_convergence_L2.csv");
    if (!csv_l1 || !csv_l2) {
        throw std::runtime_error("Cannot open convergence CSV files for writing");
    }

    csv_l1 << "N,h,L1_UPWIND,L1_MINMOD,L1_VANLEER\n";
    csv_l2 << "N,h,L2_UPWIND,L2_MINMOD,L2_VANLEER\n";
    for (size_t k = 0; k < upwind.size(); ++k) {
        csv_l1 << upwind[k].n << ',' << std::setprecision(16) << upwind[k].h << ',' << upwind[k].l1 << ','
               << minmod[k].l1 << ',' << vanleer[k].l1 << '\n';
        csv_l2 << upwind[k].n << ',' << std::setprecision(16) << upwind[k].h << ',' << upwind[k].l2 << ','
               << minmod[k].l2 << ',' << vanleer[k].l2 << '\n';
    }
}

// Пункт 3: запись профилей и диагностика среднего значения
////Функция записывает в CSV координату центра ячейки и значения насыщенности в разные моменты времени
void write_1d_profiles_wide_csv(const IGrid& grid, const std::vector<double>& times,
                                const std::vector<std::vector<double>>& profiles, const std::string& filename) {
    if (times.size() != profiles.size()) {
        throw std::runtime_error("Profile time and data arrays have different sizes");
    }
    std::ofstream csv(filename);
    if (!csv) {
        throw std::runtime_error("Cannot open " + filename);
    }
    csv << "x";
    for (double time: times) {
        csv << ",s_t_" << std::fixed << std::setprecision(3) << time;
    }
    csv << '\n';

    for (size_t icell = 0; icell < grid.n_cells(); ++icell) {
        csv << std::setprecision(16) << grid.cell_center(icell).x;
        for (const auto& profile: profiles) {
            if (profile.size() < grid.n_cells() || !std::isfinite(profile[icell])) {
                throw std::runtime_error("Invalid saturation in saved 1D profile");
            }
            csv << ',' << profile[icell];
        }
        csv << '\n';
    }
}

double compute_mean_saturation(const IGrid& grid,
                               const std::vector<double>& solution) { // Вычисляет среднюю насыщенность
    double mass = 0.0;
    double volume_sum = 0.0;
    for (size_t icell = 0; icell < grid.n_cells(); ++icell) {
        const double volume = grid.cell_volume(icell);
        const double s = solution[icell];
        if (!std::isfinite(volume) || volume <= 0.0 || !std::isfinite(s)) {
            throw std::runtime_error("Invalid cell value while computing mean saturation");
        }
        mass += s * volume;
        volume_sum += volume;
    }
    if (!std::isfinite(volume_sum) || volume_sum <= 0.0) {
        throw std::runtime_error("Grid has zero or invalid total volume");
    }
    return mass / volume_sum;
}

TEST_CASE("Buckley-Leverett 1D FVM solver", "[bucklev1-fvm-linear]") {
    std::cout << "\n--- cfd_test [bucklev1-fvm-linear] ---\n";
    const double tend = 0.4;
    const double save_dt = 0.05;
    const size_t n_cells = 50;
    const double m = 0.5;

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
                if (auto filename = writer->add(worker.current_time()); !filename.empty()) {
                    worker.save_vtk(filename);
                }
            }
        }
    };

    auto data = std::make_shared<TestData1D>(m);
    auto grid = std::make_shared<Grid1D>(0.0, 1.0, n_cells);
    ExplicitSolver<Limiter::MINMOD> worker(grid, 2e-3, data);
    compute(worker, "bucklev");
    const double norm2 = worker.compute_norm2();
    std::cout << "norm2 = " << norm2 << '\n';
    CHECK(norm2 == Approx(0.033591).margin(1e-6));
}

// Пункт 2. Сеточная сходимость L1 и L2 для UPWIND, MINMOD, VANLEER
TEST_CASE("Gravity segregation 1D convergence", "[gravity-fvm-1d-conv]") {
    std::cout << "\n--- cfd_test [gravity-fvm-1d-conv] ---\n";
    const double tend = 1.0;
    const double cfl = 0.1;
    auto data = std::make_shared<GravitySegregationData>(1.0, 1.0, Vector{-1.0, 0.0, 0.0});

    const auto upwind = compute_convergence_series<Limiter::UPWIND>("UPWIND", tend, cfl, data);
    const auto minmod = compute_convergence_series<Limiter::MINMOD>("MINMOD", tend, cfl, data);
    const auto vanleer = compute_convergence_series<Limiter::VANLEER>("VANLEER", tend, cfl, data);
    write_convergence_csv(upwind, minmod, vanleer);

    CHECK(upwind.back().l1 < upwind.front().l1);
    CHECK(upwind.back().l2 < upwind.front().l2);
    CHECK(minmod.back().l1 < minmod.front().l1);
    CHECK(vanleer.back().l1 < vanleer.front().l1);
}

// Пункт 3. Одномерное расслоение до установившегося сост., временные профили и VTK/PVD time series
TEST_CASE("Gravity segregation 1D to steady state", "[gravity-fvm-1d-steady]") {
    std::cout << "\n--- cfd_test [gravity-fvm-1d-steady] ---\n";
    const size_t n = 400;
    const double tend = 60.0;
    auto data = std::make_shared<GravitySegregationData>(1.0, 1.0, Vector{-1.0, 0.0, 0.0});
    auto grid = std::make_shared<Grid1D>(0.0, 1.0, n);
    const TimeStepping ts = make_time_stepping(*grid, *data, tend, 0.4);
    GravitySolver<Limiter::VANLEER> worker(grid, ts.dt, data);

    VtkUtils::TimeSeriesWriter writer("gravity_1d_steady");
    writer.set_time_step(0.25);
    const std::string initial_vtk = writer.add(0.0);
    if (!initial_vtk.empty()) {
        worker.save_vtk(initial_vtk, false);
    }

    std::vector<double> profile_times{0.0};
    std::vector<std::vector<double>> profiles{worker.solution()};
    const std::vector<double> output_times = {0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0};
    size_t next_output = 0;

    std::ofstream segregation_csv("gravity_1d_segregation.csv");
    segregation_csv << std::setprecision(10) << "t,E\n";

    for (size_t k = 0; k < ts.nsteps; ++k) {
        worker.step();
        if ((k + 1) % 25 == 0) {
            segregation_csv << worker.current_time() << ',' << worker.compute_segregation() << '\n';
        }

        if (auto filename = writer.add(worker.current_time()); !filename.empty()) {
            worker.save_vtk(filename, false);
        }

        if (next_output < output_times.size() && worker.current_time() + 0.5 * ts.dt >= output_times[next_output]) {
            profile_times.push_back(worker.current_time());
            profiles.push_back(worker.solution());
            std::cout << "t = " << worker.current_time() << "  E = " << worker.compute_segregation() << '\n';
            ++next_output;
        }
    }

    write_1d_profiles_wide_csv(*grid, profile_times, profiles, "gravity_1d_profiles.csv");

    const double segregation_error = worker.compute_segregation();
    const double mean_s = compute_mean_saturation(*grid, worker.solution());
    std::cout << "Final segregation error = " << segregation_error << ", mean saturation = " << mean_s << '\n';

    CHECK(segregation_error < 1e-2);
    CHECK(mean_s == Approx(0.5).margin(1e-10));
}

// Пункт 4. Сравнение 1D и 2D для g=(-1,0)
TEST_CASE("Gravity segregation 2D equals 1D", "[gravity-fvm-2d-vs-1d]") {
    std::cout << "\n--- cfd_test [gravity-fvm-2d-vs-1d] ---\n";
    const size_t n = 100;
    const double tend = 1.0;
    auto data = std::make_shared<GravitySegregationData>(1.0, 1.0, Vector{-1.0, 0.0, 0.0});

    auto grid1 = std::make_shared<Grid1D>(0.0, 1.0, n);
    auto grid2 = std::make_shared<RegularGrid2D>(0.0, 1.0, 0.0, 1.0, n, n);
    CHECK(grid2->n_cells() == n * n);

    const TimeStepping ts = make_time_stepping(*grid1, *data, tend, 0.4);

    GravitySolver<Limiter::VANLEER> worker1(grid1, ts.dt, data);
    GravitySolver<Limiter::VANLEER> worker2(grid2, ts.dt, data);
    for (size_t k = 0; k < ts.nsteps; ++k) {
        worker1.step();
        worker2.step();
    }

    // Сначала проверяем каждую 2D ячейку, затем усредняем профиль по y.
    std::vector<double> sum_by_x(n, 0.0);
    std::vector<size_t> count_by_x(n, 0);
    double max_diff = 0.0;
    for (size_t icell = 0; icell < grid2->n_cells(); ++icell) {
        const Point center = grid2->cell_center(icell);
        size_t nearest_x_cell = 0;
        double nearest_distance = std::numeric_limits<double>::max();
        for (size_t ix = 0; ix < grid1->n_cells(); ++ix) { // линейный поиск минимума расстояния
            const double distance = std::abs(grid1->cell_center(ix).x - center.x);
            if (distance < nearest_distance) {
                nearest_distance = distance;
                nearest_x_cell = ix;
            }
        }

        const double s1 = worker1.solution()[nearest_x_cell];
        const double s2 = worker2.solution()[icell];
        if (!std::isfinite(s1) || !std::isfinite(s2)) {
            throw std::runtime_error("NaN/Inf detected in 1D--2D comparison at 2D cell " + std::to_string(icell));
        }
        max_diff = std::max(max_diff, std::abs(s2 - s1));
        sum_by_x[nearest_x_cell] += s2;
        ++count_by_x[nearest_x_cell];
    }

    std::ofstream profile_csv("gravity_2d_vs_1d_profile.csv");
    if (!profile_csv) {
        throw std::runtime_error("Cannot open gravity_2d_vs_1d_profile.csv");
    }
    profile_csv << "x,s_1d,s_2d_y_average,abs_diff\n";
    for (size_t ix = 0; ix < n; ++ix) {
        if (count_by_x[ix] == 0) {
            throw std::runtime_error("No 2D cells found for x-index " + std::to_string(ix));
        }
        const double x = grid1->cell_center(ix).x;
        const double s1 = worker1.solution()[ix];
        const double s2_mean = sum_by_x[ix] / static_cast<double>(count_by_x[ix]);
        profile_csv << std::setprecision(16) << x << ',' << s1 << ',' << s2_mean << ',' << std::abs(s2_mean - s1)
                    << '\n';
    }

    const double norm1_1d = worker1.compute_norm1();
    const double norm1_2d = worker2.compute_norm1();
    const double norm2_1d = worker1.compute_norm2();
    const double norm2_2d = worker2.compute_norm2();

    std::cout << "max |s_2D - s_1D| = " << max_diff << '\n';
    std::cout << "L1: 1D = " << norm1_1d << "  2D = " << norm1_2d << '\n';
    std::cout << "L2: 1D = " << norm2_1d << "  2D = " << norm2_2d << '\n';

    CHECK(max_diff < 1e-8);
    CHECK(norm1_2d == Approx(norm1_1d).margin(1e-8));
    CHECK(norm2_2d == Approx(norm2_1d).margin(1e-8));

    worker1.save_vtk("gravity_1d_t1.vtk", true);
    worker2.save_vtk("gravity_2d_t1.vtk", true);
}

// Пункт 5. Серия 2D-расчётов при изменении m, G и направления тяжести
TEST_CASE("Gravity segregation 2D parameter study", "[gravity-fvm-2d-study]") {
    std::cout << "\n--- cfd_test [gravity-fvm-2d-study] ---\n";
    const size_t n = 100;
    constexpr double pi = 3.14159265358979323846;
    const double sqrt_half = std::sqrt(0.5);

    struct Case {
        std::string name;
        double m;
        double G;
        Vector g;
        double tend;
    };

    // Для сравнения влияния параметров берём одинаковое физическое время.
    const std::vector<Case> cases = {{"base_m1", 1.0, 1.0, Vector{-1.0, 0.0, 0.0}, 10.0},
                                     {"m0.1", 0.1, 1.0, Vector{-1.0, 0.0, 0.0}, 10.0},
                                     {"m10", 10.0, 1.0, Vector{-1.0, 0.0, 0.0}, 10.0},
                                     {"G0.5", 1.0, 0.5, Vector{-1.0, 0.0, 0.0}, 10.0},
                                     {"G2", 1.0, 2.0, Vector{-1.0, 0.0, 0.0}, 10.0},
                                     {"g30deg", 1.0, 1.0, Vector{-std::cos(pi / 6.0), -std::sin(pi / 6.0), 0.0}, 10.0},
                                     {"g45deg", 1.0, 1.0, Vector{-sqrt_half, -sqrt_half, 0.0}, 10.0},
                                     {"g60deg", 1.0, 1.0, Vector{-std::cos(pi / 3.0), -std::sin(pi / 3.0), 0.0}, 10.0},
                                     {"g_down_y", 1.0, 1.0, Vector{0.0, -1.0, 0.0}, 10.0},
                                     {"g_stable_plusx", 1.0, 1.0, Vector{1.0, 0.0, 0.0}, 10.0}};

    std::ofstream summary("gravity_2d_study_summary.csv");
    if (!summary) {
        throw std::runtime_error("Cannot open gravity_2d_study_summary.csv");
    }
    summary << "case,m,G,gx,gy,tend,s_min,s_max,mean_s\n";

    for (const Case& c: cases) {
        auto data = std::make_shared<GravitySegregationData>(c.m, c.G, c.g);
        auto grid = std::make_shared<RegularGrid2D>(0.0, 1.0, 0.0, 1.0, n, n);
        const TimeStepping ts = make_time_stepping(*grid, *data, c.tend, 0.4);
        GravitySolver<Limiter::VANLEER> worker(grid, ts.dt, data);

        VtkUtils::TimeSeriesWriter writer("gravity2d_" + c.name);
        writer.set_time_step(c.tend / 20.0);
        const std::string initial_vtk = writer.add(0.0);
        if (!initial_vtk.empty()) {
            worker.save_vtk(initial_vtk, false);
        }

        for (size_t k = 0; k < ts.nsteps; ++k) {
            worker.step();
            if (auto filename = writer.add(worker.current_time()); !filename.empty()) {
                worker.save_vtk(filename, false);
            }
        }
        // Проверка физических границ насыщенности
        double s_min = std::numeric_limits<double>::max();
        double s_max = -std::numeric_limits<double>::max();
        for (size_t icell = 0; icell < grid->n_cells(); ++icell) {
            const double s = worker.solution()[icell];
            if (!std::isfinite(s)) {
                throw std::runtime_error("NaN/Inf detected in parameter case " + c.name + ", cell " +
                                         std::to_string(icell));
            }
            s_min = std::min(s_min, s);
            s_max = std::max(s_max, s);
        }

        const double mean_s = compute_mean_saturation(*grid, worker.solution());
        std::cout << c.name << ": s in [" << s_min << ", " << s_max << "], mean s = " << mean_s << '\n';

        summary << std::setprecision(16) << c.name << ',' << c.m << ',' << c.G << ',' << c.g.x << ',' << c.g.y << ','
                << c.tend << ',' << s_min << ',' << s_max << ',' << mean_s << '\n';

        CHECK(s_min > -1e-8);
        CHECK(s_max < 1.0 + 1e-8);
        CHECK(mean_s == Approx(0.5).margin(1e-10));
    }
}

} // namespace
