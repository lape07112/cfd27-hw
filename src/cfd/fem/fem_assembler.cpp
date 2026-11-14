#include "fem_assembler.hpp"
#include "cfd/fem/fem_boundary.hpp"
#include "cfd/mat/matrix_iter.hpp"

using namespace cfd;

namespace {

std::vector<size_t> build_csr_address(const FemElement& el, const std::vector<size_t>& elem_basis,
                                      const CsrStencil& stencil) {
    std::vector<size_t> ret;
    size_t nbas = el.shape->size();
    for (size_t local_row = 0; local_row < nbas; ++local_row) {
        size_t global_row = elem_basis[local_row];
        for (size_t local_col = 0; local_col < nbas; ++local_col) {
            size_t global_col = elem_basis[local_col];
            size_t addr = stencil.get_address(global_row, global_col);
            if (addr == INVALID_INDEX) {
                _THROW_INTERNAL_ERROR_;
            }
            ret.push_back(addr);
        }
    }
    return ret;
}

}; // namespace

FemAssembler::FemAssembler(size_t n_bases, std::vector<FemElement> cell_elements,
                           std::vector<std::vector<size_t>> cell_shapes_to_basis, std::vector<size_t> tab_elem_cell)
    : elements_(std::move(cell_elements)),
      tab_elem_basis_(std::move(cell_shapes_to_basis)),
      tab_cell_elem_(tab_elem_cell.empty()
                         ? std::views::iota(0UL, elements_.size()) | std::ranges::to<std::vector<size_t>>()
                         : std::move(tab_elem_cell)) {

    // stencil
    std::vector<std::set<size_t>> tab_basis_basis(n_bases);
    for (size_t ielem = 0; ielem < elements_.size(); ++ielem)
        for (size_t i = 0; i < tab_elem_basis_[ielem].size(); ++i)
            for (size_t j = 0; j < i + 1; ++j) {
                size_t ibas1 = tab_elem_basis_[ielem][i];
                size_t ibas2 = tab_elem_basis_[ielem][j];
                tab_basis_basis[ibas1].insert(ibas2);
                tab_basis_basis[ibas2].insert(ibas1);
            }
    stencil_.set_stencil(tab_basis_basis);

    // element -> csr addresses table
    tab_elem_csr_address_.resize(n_elements());
    for (size_t ielem = 0; ielem < n_elements(); ++ielem) {
        tab_elem_csr_address_[ielem] = build_csr_address(elements_[ielem], tab_elem_basis_[ielem], stencil_);
    }

    // basis types and reference points
    ref_points_.resize(n_bases);
    for (size_t ielem = 0; ielem < elements_.size(); ++ielem) {
        auto geom = elements_[ielem].geometry;
        std::vector<Point> xi = elements_[ielem].shape->canonic_reference_points();
        for (size_t ibas = 0; ibas < xi.size(); ++ibas) {
            Point p = geom->to_physical(xi[ibas]);
            size_t ind = tab_elem_basis_[ielem][ibas];
            ref_points_[ind] = p;
        }
    }
}

size_t FemAssembler::n_elements() const {
    return elements_.size();
}

size_t FemAssembler::n_bases() const {
    return stencil_.n_rows();
}

FemAssembler::ElementRef FemAssembler::internal_element(size_t icell) const {
    size_t index = tab_cell_elem_.at(icell);
    return {.index = index, .element = elements_[index]};
}

FemAssembler::ElementRef FemAssembler::boundary_element(size_t iface) const {
    size_t index = tab_face_elem_.at(iface);
    return {.index = index, .element = elements_[index]};
}

Point FemAssembler::reference_point(size_t ibas) const {
    return ref_points_[ibas];
}

std::vector<double> FemAssembler::local_vector(size_t ielem, const std::vector<double>& v) const {
    std::vector<double> ret;
    for (size_t ibas: tab_elem_basis_[ielem]) {
        ret.push_back(v[ibas]);
    }
    return ret;
}

std::vector<Vector> FemAssembler::local_vector(size_t ielem, const std::vector<double>& vx,
                                               const std::vector<double>& vy) const {

    std::vector<Vector> ret;
    for (size_t bas: tab_elem_basis_[ielem]) {
        ret.push_back({vx[bas], vy[bas], 0.0});
    }
    return ret;
}

std::vector<Vector> FemAssembler::local_vector(size_t ielem, const std::vector<double>& vx,
                                               const std::vector<double>& vy, const std::vector<double>& vz) const {

    std::vector<Vector> ret;
    for (size_t bas: tab_elem_basis_[ielem]) {
        ret.push_back({vx[bas], vy[bas], vz[bas]});
    }
    return ret;
}

std::vector<Vector> FemAssembler::local_vector(size_t ielem, const std::vector<Vector>& v) const {
    std::vector<Vector> ret;
    for (size_t bas: tab_elem_basis_[ielem]) {
        ret.push_back(v[bas]);
    }
    return ret;
}

void FemAssembler::add_to_global_matrix(size_t ielem, const std::vector<double>& local_matrix,
                                        std::vector<double>& global_csr_vals, double coef) const {
    for (size_t ival = 0; ival < local_matrix.size(); ++ival) {
        size_t a = tab_elem_csr_address_[ielem][ival];
        global_csr_vals[a] += coef * local_matrix[ival];
    }
}

void FemAssembler::add_to_global_vector(size_t ielem, const std::vector<double>& local_vector,
                                        std::vector<double>& global_vector, double coef) const {
    for (size_t i = 0; i < local_vector.size(); ++i) {
        size_t gi = tab_elem_basis_[ielem][i];
        global_vector[gi] += coef * local_vector[i];
    }
}

void FemAssembler::add_to_global_vector(size_t ielem, const std::vector<double>& local_matrix,
                                        const std::vector<double>& u, std::vector<double>& global_vector,
                                        double coef) const {

    size_t n = tab_elem_basis_[ielem].size();
    for (size_t i = 0; i < n; ++i) {
        size_t gi = tab_elem_basis_[ielem][i];
        for (size_t j = 0; j < n; ++j) {
            size_t gj = tab_elem_basis_[ielem][j];
            global_vector[gi] += coef * local_matrix[n * i + j] * u[gj];
        }
    }
}

const CsrStencil& FemAssembler::stencil() const {
    return stencil_;
}

CsrMatrix FemAssembler::zero_matrix() const {
    return CsrMatrix(stencil());
}

CsrMatrix FemAssembler::unit_matrix() const {
    CsrMatrix ret = zero_matrix();
    for (auto [d]: matrix_iter::v_diag(ret)) {
        d = 1.0;
    }
    return ret;
}

std::vector<double> FemAssembler::zero_vector() const {
    return std::vector<double>(n_bases(), 0.0);
}

const std::vector<size_t>& FemAssembler::tab_elem_basis(size_t ielem) const {
    return tab_elem_basis_[ielem];
}

void FemAssembler::add_boundary_element(size_t iface, const IGrid& grid, std::shared_ptr<const Quadrature> quadrature) {
    if (tab_face_elem_.find(iface) != tab_face_elem_.end()) {
        throw std::runtime_error(std::format("Boundary element for iface={} was already inserted", iface));
    }

    // 1. find near boundary cell
    auto [cell_minus, cell_plus] = grid.tab_face_cell(iface);
    size_t icell = (cell_minus == INVALID_INDEX) ? cell_plus : cell_minus;
    auto [ielem, el] = internal_element(icell);

    // 2. get face points
    std::vector<size_t> ipoints = grid.tab_face_point(iface);
    if (icell != cell_minus) {
        std::reverse(ipoints.begin(), ipoints.end());
    }
    std::vector<Point> points;
    points.reserve(ipoints.size());
    for (auto ipoint: ipoints) {
        points.push_back(grid.point(ipoint));
    }

    // 3. build boundary mapping
    std::shared_ptr<ICanonicBoundaryMap> bnd_map = el.geometry->build_boundary_map(points);

    // 4. build element geometry
    auto geom = std::make_shared<BoundaryElementGeometry>(el.geometry, bnd_map);

    // 5. build element shapes
    auto shape = std::make_shared<BoundaryElementShape>(el.shape, bnd_map);

    // 5. build shape to basis
    std::vector<size_t> elem_basis;
    for (size_t ishape: shape->internal_shapes()) {
        elem_basis.push_back(tab_elem_basis_[ielem][ishape]);
    }

    // 6. fill structures
    elements_.push_back(FemElement{.geometry = geom, .shape = shape, .quadrature = quadrature});

    tab_elem_basis_.push_back(std::move(elem_basis));

    tab_face_elem_.emplace(iface, elements_.size() - 1);

    tab_elem_csr_address_.push_back(build_csr_address(elements_.back(), tab_elem_basis_.back(), stencil_));
}
