#ifndef __CFD_FEM_ASSEMBLER_HPP__
#define __CFD_FEM_ASSEMBLER_HPP__

#include "cfd/fem/fem_element.hpp"
#include "cfd/grid/i_grid.hpp"
#include "cfd/mat/csrmat.hpp"

namespace cfd {

struct FemAssembler {
    virtual ~FemAssembler() = default;

    FemAssembler(size_t n_bases, std::vector<FemElement> cell_elements,
                 std::vector<std::vector<size_t>> cell_shapes_to_basis, std::vector<size_t> tab_cell_elem = {});

    void add_boundary_element(size_t iface, const IGrid& grid, std::shared_ptr<const Quadrature> quadrature);

    size_t n_elements() const;
    size_t n_bases() const;

    struct ElementRef {
        size_t index;
        const FemElement& element;
    };
    ElementRef internal_element(size_t icell) const;
    ElementRef boundary_element(size_t iface) const;

    const CsrStencil& stencil() const;
    CsrMatrix zero_matrix() const;
    CsrMatrix unit_matrix() const;
    std::vector<double> zero_vector() const;

    const std::vector<size_t>& tab_elem_basis(size_t ielem) const;
    Point reference_point(size_t ibas) const;

    std::vector<double> local_vector(size_t ielem, const std::vector<double>& v) const;
    std::vector<Vector> local_vector(size_t ielem, const std::vector<double>& vx, const std::vector<double>& vy) const;
    std::vector<Vector> local_vector(size_t ielem, const std::vector<double>& vx, const std::vector<double>& vy,
                                     const std::vector<double>& vz) const;
    std::vector<Vector> local_vector(size_t ielem, const std::vector<Vector>& v) const;

    void add_to_global_vector(size_t ielem, const std::vector<double>& local_vector, std::vector<double>& global_vector,
                              double coef = 1.0) const;
    void add_to_global_vector(size_t ielem, const std::vector<double>& local_matrix, const std::vector<double>& u,
                              std::vector<double>& global_vector, double coef = 1.0) const;
    void add_to_global_matrix(size_t ielem, const std::vector<double>& local_matrix,
                              std::vector<double>& global_csr_vals, double coef = 1.0) const;

protected:
    std::vector<FemElement> elements_;
    std::vector<std::vector<size_t>> tab_elem_basis_;

    std::vector<std::vector<size_t>> tab_elem_csr_address_;
    std::vector<Point> ref_points_;
    std::vector<size_t> tab_cell_elem_;
    std::map<size_t, size_t> tab_face_elem_;

    CsrStencil stencil_;
};

} // namespace cfd
#endif
