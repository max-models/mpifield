// The CUDA version (GPU) of the scatter_linear_2d kernel; scatter_linear_2d_pyccel.py next to this
// file is the Pyccel version (CPU), with the same arguments.  Loaded by
// mpifield.kernels.catalog: one thread per marker.
//
// Bilinear deposit of values (components, N) at positions (2, N) onto field
// (nx, ny, components), with atomic adds.
//
// Markers stored in cell order (or just clustered) put all 32 lanes of a warp in
// the same cell, and their atomic adds to the same four nodes then serialize.  The
// lanes of a warp that share a cell therefore add their contributions with warp
// shuffles, and the first of them adds the sum to the field: one set of atomics per
// cell and warp instead of per marker.  A marker whose values are all zero deposits
// nothing and its position is not read (a dead marker may have any position).

#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "mpifield/kernels/linear_cell.cuh"

extern "C" __global__
void scatter_linear_2d(
    Array2D<double> positions,
    Array2D<double> values,
    Array3D<double> field,
    double lower_x,
    double lower_y,
    double cell_size_x,
    double cell_size_y,
    int num_x,
    int num_y,
    int periodic_x,
    int periodic_y
) {
    // no early return: every lane of the warp takes part in the warp operations
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    const long long num_components = values.shape[0];
    bool alive = false;
    if (marker < positions.shape[1]) {
        for (long long c = 0; c < num_components; ++c) alive |= values(c, marker) != 0.0;
    }
    int i_left = 0, i_right = 0, j_left = 0, j_right = 0;
    double w_ll = 0.0, w_lr = 0.0, w_ul = 0.0, w_ur = 0.0;
    long long cell = -1;  // the same cell, the same four nodes
    if (alive) {
        double fx, fy;
        mpifield_linear_cell((positions(0, marker) - lower_x) / cell_size_x, num_x,
                             periodic_x, &i_left, &i_right, &fx);
        mpifield_linear_cell((positions(1, marker) - lower_y) / cell_size_y, num_y,
                             periodic_y, &j_left, &j_right, &fy);
        w_ll = (1.0 - fx) * (1.0 - fy);
        w_lr = fx * (1.0 - fy);
        w_ul = (1.0 - fx) * fy;
        w_ur = fx * fy;
        cell = (long long)i_left * num_y + j_left;
    }
    const unsigned group = __match_any_sync(0xffffffffu, (unsigned long long)cell);
    const int lane = threadIdx.x & 31;
    const bool leader = (__ffs(group) - 1) == lane;
    for (long long c = 0; c < num_components; ++c) {
        const double value = alive ? values(c, marker) : 0.0;
        const double own_ll = w_ll * value, own_lr = w_lr * value;
        const double own_ul = w_ul * value, own_ur = w_ur * value;
        double sum_ll = own_ll, sum_lr = own_lr, sum_ul = own_ul, sum_ur = own_ur;
        if (group == 0xffffffffu) {  // the whole warp in one cell: a butterfly sum (uniform)
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum_ll += __shfl_xor_sync(group, sum_ll, offset);
                sum_lr += __shfl_xor_sync(group, sum_lr, offset);
                sum_ul += __shfl_xor_sync(group, sum_ul, offset);
                sum_ur += __shfl_xor_sync(group, sum_ur, offset);
            }
        } else {
            sum_ll = sum_lr = sum_ul = sum_ur = 0.0;
            for (unsigned rest = group; rest; rest &= rest - 1) {
                const int source = __ffs(rest) - 1;
                sum_ll += __shfl_sync(group, own_ll, source);
                sum_lr += __shfl_sync(group, own_lr, source);
                sum_ul += __shfl_sync(group, own_ul, source);
                sum_ur += __shfl_sync(group, own_ur, source);
            }
        }
        if (leader && cell >= 0) {
            cunumpy_atomic_add(&field(i_left, j_left, c), sum_ll);
            cunumpy_atomic_add(&field(i_right, j_left, c), sum_lr);
            cunumpy_atomic_add(&field(i_left, j_right, c), sum_ul);
            cunumpy_atomic_add(&field(i_right, j_right, c), sum_ur);
        }
    }
}
