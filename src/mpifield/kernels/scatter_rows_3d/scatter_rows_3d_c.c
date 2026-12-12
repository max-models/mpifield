/* The C version (CPU) of the scatter_rows_3d kernel: see scatter_rows_3d_pyccel.py.
 *
 * With one OpenMP thread the markers are deposited straight into the field; with more,
 * each thread deposits a contiguous share of them into its own zeroed grid and the grids
 * are summed into the field (no atomics; the order of the sum, hence the last bits,
 * depends on the number of threads). The weights of the two nodes along z share one
 * factor: w * (gz * v) instead of w * gz * v (round-off; a build with -march=native fuses
 * multiply-adds too).
 *
 * Where the grid's node indices fit in 32 bits (`deposit_i32`), the markers go in blocks
 * of SUB, in two vector passes (AVX2 has no double-to-int64 conversion, so the 64-bit
 * version stays scalar): each marker's cell, node offsets and eight weights. Sorted
 * markers come in runs of one cell; the weights of a run are summed, four markers at a
 * time in vector lanes, and added to its eight nodes once (the sums change the order of
 * the additions: round-off). A block whose runs are short (more than one cell change in
 * four markers) adds each marker to its nodes instead, and the next RETRY - 1 blocks go
 * through the 64-bit version, which is faster on markers out of cell order; then the
 * runs are tried again. The 64-bit version (`deposit_i64`) also takes the grids too large
 * for 32-bit indices.
 */
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* GCC keeps floating-point comparisons out of vectorised selects unless it may assume
 * that the code never reads the floating-point exception flags (Clang assumes that by
 * default). The results do not change. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-trapping-math")
#endif

static inline double wrapped(double rel, int64_t num, int64_t periodic) {
    const double n = (double)num;
    if (periodic == 0 || (rel >= 0.0 && rel < n)) return rel;
    return rel - n * floor(rel / n);
}

static inline int64_t left_of(double rel, int64_t last) {
    const int64_t i = (int64_t)rel;
    return i < 0 ? 0 : (i > last ? last : i);
}

static inline int64_t right_of(int64_t left, int64_t num) {
    return left + 1 == num ? 0 : left + 1;
}

static inline double fraction(double rel, int64_t left) {
    const double f = rel - (double)left;
    return f < 0.0 ? 0.0 : (f > 1.0 ? 1.0 : f);
}

/* Two neighbouring nodes along z in one 16-byte add (SSE2 on x86, NEON on Arm): half
 * the loads and stores of the scalar adds, and half the products. */
typedef double pair_t __attribute__((vector_size(16)));

static inline void add_pair(double *node, pair_t add) {
    pair_t sum;
    __builtin_memcpy(&sum, node, sizeof sum);
    sum += add;
    __builtin_memcpy(node, &sum, sizeof sum);
}

static void deposit_i64(int64_t first, int64_t last, const double *restrict px,
                    const double *restrict py, const double *restrict pz,
                    const double *restrict values, double *restrict field,
                    double lower_x, double lower_y, double lower_z,
                    double ix, double iy, double iz, int64_t num_x, int64_t num_y,
                    int64_t num_z, int64_t periodic_x, int64_t periodic_y,
                    int64_t periodic_z) {
    const int64_t last_x = num_x - 2 + periodic_x, last_y = num_y - 2 + periodic_y;
    const int64_t last_z = num_z - 2 + periodic_z;
    for (int64_t m = first; m < last; ++m) {
        const double v = values[m];
        if (v == 0.0) continue;
        const double rx = wrapped((px[m] - lower_x) * ix, num_x, periodic_x);
        const int64_t il = left_of(rx, last_x);
        const double fx = fraction(rx, il);
        const int64_t ir = right_of(il, num_x);
        const double ry = wrapped((py[m] - lower_y) * iy, num_y, periodic_y);
        const int64_t jl = left_of(ry, last_y);
        const double fy = fraction(ry, jl);
        const int64_t jr = right_of(jl, num_y);
        const double rz = wrapped((pz[m] - lower_z) * iz, num_z, periodic_z);
        const int64_t kl = left_of(rz, last_z);
        const double fz = fraction(rz, kl);
        const int64_t kr = right_of(kl, num_z);
        const double gx = 1.0 - fx, gy = 1.0 - fy, gz = 1.0 - fz;
        const double w00 = gx * gy, w01 = gx * fy, w10 = fx * gy, w11 = fx * fy;
        const int64_t r00 = (il * num_y + jl) * num_z, r01 = (il * num_y + jr) * num_z;
        const int64_t r10 = (ir * num_y + jl) * num_z, r11 = (ir * num_y + jr) * num_z;
        if (kr == kl + 1) {
            const pair_t along = {gz * v, fz * v};
            add_pair(field + r00 + kl, w00 * along);
            add_pair(field + r01 + kl, w01 * along);
            add_pair(field + r10 + kl, w10 * along);
            add_pair(field + r11 + kl, w11 * along);
        } else {
            /* the periodic wrap along z: the upper node is the first one */
            field[r00 + kl] += w00 * gz * v;
            field[r00 + kr] += w00 * fz * v;
            field[r01 + kl] += w01 * gz * v;
            field[r01 + kr] += w01 * fz * v;
            field[r10 + kl] += w10 * gz * v;
            field[r10 + kr] += w10 * fz * v;
            field[r11 + kl] += w11 * gz * v;
            field[r11 + kr] += w11 * fz * v;
        }
    }
}

#define SUB 256
#define RETRY 32
#define PAD (SUB + 24) /* rows not 4 kB apart: no false store-to-load aliasing */

typedef double v4d __attribute__((vector_size(32)));

/* A run of markers in one cell: its eight sums, from the scalar adds and the four
 * lanes of the vector ones, added to its nodes; the sums reset. */
static inline void flush(double *restrict field, double acc[8], v4d lanes[8],
                         const int32_t node[8]) {
    for (int j = 0; j < 8; ++j) {
        const v4d l = lanes[j];
        field[node[j]] += acc[j] + ((l[0] + l[1]) + (l[2] + l[3]));
        acc[j] = 0.0;
        lanes[j] = (v4d){0.0, 0.0, 0.0, 0.0};
    }
}

/* A coordinate relative to the grid in cells, wrapped on a periodic axis: shifted by
 * whole periods, `period` being n there and 0 on other axes. The shift is zero inside
 * the axis, so it needs no select; it multiplies by 1 / n, as a vector division is slow,
 * which moves a position within round-off of a multiple of the period to the other side
 * of it (node n - 1 with fraction 1 instead of node 0 with fraction 0, or the reverse):
 * the same deposit to round-off. Then its left node, clamped as a double between -1 and
 * the last before the conversion to 32 bits and above 0 as an integer, and the fraction.
 * The selects are written as x86's min and max (`a < b ? a : b`), one instruction each;
 * a NaN gives the last node and fraction 0. */
static inline double cell_of(double rel, double period, double inverse_n, double last,
                             int32_t *left) {
    rel -= period * floor(rel * inverse_n);
    double c = rel < last ? rel : last;
    c = c > -1.0 ? c : -1.0;
    int32_t i = (int32_t)c;
    i = i > 0 ? i : 0;
    *left = i;
    double f = rel - (double)i;
    f = f > 0.0 ? f : 0.0;
    return f < 1.0 ? f : 1.0;
}

static void deposit_i32(int64_t first, int64_t last, const double *restrict px,
                        const double *restrict py, const double *restrict pz,
                        const double *restrict values, double *restrict field,
                        double lower_x, double lower_y, double lower_z,
                        double ix, double iy, double iz, int64_t num_x, int64_t num_y,
                        int64_t num_z, int64_t periodic_x, int64_t periodic_y,
                        int64_t periodic_z) {
    const double lx = (double)(num_x - 2 + periodic_x), ly = (double)(num_y - 2 + periodic_y);
    const double lz = (double)(num_z - 2 + periodic_z);
    const double inx = 1.0 / (double)num_x, iny = 1.0 / (double)num_y;
    const double inz = 1.0 / (double)num_z;
    const double tx = periodic_x ? (double)num_x : 0.0, ty = periodic_y ? (double)num_y : 0.0;
    const double tz = periodic_z ? (double)num_z : 0.0;
    const int32_t sx = (int32_t)num_x, sy = (int32_t)num_y, sz = (int32_t)num_z;
    int32_t key[PAD], a00[PAD], a01[PAD], a10[PAD], a11[PAD], ckl[PAD], ckr[PAD];
    double w[8][PAD], fx[PAD], fy[PAD], fz[PAD];
    double acc[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    v4d lanes[8] = {{0.0}};
    int32_t run = -1, run_node[8] = {0};
    /* After a block whose runs were too short to sum, the next RETRY - 1 blocks go
     * through the scalar version in one call (block by block it is slower), then the
     * summing is tried again. */
    int scalar = 0;
    for (int64_t start = first; start < last; start += SUB) {
        if (scalar) {
            const int64_t end = last - start < (RETRY - 1) * SUB ? last
                                                                 : start + (RETRY - 1) * SUB;
            deposit_i64(start, end, px, py, pz, values, field, lower_x, lower_y, lower_z, ix,
                        iy, iz, num_x, num_y, num_z, periodic_x, periodic_y, periodic_z);
            scalar = 0;
            start = end;
            if (start >= last) break;
        }
        const int count = last - start < SUB ? (int)(last - start) : SUB;
        const double *restrict bx = px + start, *restrict by = py + start;
        const double *restrict bz = pz + start, *restrict bv = values + start;
        /* two vector passes, cells then weights: faster than one loop (3.3 against
         * 3.8 ns per sorted marker on an Arrow Lake core) */
        #pragma omp simd
        for (int i = 0; i < count; ++i) {
            int32_t il, jl, kl;
            fx[i] = cell_of((bx[i] - lower_x) * ix, tx, inx, lx, &il);
            fy[i] = cell_of((by[i] - lower_y) * iy, ty, iny, ly, &jl);
            fz[i] = cell_of((bz[i] - lower_z) * iz, tz, inz, lz, &kl);
            const int32_t ir = il + 1 == sx ? 0 : il + 1, jr = jl + 1 == sy ? 0 : jl + 1;
            const int32_t kr = kl + 1 == sz ? 0 : kl + 1;
            a00[i] = (il * sy + jl) * sz;
            a01[i] = (il * sy + jr) * sz;
            a10[i] = (ir * sy + jl) * sz;
            a11[i] = (ir * sy + jr) * sz;
            ckl[i] = kl;
            ckr[i] = kr;
            key[i] = (a00[i] + kl) | -(int32_t)(bv[i] == 0.0); /* -1: skip */
        }
        int breaks = 0; /* cell changes between live neighbours */
        #pragma omp simd reduction(+ : breaks)
        for (int i = 1; i < count; ++i)
            breaks += (key[i] != key[i - 1]) & (key[i] >= 0) & (key[i - 1] >= 0);
        #pragma omp simd
        for (int i = 0; i < count; ++i) {
            const double v = bv[i];
            const double gx = 1.0 - fx[i], gy = 1.0 - fy[i];
            const double az = (1.0 - fz[i]) * v, bzv = fz[i] * v;
            const double w00 = gx * gy, w01 = gx * fy[i], w10 = fx[i] * gy;
            const double w11 = fx[i] * fy[i];
            w[0][i] = w00 * az;
            w[1][i] = w00 * bzv;
            w[2][i] = w01 * az;
            w[3][i] = w01 * bzv;
            w[4][i] = w10 * az;
            w[5][i] = w10 * bzv;
            w[6][i] = w11 * az;
            w[7][i] = w11 * bzv;
        }
        if (4 * breaks > count) {
            scalar = 1;
            /* short runs: each marker straight into its eight nodes, as the 64-bit
             * version does, but from the weights above; the open run first */
            if (run >= 0) flush(field, acc, lanes, run_node);
            run = -1;
            for (int i = 0; i < count; ++i) {
                if (key[i] < 0) continue;
                const int32_t kl = ckl[i], kr = ckr[i];
                double *f00 = field + a00[i], *f01 = field + a01[i];
                double *f10 = field + a10[i], *f11 = field + a11[i];
                f00[kl] += w[0][i];
                f00[kr] += w[1][i];
                f01[kl] += w[2][i];
                f01[kr] += w[3][i];
                f10[kl] += w[4][i];
                f10[kr] += w[5][i];
                f11[kl] += w[6][i];
                f11[kr] += w[7][i];
            }
            continue;
        }
        int i = 0;
        while (i < count) {
            /* four markers of the current run: one vector add per node */
            if (run >= 0 && i + 4 <= count && key[i] == run && key[i + 3] == run
                && key[i + 1] == run && key[i + 2] == run) {
                for (int j = 0; j < 8; ++j) {
                    v4d add;
                    memcpy(&add, &w[j][i], sizeof add);
                    lanes[j] += add;
                }
                i += 4;
                continue;
            }
            const int32_t k = key[i];
            if (k >= 0) { /* a zero value deposits nothing */
                if (k != run) {
                    if (run >= 0) flush(field, acc, lanes, run_node);
                    run = k;
                    run_node[0] = a00[i] + ckl[i];
                    run_node[1] = a00[i] + ckr[i];
                    run_node[2] = a01[i] + ckl[i];
                    run_node[3] = a01[i] + ckr[i];
                    run_node[4] = a10[i] + ckl[i];
                    run_node[5] = a10[i] + ckr[i];
                    run_node[6] = a11[i] + ckl[i];
                    run_node[7] = a11[i] + ckr[i];
                }
                for (int j = 0; j < 8; ++j) acc[j] += w[j][i];
            }
            ++i;
        }
    }
    if (run >= 0) flush(field, acc, lanes, run_node);
}

/* The 32-bit version where every node index fits, the 64-bit one otherwise. */
static void deposit(int64_t first, int64_t last, const double *restrict px,
                    const double *restrict py, const double *restrict pz,
                    const double *restrict values, double *restrict field,
                    double lower_x, double lower_y, double lower_z,
                    double ix, double iy, double iz, int64_t num_x, int64_t num_y,
                    int64_t num_z, int64_t periodic_x, int64_t periodic_y,
                    int64_t periodic_z) {
    const int64_t most = INT32_MAX;
    const int fits = num_x <= most && num_y <= most && num_z <= most
                     && num_x * num_y <= most && num_x * num_y * num_z <= most;
    (fits ? deposit_i32 : deposit_i64)(first, last, px, py, pz, values, field, lower_x,
                                       lower_y, lower_z, ix, iy, iz, num_x, num_y,
                                       num_z, periodic_x, periodic_y, periodic_z);
}

void scatter_rows_3d(
    double *px, const int64_t *px_shape, double *py, const int64_t *py_shape,
    double *pz, const int64_t *pz_shape, double *values, const int64_t *values_shape,
    double *field, const int64_t *field_shape,
    double lower_x, double lower_y, double lower_z,
    double cell_size_x, double cell_size_y, double cell_size_z,
    int64_t num_x, int64_t num_y, int64_t num_z,
    int64_t periodic_x, int64_t periodic_y, int64_t periodic_z) {
    (void)py_shape; (void)pz_shape; (void)values_shape;
    const int64_t n = px_shape[0], nodes = field_shape[0];
    const double ix = 1.0 / cell_size_x, iy = 1.0 / cell_size_y, iz = 1.0 / cell_size_z;
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    /* a grid per thread pays only with many markers per node */
    if (threads == 1 || n < 20000 || n < nodes) {
        deposit(0, n, px, py, pz, values, field, lower_x, lower_y, lower_z, ix, iy, iz,
                num_x, num_y, num_z, periodic_x, periodic_y, periodic_z);
        return;
    }
    double *grids = calloc((size_t)threads * (size_t)nodes, sizeof(double));
    if (grids == NULL) {
        deposit(0, n, px, py, pz, values, field, lower_x, lower_y, lower_z, ix, iy, iz,
                num_x, num_y, num_z, periodic_x, periodic_y, periodic_z);
        return;
    }
    const int64_t share = (n + threads - 1) / threads;
    #pragma omp parallel num_threads(threads)
    {
        int t = 0;
#ifdef _OPENMP
        t = omp_get_thread_num();
#endif
        const int64_t first = t * share < n ? t * share : n;
        const int64_t last = first + share < n ? first + share : n;
        deposit(first, last, px, py, pz, values, grids + (size_t)t * nodes, lower_x,
                lower_y, lower_z, ix, iy, iz, num_x, num_y, num_z, periodic_x,
                periodic_y, periodic_z);
        #pragma omp barrier
        #pragma omp for schedule(static)
        for (int64_t node = 0; node < nodes; ++node) {
            double total = field[node];
            for (int k = 0; k < threads; ++k) total += grids[(size_t)k * nodes + node];
            field[node] = total;
        }
    }
    free(grids);
}
