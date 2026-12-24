# CODEMAP: mpifield

mpifield holds fields on the nodes of a uniform 1D, 2D or 3D grid, split over MPI ranks with
halo nodes, and moves values between the nodes and the markers of a particle code: the deposit
(scatter) of marker values onto the nodes and the gather (interpolation) of the field at the
markers, with B-spline weightings of degree 1 to 3, plus the edge (1-form), face and cell
weightings that go with them for charge-conserving schemes. It solves no field equation. It
builds on cunumpy (kernels, CPU/GPU arrays), mpiarray (distributed storage and halos),
mpiarray (also the `Grid` base class and its decomposition), simgeometry (shapes, in the tests and tutorials only), maybempi, methodcard (method cards)
and scope-profiler; plasma-plots draws `Field.plot`. Its users are picnic (its `Field` was moved
here; picnic's own Pyccel pushers import mpifield's inline cell functions), patchwork (block
kernels, `Splines`, `BlockGrid`, `bsplines`), beamtracer and byob (`Field` only).

## Layout

```
src/mpifield/
  __init__.py            public API: Field, Weighting, LINEAR/QUADRATIC/CUBIC, EdgeWeighting,
                         WHITNEY/QUADRATIC_EDGES/CUBIC_EDGES, Splines, splines, SPLINES,
                         CLAMPED_SPLINES, BlockGrid, Bounds, bsplines, prescribed fields
  field.py               Field: the distributed node field (1590 lines, the bulk of the package)
  weighting.py           Weighting (node deposit + gather), LINEAR, QUADRATIC, CUBIC; the kernel convention
  edges.py               EdgeWeighting (edge gather + path deposit), WHITNEY, QUADRATIC_EDGES, CUBIC_EDGES
  splines.py             Splines (nodes/edges/faces/cells of one degree), splines(), SPLINES, CLAMPED_SPLINES
  bsplines.py            clamped 1D B-splines: knots, evaluation, quadrature, mass matrices, incidence
  evaluate.py            Field -> xarray.DataArray (evaluate_field) and the plot (plot_field)
  line.py                LineGrid: sorted nodes with any spacing and the cell table of the *_line_1d kernels
  faces.py               FaceField: B on the faces of a uniform or graded grid from a vector potential
  prescribed.py          axial_potential, electric_field_from_potential (fixed E for test particles)
  _types.py              BlockGrid, Bounds, typing aliases
  _method_checks.py      SymPy rules and convergence problems of the method cards (for the tests)
  _profiling.py          PROFILE_TAGS = ("mpifield",), the opt-in scope-profiler tag
  kernels/
    __init__.py          KERNEL_PACKAGE = cunumpy.kernels.KernelPackage("mpifield")
    catalog.py           KERNEL_NAMES, KERNELS (KernelCatalog), METAL_KERNEL_NAMES, metal_kernel()
    <name>/              one folder per kernel: __init__.py, <name>_pyccel.py, <name>_numpy.py,
                         <name>_cuda.cu, and for some <name>_metal.py or <name>_c.c
    linear_cell*.{py,cuh}, quadratic_cell.{py,cuh}, spline_cell*.{py,cuh},
    spline_edges*.{py,cuh}, whitney_cell*.{py,cuh}, line_cell*.{py,cuh}, spline_forms.py
                         shared per-axis cell/weight arithmetic: *_pyccel.py inlined into the
                         Pyccel kernels, *.cuh included by the CUDA ones, *.py used by the NumPy ones
    _metal_grid.py       Metal (MLX) helpers: float32 cell header, scatter with float atomics
  tests/unit/            Field, weightings, edges, splines, clamped, density, evaluate, method cards
  tests/kernels/         catalog/Pyccel builds, CUDA emulated on the CPU, Metal, threaded and C scatters
  tests/parallel/        test_field_mpi.py: results independent of the number of ranks
examples/                01-18 example scripts (rendered as docs pages), mpi/deposit_on_ranks.py
tutorials/               notebooks: getting_started, gather_and_scatter, mpi_and_halos, kernels
docs/                    Astro/Starlight site; tools/examples.py renders examples/; hero.py; live demo
scripts/check_pypi_dependencies.py   CI check that main pulls max-models deps from PyPI
```

Kernel folders (46 in the catalog, plus 2 host-only): `gather_/scatter_` x `linear_`,
`quadratic_`, `spline_` x `1d/2d/3d`; `gather_edges_{1,2,3}d`, `deposit_paths_{1,2,3}d`
(Whitney); `gather_edges_spline_*`, `deposit_paths_spline_*` (degree 1-3 edges);
`gather_forms_spline_*`, `scatter_forms_spline_*` (faces and cells); `scatter_patches_1d/2d/3d`
(linear deposit into the flat node arrays of many patches from a finest-lattice patch map;
C++, Pyccel, NumPy, CUDA) and `gather_patches_1d/2d/3d` (its transpose, reading the same
arrays); `*_line_1d` (node and
edge kernels on a line of sorted nodes, their last arguments a `LineGrid.geometry`); and the host-only
`scatter_rows_2d`, `scatter_rows_3d` (C, Pyccel, NumPy; not in the catalog).

## Main objects

| Object | File | What it is | Key members |
|---|---|---|---|
| `Field` | `field.py` | An `mpiarray.grid.Grid` with an `mpiarray.DistributedArray` of shape `num_gridpoints + (num_components,)`; grid axes split over ranks with `num_ghost_points` halos, component axis never split | `__init__`, `on_grid`, `from_array`, `set_field_data`, `get_field_data`, `local`, `local_with_halos`, `to_numpy`, `fill_halos`, `exchange_halos`, `gather`, `scatter`, `deposit_density`, `node_volumes`, `block_grid`, `gradient`, `cross`/`dot`/`magnitude`, `smooth*`, `sum/mean/min/max`, `set_inside`, `evaluate`, `plot`, `export`/`load` |
| `Weighting` | `weighting.py` | Frozen dataclass: `scatter` and `gather` dicts `{ndim: kernel}`, `halo`, `degree`, `clamps` | `scatter_block`, `gather_block`, `scatter_kernel`, `gather_kernel` |
| `LINEAR`, `QUADRATIC`, `CUBIC` | `weighting.py` | Built-in node weightings, degree 1/2/3, halo 1/2/2. CUBIC runs the `*_spline_*` kernels with degree 3 (`_WithDegree`) | |
| `EdgeWeighting` | `edges.py` | Edge gather and path deposit on edge fields `num_nodes + (ndim,)` (line integrals) | `gather_block`, `deposit_paths_block`, `gradient_block` (discrete G), `divergence_block` (G^T) |
| `WHITNEY`, `QUADRATIC_EDGES`, `CUBIC_EDGES` | `edges.py` | Edge weightings of degree 1/2/3, each conserving the charge of the node weighting of the same degree | |
| `Splines`, `splines(p, clamped=False)` | `splines.py` | One degree's de Rham set: `nodes`, `edges`, `faces` (3D), `cells`; `halo`, `require_edges()` | `SPLINES`, `CLAMPED_SPLINES` dicts for p = 1..3 |
| `BlockGrid`, `Bounds` | `_types.py` | The grid of one stored block as kernels see it: `geometry = (*lower, *cell_size, *num_nodes, *periodic_code)`, `index` into `local_with_halos`, `clamped` | `BlockGrid.from_geometry` for plain arrays |
| `LineGrid` | `line.py` | A line of sorted nodes with any spacing, bounded or periodic, for the `*_line_1d` kernels | `from_nodes`, `geometry`, `num_cells`, `num_nodes` |
| `FaceField` | `faces.py` | The mean normal component of a field on every face, `num_nodes + (3,)`, with zero discrete divergence; plain arrays, no MPI | `from_vector_potential`, `component`, `centres`, `fluxes`, `divergence`, `lines` |
| `bsplines` | `bsplines.py` | Module of clamped 1D spline FE tools (NumPy/SciPy sparse) | `clamped_knots`, `num_functions`, `evaluate`, `quadrature`, `mass_matrix`, `incidence` |
| `KERNELS`, `metal_kernel` | `kernels/catalog.py` | Every kernel by name; the Metal version of one | |
| `axial_potential`, `electric_field_from_potential` | `prescribed.py` | Piecewise-linear potential table along one axis; E = -grad(phi) as a `Field` | |

## How it fits together

1. **Construction.** `Field(ndim, lower_bound, upper_bound, num_gridpoints, num_components,
   comm, num_ghost_points, domain_decomposition, periodic)` calls `Grid.__init__`
   (mpiarray) and allocates `mpa.zeros(layout=self._layout(...))`: halos on the grid axes
   only. `Field.on_grid(grid)` builds one from an mpiarray grid, split only when the grid's
   decomposition has more than one process (then `num_ghost_points=1` by default).
2. **Setting data.** `set_field_data` takes a scalar, a global array (each rank copies its
   own nodes), a `DistributedArray` with the same split, or an array of the stored block's
   shape. `set_inside(shape, value)` uses simgeometry's `contains_points`.
3. **Deposit.** `Field.scatter(positions, values, weighting=LINEAR)`:
   - checks the halo (`_check_halo`: a split field needs `num_ghost_points >= weighting.halo`);
   - fast path for float64 NumPy `(ndim, N)` / `(ncomp, N)` arrays: `_host_grid()` (cached
     `block_grid(cpu=True, inside_domain=True)`) and straight into
     `Weighting.scatter_block(positions, values, local_with_halos[grid.index], grid)`;
   - otherwise `_marker_positions`/`_marker_values` normalise shapes; CuPy arrays stay on the
     GPU (`block_grid(inside_domain=True)`), else everything is copied to the host and back;
   - `scatter_block` converts arrays with `cunumpy.kernels.as_kernel_array`, opens
     `kernel_output(field)` and calls `kernel(positions, values, buffer, *grid.geometry)`.
   Then, on a split field, the caller runs `exchange_halos()` (mpiarray `accumulate_halos`).
   `deposit_density` does scatter + exchange + division by `node_volumes()` in one call.
4. **Gather.** The caller first runs `fill_halos()` (mpiarray `update_halos`), then
   `Field.gather(positions, weighting)` returns `(ncomp, N)` via `Weighting.gather_block`,
   which calls `kernel(positions, field, result, *grid.geometry)`.
5. **Kernel dispatch.** Each kernel folder's `__init__.py` is
   `kernel = KERNEL_PACKAGE.from_folder(__name__)` (a `cunumpy.kernels.Kernel`). It runs the
   CUDA source for CuPy arrays and the Pyccel version for NumPy ones (compiled on first call,
   cached), or the NumPy version when Pyccel is missing or selected. A `<name>_c.c` (cunumpy's
   C host kernels) is taken for C-contiguous arrays where built. `weighting.py` wraps some
   kernels: `_scatter_linear_1d` loops over components (GPU: shared-memory grid, NumPy fallback
   when it does not fit), `_scatter_linear_2d`/`_scatter_linear_3d` route one-component host
   deposits to `scatter_rows_2d`/`scatter_rows_3d` when their C version is selected, and the
   3D linear kernels take the field as rows `(nx*ny*nz, ncomp)` (`_rows`). The linear kernels
   take float32 markers as they are (`_marker_dtype`); the others get float64 copies. Metal versions are
   not dispatched automatically: get them with `catalog.metal_kernel(name)`.
6. **Threading.** The Pyccel scatters split markers into contiguous chunks per OpenMP thread,
   each depositing into its own buffer (a band of x-rows/planes when markers are sorted by
   cell), summed in thread order: no atomics, reproducible per thread count. Below
   `MIN_PARALLEL_MARKERS` (20000) they run serially. CUDA uses atomic adds; Metal float32 atomics.
7. **Edges and splines.** Edge fields are plain arrays, not `Field`s: a code (patchwork,
   picnic's implicit movers) gets a `Splines` with `splines(p)`, and calls
   `shape.nodes.scatter_block`, `shape.edges.deposit_paths_block`, `shape.edges.gather_block`
   on its blocks with a `BlockGrid`. `EdgeWeighting.divergence_block` of the path deposit
   equals the change of the node deposit (charge conservation), tested in `test_edges.py`
   and `test_spline_edges.py`.
8. **Output.** `evaluate()` (`evaluate.py: evaluate_field`) returns an `xarray.DataArray` with
   dims `x, y, z` (and `component`), interpolating with xarray/SciPy for off-node coordinates;
   `plot()` (`plot_field`) draws it with plasma-plots; `export`/`load` write/read NetCDF
   (rank 0 writes).
9. **Arithmetic.** `+ - * / **`, comparisons and NumPy ufuncs (`__array_ufunc__`) act on the
   distributed data and return new fields; a one-component field broadcasts over a vector
   field's components (`_stretched`). Reductions are global over ranks.

## Where to look for ...

- Change the linear/quadratic deposit or gather arithmetic: the per-axis cell in
  `kernels/linear_cell_pyccel.py`, `linear_cell.cuh`, `linear_cell.py` (and `quadratic_cell.*`);
  all three must agree, `tests/kernels/test_cuda_emulated.py` compares them.
- Optimise one kernel on the CPU: `kernels/<name>/<name>_pyccel.py` (and `<name>_c.c` for
  `scatter_linear_1d`, `scatter_rows_2d`, `scatter_rows_3d`).
- Add a kernel: a new folder `kernels/<name>/` with `__init__.py` and the versions, add the
  name to `KERNEL_NAMES` in `kernels/catalog.py` (and the Metal exclusion list if needed).
- Add a weighting: `Weighting(name, scatter={...}, gather={...}, halo, degree)` in
  `weighting.py`; to pair it with edges, a `Splines` in `splines.py`.
- Degree 0 or higher-degree splines: `kernels/spline_cell*.{py,cuh}` (degrees 0-3), `SPLINES`
  in `splines.py` (only 1-3 there).
- Edge/Whitney and path deposit: `edges.py`, `kernels/whitney_cell*`, `kernels/spline_edges*`.
- Lines with cells of different widths: `line.py`, `kernels/line_cell*`, `kernels/*_line_1d/`.
- A divergence-free B from a vector potential: `faces.py`, `tests/unit/test_faces.py`.
- Faces and cells (2-forms, top form): `splines.py` (`_faces`, `_cells`), `kernels/spline_forms.py`,
  `kernels/{gather,scatter}_forms_spline_*`.
- Clamped knots / FEEC spaces: `bsplines.py`, `clamped_cell` in `kernels/spline_cell*.py`,
  `BlockGrid.from_geometry(clamped=...)`, `tests/unit/test_clamped.py`.
- Halo handling, block geometry under MPI: `Field.block_grid`, `_make_block_grid`,
  `fill_halos`, `exchange_halos` in `field.py`; mpiarray does the communication.
- Node volumes and densities: `Field.node_volumes`, `Field.deposit_density`.
- Smoothing filters: `Field.smooth`, `_smooth_with_halos`, `_convolve_axis`.
- Gradient: `Field.gradient` (gathers a split field first). Cross/dot/magnitude: same file.
- xarray output, plotting: `evaluate.py`; NetCDF: `Field.export`, `Field.load`.
- Prescribed potentials: `prescribed.py`.
- Metal kernels: `kernels/<name>/<name>_metal.py`, `kernels/_metal_grid.py`.
- Method cards (equations, assumptions, references attached with `@method`): decorators in
  `field.py`, `weighting.py`, `edges.py`, `splines.py`, the `kernels/*_cell.py` files; their
  checks in `_method_checks.py`.
- Profiling regions: `@sp.profile("mpifield.Field.<name>", tags=PROFILE_TAGS)` in `field.py`.

## Tests, examples and docs

- Tests live in the package, `src/mpifield/tests/` (`pytest` collects `src`):
  `unit/` (Field API, weightings, edges, spline edges and forms, clamped splines, density,
  evaluate, prescribed, periodic layout, profiling, method cards via
  `methodcard.testing.method_suite`, the PyPI dependency script), `kernels/` (catalog and
  Pyccel builds, CUDA kernels compiled as C++ with stubs and run on the CPU, Metal kernels,
  threaded scatter, C kernels), `parallel/test_field_mpi.py` (marked `mpi`; run with
  `mpiexec -n 2 python -m pytest --with-mpi`). CI runs serially and under `mpiexec -n 2` and
  `-n 4`, plus `examples/mpi/deposit_on_ranks.py` under MPI.
- `examples/NN_*.py`: scripts whose first docstring line is the docs title; `make docs-examples`
  (`docs/tools/examples.py`) runs them and publishes their plots.
- `tutorials/*.ipynb`: executed and converted into docs pages by starlight-notebooks
  (`make docs-notebooks`).
- `docs/`: hand-written pages under `docs/src/content/docs/` (getting started, development,
  `numerics/index.mdx`); the other Numerics pages are generated from the method cards; the API
  reference from the docstrings; `docs/src/components/mpifield_demo.py` is the Pyodide live demo.

## Conventions and gotchas

- Array layouts: positions `(ndim, N)` and per-marker values `(ncomp, N)` (component-major);
  fields `num_gridpoints + (ncomp,)`, C-contiguous; edge fields `num_nodes + (ndim,)`. Marker
  arrays may be row views with gaps (`storage[:, :n]`).
- Kernel argument convention: `scatter(positions, values, field, *geometry)` adds into
  `field`; `gather(positions, field, result, *geometry)` overwrites `result`; spline kernels
  take `degree` after the geometry. Exceptions: `scatter_linear_1d` takes one component
  (`(N,)`, `(nx,)`), the 3D linear kernels take rows `(nx*ny*nz, ncomp)`.
- `geometry` periodic codes: 0 bounded, 1 periodic, 2 clamped (clamped axes only for weightings
  with `clamps=True`; on a clamped axis an array of degree p has `num_nodes + p - 1` entries).
- On a periodic axis `num_gridpoints` nodes cover `num_gridpoints` cells (spacing
  `L / N`); on a bounded axis spacing is `L / (N - 1)`.
- With halos, the kernels see a bounded block: a periodic axis is periodic for the kernels
  only when unsplit (no halos). On a split periodic axis markers must already be wrapped into
  the domain. `inside_domain=True` leaves out halo nodes beyond a bounded wall.
- A marker whose values are all zero deposits nothing and its position is not read (it may be
  NaN): dead markers can stay in storage. The gather reads every position.
- Bounded edges: positions are clamped; the quadratic/cubic stencils fold onto the edge node,
  so the deposit keeps all charge and the gather extrapolates flat.
- Deposits do not divide by the cell volume; `deposit_density` does (half volume at bounded
  boundary nodes).
- Collective calls: `fill_halos`, `exchange_halos`, `deposit_density` on a split field,
  `gradient`, `get_value`, gathered reductions, `export`.
- Kernel builds: Pyccel compiles on the first host call into `MPIFIELD_KERNEL_CACHE`
  (default `~/.cache/mpifield/kernels`); `MPIFIELD_OPENMP=0` builds serial. CUDA headers are
  included as `"mpifield/kernels/<x>.cuh"`, relative to the source root. The wheel ships the
  `*.cuh`, `*.cu` and `*_c.c` sources (`package-data` in `pyproject.toml`).
- Metal computes in float32 (relative error about 1e-5) and is only for the linear and
  quadratic node kernels.
- The `*_pyccel.py` inline helpers (`linear_cell_pyccel.py`) have no local variables on
  purpose (Pyccel would share them between OpenMP threads) and use comparisons instead of
  `min`/`max`; `spline_cell_pyccel.py` is a plain function for the same reason.
- Profiling regions record nothing unless the application enables the tag:
  `scope_profiler.setup(enable_tags=["mpifield"])`.
- Units: none are imposed, except `prescribed.py` (potentials in V, positions in m).
