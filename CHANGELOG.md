# Changelog

All notable changes to `reactiontools` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows [semantic versioning](https://semver.org/spec/v2.0.0.html): within a
major version, anything exported from the top-level `reactiontools` namespace
keeps its name and its meaning.

## [Unreleased]

### Removed

- The `docs` extra, which nothing used. The documentation builds from
  `docs/requirements.txt`.

### Fixed

- **Parallel and threaded bands work on ASE 3.30.** That release asks a band's
  endpoints for their forces on every step, which the fixed-energy calculator
  pinning them did not provide, so `prepare_parallel_neb`,
  `prepare_threaded_neb` and `restart_parallel_neb` all raised
  `PropertyNotImplementedError`. The endpoints now answer that their forces are
  unknown; none are written to the trajectory, as before.
- **`summarise_neb` and `plot_neb` no longer flatten a band whose images share
  one calculator.** A shared calculator holds only the last result it computed,
  and that one energy was reported for every image, giving a barrier of zero.
  Those images are now evaluated individually.
- `prepare_neb` raises the same `ValueError` as the parallel and threaded
  builders when asked for fewer than three images, rather than an `IndexError`
  from inside ASE.
- **Plots land where they are told to.** `plot_neb`, `plot_irc`, `plot_plumed`
  and `plot_plumed_multi` ignored `ax` unless `fig` came with it, and the
  `plot_fes_*` functions ignored `fig` unless `ax` did; both drew on a new
  figure instead. Either is now enough on its own.
- `plot_fes` and `plot_plumed_fes` honour `shift_min_to_zero=False`, and
  `plot_fes` and `plot_fes_path` no longer label energies of an unknown unit as
  kJ/mol. The surface was being prepared twice, the second time with defaults.
- A surface written by `run_opes_reweighting(blocks=...)` is read back as the
  1-D profile it is. Its `uncertainty` column was taken for the energy of a 2-D
  surface.
- `summarise_fes(temperature=...)` raises `ValueError` for a basin holding a
  single grid point, rather than reporting an infinite `delta_f`, and
  `FES.slice_at` refuses a transposed (`indexing="ij"`) grid rather than cutting
  it at the wrong value.
- `plot_plumed_multi`, `plot_temperature` and `plot_total_energy` raise
  `ValueError` when given the wrong number of labels. The datasets left over
  were silently not drawn.
- `plot_fes_2d` shows the label given for a single panel, and a figure can be
  saved under a stem containing a dot, such as `fes_0.05eV`.
- `run_opes_fes` and `run_opes_reweighting` accept negative bounds for a 2-D
  grid, and symbolic ones such as `"-pi"`. The bundled scripts took them for
  missing values and exited, as did the command `plumed_input_2pt_2d` returns
  with `f_opes=True`.
- **The `plumed_input_*` builders size their defaults for `units="ase"`.** The
  spring constants of the walls and the steered restraint, and the wall and
  `LAMBDA` of `plumed_input_neb_path`, were written into an eV and angstrom
  script with the values they have in kJ/mol and nanometres, so a
  donor-acceptor wall was 9,600 times too stiff and a pull 96 times. They now
  mean the same physical strength in both. Scripts in the default
  `units="plumed"`, and any value passed explicitly, are unchanged.
- The same builders measure a periodic `ase.Atoms` to the nearest image. A
  hydrogen bond across a cell boundary sized its walls from the cell instead.
- **`orca_gold_standard` names a fitting basis.** With `aux_basis=None` the
  RI-MP2 and DLPNO-CCSD(T) stages were given none, on the belief that ORCA
  would choose, and it does not. Each orbital basis is now paired with its own
  `/C` set.
- **`orca_gold_standard(reuse=True)` no longer returns another job's energies.**
  Any finished stage in the directory was read back, whatever molecule, charge,
  solvent or method it had been run with. It now raises `ValueError` saying what
  differs, and leaves the finished output alone. Changing `n_procs` or
  `maxcore` is still fine.
- Saddle searches ask ORCA for a numerical starting Hessian where the method has
  no analytic one: wB97M-V in `orca_calculator` (`recalc_hess` and the `irc`
  task included) and native xTB in `orca_gold_standard`.
- `orca_gold_standard` reports the imaginary modes of the final structure only,
  not also those of a Hessian printed earlier in the same output, and
  `orca_calc_preset` puts `blocks_extra` on a line of its own.
- **`convert_xyz_to_plumed_ref` refuses a path that does not fit its
  template.** With the wrong `atom_line`, or frames with too many atoms, it
  wrote a reference with atoms missing (for a template written by ASE and the
  default `atom_line`, all of them) and reported nothing. It now raises
  `ValueError` before writing, and reads files with blank lines between frames.
- `estimate_path_lambda(length_unit="A")` warns about the same paths as `"nm"`,
  and `read_xyz` refuses an atom with fewer than three coordinates.
- The interior images of a new band no longer inherit `info["converged"]` from
  the relaxed end state they were copied from. A band read back from its
  trajectory claimed to have converged whether it had or not.
- `optimise_ts` prints its starting energy to three decimals rather than three
  significant figures, and `seed_minima_from_ts` counts the relaxations that
  are left when one fails.
- `plumed_calculator` puts the original calculator back when PLUMED rejects its
  input, not only once the block has been entered.
- The source distribution carries what its tests import, so they can be run from
  it.

## [1.1.0] — 2026-10-07

### Added

- **The saddle-point searches are part of the package.** `optimise_ts`,
  `optimise_irc` and `sella_ts_search` are built on the new `tools_sella`, and
  need nothing installed alongside — the separate
  `pip install git+https://github.com/LouieSlocombe/sella.git` step is gone,
  along with the `ImportError` those three used to raise without it. `Sella`,
  `IRC`, `Internals` and `Constraints` are exported at the top level. Derived
  from [Sella](https://github.com/zadorlab/sella) by Eric Hermes and
  contributors; keep citing `hermes2022sella` for it. The fork these workflows
  are built against is not on PyPI, and a `name @ git+...` requirement would
  have kept this package off PyPI too, which is why it lives here.
- `tests/test_sella.py` — the upstream Sella suite, brought across with the
  module it exercises.

### Changed

- **The distribution is now `MIT AND LGPL-3.0-or-later`, not MIT.**
  `reactiontools/tools_sella.py` is licensed under the GNU Lesser General Public
  License v3 or later, as the code it derives from is: copyright Sandia National
  Laboratories (NTESS) under US Government contract DE-NA0003525. Everything
  else stays MIT. `LICENSE` records which is which, and the licence text ships
  in the new `LICENSE.LGPL` and `LICENSE.GPL`. You may modify that module and
  relink it against the rest of the package under the LGPL; the changes already
  made relative to upstream are listed at the top of the file.
- **Sella's internal coordinates and derivatives use NumPy.** The bundled
  implementation supports saddle-point searches and IRCs without JAX or a
  compilation cache, using the package's existing scientific dependencies.
- **Custom coordinates from `make_internal` fall back to finite differences.**
  Automatic differentiation used to differentiate whatever scalar function was
  handed to it exactly. Without JAX, a coordinate built without `jac` takes its
  gradient from a fourth-order stencil, and one built without `hess`
  differentiates that gradient again. The result is close but no longer exact —
  for a smooth coordinate, of order `1e-12` relative on the gradient and `1e-9`
  on the Hessian, which is well inside what a quasi-Newton search tolerates.
  Pass `jac` and `hess` to keep analytic derivatives. The built-in coordinates
  are unaffected: bonds, angles, dihedrals, translations and displacements all
  carry their own closed forms. `use_jit` is still accepted and now does
  nothing, since there is no longer anything to compile.
- `tools_sella` and `tools_geodesic` record the fork and commit they were
  vendored from, so the claim that they stay diffable against upstream can
  actually be checked and the modules re-synced.
- `tools_sella` defines `__all__` — `Sella`, `IRC`, `Internals`, `Constraints`
  — so its API page no longer hand-maintains that list.
- Two pieces of dead code are gone from `tools_sella`: `_rotation_3axis_hvp`
  and its jitted wrapper, which nothing called and which referenced an
  undefined name, so calling them could only have raised `NameError`; and the
  `ase.utils.basestring` import, which ASE still defines as `basestring = str`
  for the sake of Python 2.
- Upstream Sella's three Cython extension modules are not built here.
  `force_match` was unreferenced, `utilities.blas` existed only to serve
  `utilities.math` at the C level, and of `utilities.math` only
  `modified_gram_schmidt` was ever called from Python — it is reimplemented in
  NumPy. `reactiontools` therefore remains a pure-Python `py3-none-any` wheel
  with no build step, and `pseudo_inverse`, which nothing used, is gone.

### Fixed

- **`geodesic_interpolate` no longer accepts end states that describe
  different atoms.** The coordinates carry no record of which atom is which, so
  two structures built separately — the usual way to get a product — were
  interpolated between position by position whatever their symbols said. A
  reordered product gave a path to something that was not the product, with no
  error; a product with a different number of atoms gave an inhomogeneous-array
  message from NumPy. Both now raise `ValueError` naming the first frame and
  atom that disagree. This guards `prepare_neb`, `quick_guess_path`,
  `quick_guess_ts` and `seed_product_from_ts`.
- **`sella_ts_search` reports a search that ran out of steps.** It records
  `info["converged"]` and warns `ConvergenceWarning`, as `optimise_ts` and
  `optimise_irc` already did and as the package promises of every optimiser; it
  takes `raise_on_unconverged` for a `ConvergenceError` instead. The flag Sella
  returned was being discarded, so an unconverged saddle came back looking like
  any other — at ORCA gradient prices, usually not noticed until the frequency
  job.
- `prepare_neb(geo_int=True)` hands `geodesic_interpolate` the two end states
  rather than a band already padded to `n_images` with copies of the reactant.
  The padding is what ASE's own `interpolate()` needs, but it left
  `redistribute` with a path that was already the right length, so its
  bisection never ran and the smoothing started from interior images all
  sitting on the reactant. `quick_guess_path` always called it the other way.

### Removed

- `jax` and `jaxlib` runtime dependencies, compilation-cache configuration,
  JAX-specific warning suppression and documentation mocks.
- `build_tools/editable_repos.sh`. Sella was the last of the git dependencies
  it cloned and installed editable, so the installers no longer clone anything
  but `reactiontools` itself; the clone helper they still use moved to
  `build_tools/clone_repo.sh`.

## [1.0.0] — 2026-09-18

First public release. Versions before this one were developed in the open but
never tagged, so everything the package does arrives here at once.

### Added

- `tools_reaction` — build, relax and post-process nudged elastic bands:
  `prepare_neb` / `optimise_neb` with IDPP or geodesic interpolation and the
  climbing image, `restart_neb` to continue a band that has already been
  relaxed, `prepare_parallel_neb` and `prepare_threaded_neb` to spread the
  images over socket or file-based calculators, `optimise_ts` to refine the top
  of a band into a true saddle point with Sella, `optimise_irc` to follow the
  intrinsic reaction coordinate away from it, and `summarise_neb` for the
  forward barrier, reverse barrier and reaction energy.
- `tools_geodesic` — the interpolation `prepare_neb(geo_int=True)`,
  `quick_guess_path` and `quick_guess_ts` are built on. `geodesic_interpolate`
  takes two end states, or more, to a path that is short in a metric of scaled
  inter-atomic distances rather than in Cartesian space, so atoms do not run
  through each other on the way across; `redistribute` and `Geodesic` are the
  two stages it runs, and the scalers that set the metric are exported too.
- `tools_geometry` — build end states: `swap_bonding_configuration` to move
  protons across their hydrogen bonds, `flip_and_face_bases` for stacked
  dimers, and `seed_product_from_ts` / `seed_minima_from_ts` to find the minima
  either side of a saddle point. Also `kabsch_transform`, `align_atom_sets` and
  `atom_set_rmsd` for superposing two structures.
- `tools_orca` — ORCA calculators from named presets, from xTB and "3c"
  screening up to compound CCSD(T)/CBS `orca_gold_standard` energies, plus
  `orca_optimise_atoms`, the `orca_calculate_goat` conformer search and a
  Sella saddle search in `sella_ts_search`.
- `tools_cv`, `tools_path`, `tools_plumed` — collective variables for proton
  transfer and for progress along a reference path, the PLUMED input that
  biases them, `path_from_steered_md` to turn a steered trajectory into a
  `PATHMSD` reference, and `plumed_calculator` to bias an ASE dynamics run.
- `tools_fes` — read `COLVAR`, `HILLS` and `fes.dat`, measure barriers and
  basin free-energy differences with `summarise_fes`, and track those numbers
  across a series of surfaces with `fes_convergence` to judge convergence.
  Surfaces from an `OPES_METAD` run, which deposits no hills, are read back out
  of the `STATE` file.
- `tools_io`, `tools_units`, `tools_plotting`, `tools_style` — structure-file
  conversion, the energy units everything else converts between, and
  publication-ready figures with consistent styling.
- Convergence reporting across every `optimise_*` function: whether the force
  criterion was actually reached is recorded in `info["converged"]` on the
  structures returned, and a `ConvergenceWarning` is issued when it was not.
  Pass `raise_on_unconverged=True` for a `ConvergenceError` instead.
- Type annotations throughout the public API.
- Documentation at [reactiontools.readthedocs.io](https://reactiontools.readthedocs.io),
  covering installation, a quickstart, guides for each workflow and a generated
  API reference.
- `build_tools/conda_install.sh`, which creates the environment, compiles
  PLUMED with the OPES module and its Python bindings, and installs this
  package and its two git dependencies in editable mode.

### Fixed

- `seed_product_from_ts` decided whether the seed had moved anywhere by
  comparing two RMSDs exactly. When the push covers no ground the seed *is* the
  transition state, so those are one number computed two ways, and which came
  out larger was decided by rounding in the Kabsch alignment — about 1e-16 Å,
  either sign depending on the LAPACK underneath. On an unlucky build the
  function stayed silent and reported `info["seeded"] = True` for a seed that
  had not moved at all. Both the warning and the flag now allow a 1e-9 Å
  tolerance, and stay exact complements of each other.

### Notes

- `pytest`, `pytest-cov` and `ruff` moved out of the runtime dependencies into
  a `dev` extra; installing the package no longer pulls in a test runner and a
  linter. Install them with `pip install -e ".[dev]"`.

### Dependencies

Neither of the two dependencies that used to come from git is declared as such
any more. PyPI rejects any distribution whose metadata carries a direct URL, so
this is what makes `pip install reactiontools` possible at all.

- **geodesic_interpolate is no longer a dependency.** The interpolation is part
  of the package, as `tools_geodesic`, so `prepare_neb(geo_int=True)`,
  `quick_guess_path`, `quick_guess_ts` and `seed_product_from_ts` need nothing
  installed alongside. It is derived from
  [`geodesic-interpolate`](https://github.com/virtualzx-nad/geodesic-interpolate),
  MIT licensed and copyright Xiaolei Zhu; that notice is at the foot of
  `LICENSE` and ships with every copy of this package. The distribution
  published on PyPI under the name `geodesic-interpolate` was not usable in its
  place: it exposes only the lower-level `Geodesic` and `redistribute`, without
  the ASE-aware entry point these functions call. Keep citing `zhu2019geodesic`
  for it.
- **sella is no longer installed with the package.** Only `optimise_ts`,
  `optimise_irc` and `sella_ts_search` use it, they import it on demand, and
  each raises an `ImportError` carrying the install command when it is missing:
  `pip install git+https://github.com/LouieSlocombe/sella.git`. Everything else
  works without it. (Superseded in 1.1.0: it is part of the package now.)

[Unreleased]: https://github.com/LouieSlocombe/reactiontools/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/LouieSlocombe/reactiontools/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/LouieSlocombe/reactiontools/releases/tag/v1.0.0
