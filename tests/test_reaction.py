"""Tests for reactiontools.tools_reaction."""

import os
import re
import socket
import warnings
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import numpy as np
import pytest
from ase import Atoms
from ase.build import add_adsorbate, fcc100, molecule
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.calculators.socketio import PySocketIOClient, SocketIOCalculator
from ase.constraints import FixAtoms
from ase.io import read
from ase.mep import NEB
from ase.optimize import FIRE, LBFGS

from reactiontools import (
    ConvergenceError,
    ConvergenceWarning,
    get_fmax,
    get_neb_path,
    get_ts_image,
    get_vibrations,
    optimise_geom,
    optimise_irc,
    optimise_neb,
    optimise_reactant_product,
    optimise_ts,
    prepare_neb,
    prepare_parallel_neb,
    prepare_threaded_neb,
    resample_path,
    restart_neb,
    restart_parallel_neb,
    socket_calculators,
    stitch_path,
    summarise_neb,
    tools_reaction,
)


class _FakeSocketIOCalculator:
    """Stand-in for ase.calculators.socketio.SocketIOCalculator.

    A real one launches an external process and speaks the i-PI protocol,
    which needs a calculator that knows how to run as a socket client (e.g.
    Espresso, Aims, Siesta) - EMT doesn't. This records how it was
    constructed and hands the wrapped calculator straight back, so the
    socket wiring in optimise_geom can be checked without an external
    process.
    """

    instances = []

    def __init__(
        self,
        calc: Any,
        port: int | None = None,
        unixsocket: str | None = None,
        log: Any = None,
    ) -> None:
        self.calc = calc
        self.port = port
        self.unixsocket = unixsocket
        self.log = log
        self.closed = False
        _FakeSocketIOCalculator.instances.append(self)

    def __enter__(self) -> Any:
        return self.calc

    def __exit__(self, *exc_info: Any) -> bool:
        self.closed = True
        return False


@pytest.fixture
def fake_socketio(monkeypatch: pytest.MonkeyPatch) -> type[_FakeSocketIOCalculator]:
    """Patch tools_reaction's SocketIOCalculator with a recording stub."""
    _FakeSocketIOCalculator.instances = []
    monkeypatch.setattr(tools_reaction, "SocketIOCalculator", _FakeSocketIOCalculator)
    return _FakeSocketIOCalculator


class _FakeParallelSocketIOCalculator(EMT):
    """In-process calculator double for socket-pool orchestration tests.

    It behaves like EMT when ASE asks for energies and forces, while recording
    the socket settings and context-manager lifetime that reactiontools owns.
    Real i-PI transport is exercised separately by the integration tests.
    """

    instances = []
    fail_on = None

    def __init__(
        self,
        calc: Any = None,
        launch_client: Any = None,
        unixsocket: str | None = None,
        port: int | None = None,
        timeout: float | None = None,
        log: str | None = None,
    ) -> None:
        super().__init__()
        self.wrapped_calc = calc
        self.launch_client = launch_client
        self.unixsocket = unixsocket
        self.port = port
        self.timeout = timeout
        self.log = log
        self.closed = False
        self.server = SimpleNamespace(unixsocket=unixsocket, port=port)
        index = len(type(self).instances)
        type(self).instances.append(self)
        if index == type(self).fail_on:
            raise OSError("socket failed to bind")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        self.closed = True
        self.server = None
        return False


@pytest.fixture
def fake_parallel_socketio(
    monkeypatch: pytest.MonkeyPatch,
) -> type[_FakeParallelSocketIOCalculator]:
    """Replace socket transport where a test only needs pool semantics."""
    _FakeParallelSocketIOCalculator.instances = []
    _FakeParallelSocketIOCalculator.fail_on = None
    monkeypatch.setattr(
        tools_reaction, "SocketIOCalculator", _FakeParallelSocketIOCalculator
    )
    return _FakeParallelSocketIOCalculator


@pytest.fixture
def local_socket_access(tmp_path: Path) -> None:
    """Skip transport integration tests where the runner forbids sockets."""
    probe = tmp_path / "socket-probe"
    try:
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(probe))
    except OSError as exc:
        pytest.skip(f"local sockets are unavailable: {exc}")


class TestGetNebPath:
    def test_returns_cumulative_distance_from_zero(self, chain: list[Atoms]) -> None:
        # One atom per image spaced 0.5 A apart, so the answer is exact
        assert get_neb_path(chain) == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0])

    def test_is_monotonic(self, chain: list[Atoms]) -> None:
        path = get_neb_path(chain)

        assert np.all(np.diff(path) >= 0)

    def test_length_matches_the_number_of_images(self, chain: list[Atoms]) -> None:
        assert len(get_neb_path(chain)) == len(chain)

    def test_uses_the_norm_over_all_atoms(self) -> None:
        """Displacing N atoms by d gives a step of d * sqrt(N)."""
        first = molecule("H2O")
        second = first.copy()
        second.positions += [0.0, 0.0, 0.5]

        assert get_neb_path([first, second]) == pytest.approx(
            [0.0, 0.5 * np.sqrt(len(first))]
        )


class TestStitchPath:
    def test_reverses_the_first_path_and_drops_the_shared_image(
        self, make_chain: Callable[..., list[Atoms]]
    ) -> None:
        first = make_chain(3, dz=1.0)  # z = 0, 1, 2
        second = make_chain(3, dz=2.0)  # z = 0, 2, 4

        stitched = stitch_path(first, second)

        # first reversed (2, 1, 0) then second without its duplicated start
        z = [atoms.positions[0, 2] for atoms in stitched]
        assert z == pytest.approx([2.0, 1.0, 0.0, 2.0, 4.0])

    def test_length_is_one_less_than_the_sum(
        self, make_chain: Callable[..., list[Atoms]]
    ) -> None:
        stitched = stitch_path(make_chain(4), make_chain(3))

        assert len(stitched) == 4 + 3 - 1

    def test_reverse_flag_flips_the_result(
        self, make_chain: Callable[..., list[Atoms]]
    ) -> None:
        first, second = make_chain(3, dz=1.0), make_chain(3, dz=2.0)

        forward = stitch_path(first, second)
        backward = stitch_path(first, second, f_reverse_path=True)

        assert [a.positions[0, 2] for a in backward] == pytest.approx(
            [a.positions[0, 2] for a in forward][::-1]
        )

    @pytest.mark.parametrize("container", [tuple, iter])
    def test_accepts_any_sequence(
        self,
        make_chain: Callable[..., list[Atoms]],
        container: Callable[[list[Atoms]], Iterable[Atoms]],
    ) -> None:
        """Tuples and generators should work, not just lists."""
        stitched = stitch_path(container(make_chain(3)), container(make_chain(3)))

        assert len(stitched) == 5


class TestResamplePath:
    def test_returns_the_requested_number_of_images(self, chain: list[Atoms]) -> None:
        assert len(resample_path(chain, 9)) == 9

    def test_preserves_the_endpoints(self, chain: list[Atoms]) -> None:
        resampled = resample_path(chain, 9)

        assert resampled[0].positions == pytest.approx(chain[0].positions)
        assert resampled[-1].positions == pytest.approx(chain[-1].positions)

    def test_spaces_a_linear_path_evenly(self, chain: list[Atoms]) -> None:
        """A straight path resampled stays straight and evenly spaced."""
        resampled = resample_path(chain, 9)

        z = np.array([atoms.positions[0, 2] for atoms in resampled])
        assert z == pytest.approx(np.linspace(0.0, 2.0, 9))

    def test_can_downsample(self, chain: list[Atoms]) -> None:
        resampled = resample_path(chain, 3)

        assert len(resampled) == 3
        assert resampled[-1].positions == pytest.approx(chain[-1].positions)

    def test_keeps_the_chemical_symbols(self, water: Atoms) -> None:
        middle = water.copy()
        middle.positions[1] += [0.25, 0.0, 0.0]
        product = water.copy()
        product.positions[1] += [0.5, 0.0, 0.0]
        path = [water, middle, product]

        resampled = resample_path(path, 5)

        assert all(
            a.get_chemical_symbols() == water.get_chemical_symbols() for a in resampled
        )


class TestOptimiseGeom:
    def test_lowers_the_energy(self, calc: EMT) -> None:
        atoms = molecule("H2O")
        atoms.positions[1] += [0.2, 0.0, 0.0]
        atoms.calc = EMT()
        before = atoms.get_potential_energy()

        relaxed = optimise_geom(atoms, calc, fmax=0.05, steps=200)

        assert relaxed.get_potential_energy() <= before

    def test_converges_below_fmax(self, calc: EMT) -> None:
        atoms = molecule("H2O")
        atoms.positions[1] += [0.2, 0.0, 0.0]

        relaxed = optimise_geom(atoms, calc, fmax=0.05, steps=200)

        assert np.linalg.norm(relaxed.get_forces(), axis=1).max() < 0.05

    def test_removes_the_temporary_trajectory(self, calc: EMT, water: Atoms) -> None:
        optimise_geom(water, calc, fmax=0.05, steps=5, opti_traj="scratch.traj")

        assert not Path("scratch.traj").exists()

    def test_does_not_mutate_the_input(self, calc: EMT) -> None:
        atoms = molecule("H2O")
        atoms.positions[1] += [0.2, 0.0, 0.0]
        original = atoms.positions.copy()

        optimise_geom(atoms, calc, fmax=0.05, steps=50)

        assert atoms.positions == pytest.approx(original)

    def test_returns_a_structure_with_a_calculator(
        self, calc: EMT, water: Atoms
    ) -> None:
        relaxed = optimise_geom(water, calc, fmax=0.05, steps=5)

        assert relaxed.calc is not None

    def test_uses_socketio_when_requested(
        self, calc: EMT, water: Atoms, fake_socketio: type[_FakeSocketIOCalculator]
    ) -> None:
        optimise_geom(
            water,
            calc,
            fmax=0.05,
            steps=5,
            use_socket=True,
            socket_port=12345,
            socket_log="sock.log",
        )

        assert len(fake_socketio.instances) == 1
        used = fake_socketio.instances[0]
        assert used.calc is calc
        assert used.port == 12345
        assert used.log == "sock.log"
        assert used.closed is True

    def test_relaxes_through_the_socket_wrapper(
        self, calc: EMT, water: Atoms, fake_socketio: type[_FakeSocketIOCalculator]
    ) -> None:
        """The fake hands EMT straight back, so relaxation still works."""
        atoms = water.copy()
        atoms.positions[1] += [0.2, 0.0, 0.0]

        relaxed = optimise_geom(atoms, calc, fmax=0.05, steps=200, use_socket=True)

        assert np.linalg.norm(relaxed.get_forces(), axis=1).max() < 0.05

    def test_does_not_touch_socketio_by_default(
        self, calc: EMT, water: Atoms, fake_socketio: type[_FakeSocketIOCalculator]
    ) -> None:
        optimise_geom(water, calc, fmax=0.05, steps=5)

        assert fake_socketio.instances == []

    def test_records_convergence_on_the_result(self, calc: EMT) -> None:
        atoms = molecule("H2O")
        atoms.positions[1] += [0.2, 0.0, 0.0]

        relaxed = optimise_geom(atoms, calc, fmax=0.05, steps=200)

        assert relaxed.info["converged"] is True

    def test_warns_and_records_when_it_runs_out_of_steps(self, calc: EMT) -> None:
        """The whole point: an unrelaxed structure must not come back silent."""
        atoms = molecule("H2O")
        atoms.positions[1] += [0.5, 0.0, 0.0]

        with pytest.warns(ConvergenceWarning, match="2-step limit"):
            relaxed = optimise_geom(atoms, calc, fmax=1e-3, steps=2)

        assert relaxed.info["converged"] is False

    def test_raises_instead_when_asked(self, calc: EMT) -> None:
        atoms = molecule("H2O")
        atoms.positions[1] += [0.5, 0.0, 0.0]

        with pytest.raises(ConvergenceError, match="fmax=0.001"):
            optimise_geom(atoms, calc, fmax=1e-3, steps=2, raise_on_unconverged=True)

    def test_still_cleans_up_the_trajectory_when_it_raises(self, calc: EMT) -> None:
        atoms = molecule("H2O")
        atoms.positions[1] += [0.5, 0.0, 0.0]

        with pytest.raises(ConvergenceError):
            optimise_geom(
                atoms,
                calc,
                fmax=1e-3,
                steps=2,
                opti_traj="scratch.traj",
                raise_on_unconverged=True,
            )

        assert not Path("scratch.traj").exists()

    def test_uses_the_optimiser_it_is_given(
        self, calc: EMT, water: Atoms, capsys: pytest.CaptureFixture[str]
    ) -> None:
        optimise_geom(water, calc, fmax=0.05, steps=20, optimiser=FIRE)

        log = capsys.readouterr().out
        assert "FIRE" in log
        assert "BFGS" not in log

    def test_accepts_a_factory_for_optimiser_specific_arguments(
        self, calc: EMT
    ) -> None:
        """partial() is how an optimiser's own settings get through."""
        atoms = molecule("H2O")
        atoms.positions[1] += [0.2, 0.0, 0.0]

        relaxed = optimise_geom(
            atoms, calc, fmax=0.05, steps=200, optimiser=partial(FIRE, a=0.15)
        )

        assert relaxed.info["converged"] is True

    def test_logs_to_stdout_by_default(
        self, calc: EMT, water: Atoms, capsys: pytest.CaptureFixture[str]
    ) -> None:
        optimise_geom(water, calc, fmax=0.05, steps=5)

        assert "Step" in capsys.readouterr().out

    def test_a_logfile_takes_the_log_off_stdout(
        self, calc: EMT, water: Atoms, capsys: pytest.CaptureFixture[str]
    ) -> None:
        optimise_geom(water, calc, fmax=0.05, steps=5, logfile="opt.log")

        assert capsys.readouterr().out == ""
        assert "Step" in Path("opt.log").read_text()

    def test_no_logfile_silences_it(
        self, calc: EMT, water: Atoms, capsys: pytest.CaptureFixture[str]
    ) -> None:
        optimise_geom(water, calc, fmax=0.05, steps=5, logfile=None)

        assert capsys.readouterr().out == ""

    def test_keeps_the_trajectory_when_asked(self, calc: EMT, water: Atoms) -> None:
        optimise_geom(
            water, calc, fmax=0.05, steps=5, opti_traj="kept.traj", keep_traj=True
        )

        assert Path("kept.traj").exists()

    def test_the_kept_trajectory_survives_a_raise(self, calc: EMT) -> None:
        """Keeping it matters most when the run is the one that went wrong."""
        atoms = molecule("H2O")
        atoms.positions[1] += [0.5, 0.0, 0.0]

        with pytest.raises(ConvergenceError):
            optimise_geom(
                atoms,
                calc,
                fmax=1e-3,
                steps=2,
                opti_traj="kept.traj",
                keep_traj=True,
                raise_on_unconverged=True,
            )

        assert Path("kept.traj").exists()

    def test_a_warning_filter_can_promote_it_to_an_error(self, calc: EMT) -> None:
        """ConvergenceWarning is its own class so a whole script can escalate."""
        atoms = molecule("H2O")
        atoms.positions[1] += [0.5, 0.0, 0.0]

        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            with pytest.raises(ConvergenceWarning):
                optimise_geom(atoms, calc, fmax=1e-3, steps=2)


class TestOptimiseReactantProduct:
    def test_preserves_endpoint_order_and_trajectory_names(
        self, monkeypatch: pytest.MonkeyPatch, calc: EMT, water: Atoms
    ) -> None:
        product = water.copy()
        calls = []
        returned = []

        def relax(atoms: Atoms, calculator: EMT, **kwargs: Any) -> Atoms:
            calls.append((atoms, calculator, kwargs["opti_traj"], kwargs["_what"]))
            result = atoms.copy()
            returned.append(result)
            return result

        monkeypatch.setattr(tools_reaction, "optimise_geom", relax)
        result = optimise_reactant_product(
            water, product, calc, reactant_opti="first.traj", product_opti="second.traj"
        )

        assert calls[0][0] is water
        assert calls[1][0] is product
        assert [call[1:] for call in calls] == [
            (calc, "first.traj", "Reactant optimisation"),
            (calc, "second.traj", "Product optimisation"),
        ]
        assert result[0] is returned[0]
        assert result[1] is returned[1]

    def test_reactant_failure_does_not_start_the_product(self, calc: EMT) -> None:
        strained = molecule("H2O")
        strained.positions[1] += [0.5, 0.0, 0.0]

        with pytest.raises(ConvergenceError, match="Reactant optimisation"):
            optimise_reactant_product(
                strained,
                strained.copy(),
                calc,
                fmax=1e-3,
                steps=2,
                reactant_opti="first.traj",
                product_opti="second.traj",
                keep_traj=True,
                raise_on_unconverged=True,
            )

        assert Path("first.traj").exists()
        assert not Path("second.traj").exists()

    def test_relaxes_both_endpoints(self, calc: EMT) -> None:
        reactant = molecule("H2O")
        reactant.positions[1] += [0.2, 0.0, 0.0]
        product = molecule("H2O")
        product.positions[2] += [0.2, 0.0, 0.0]

        relaxed_r, relaxed_p = optimise_reactant_product(
            reactant, product, calc, fmax=0.05, steps=200
        )

        for relaxed in (relaxed_r, relaxed_p):
            assert np.linalg.norm(relaxed.get_forces(), axis=1).max() < 0.05

    def test_cleans_up_both_trajectories(self, calc: EMT, water: Atoms) -> None:
        optimise_reactant_product(
            water,
            water.copy(),
            calc,
            fmax=0.05,
            steps=5,
            reactant_opti="r.traj",
            product_opti="p.traj",
        )

        assert not Path("r.traj").exists()
        assert not Path("p.traj").exists()

    def test_forwards_socket_options_to_both_optimisations(
        self, calc: EMT, water: Atoms, fake_socketio: type[_FakeSocketIOCalculator]
    ) -> None:
        optimise_reactant_product(
            water,
            water.copy(),
            calc,
            fmax=0.05,
            steps=5,
            use_socket=True,
            socket_unixsocket="rt-test",
        )

        assert len(fake_socketio.instances) == 2
        assert all(i.unixsocket == "rt-test" for i in fake_socketio.instances)

    def test_forwards_the_optimiser_and_logfile_to_both(
        self, calc: EMT, water: Atoms, capsys: pytest.CaptureFixture[str]
    ) -> None:
        optimise_reactant_product(
            water,
            water.copy(),
            calc,
            fmax=0.05,
            steps=20,
            optimiser=LBFGS,
            logfile="rp.log",
        )

        # The package's own progress lines still go to stdout; only the
        # optimiser's per-step table moves to the file.
        out = capsys.readouterr().out
        assert "Optimising reactant" in out and "Optimising product" in out
        assert "Step" not in out
        assert Path("rp.log").read_text().count("LBFGS") >= 2

    def test_forwards_keep_traj_to_both(self, calc: EMT, water: Atoms) -> None:
        optimise_reactant_product(
            water,
            water.copy(),
            calc,
            fmax=0.05,
            steps=5,
            reactant_opti="r.traj",
            product_opti="p.traj",
            keep_traj=True,
        )

        assert Path("r.traj").exists()
        assert Path("p.traj").exists()

    def test_reports_the_two_endpoints_separately(self, calc: EMT) -> None:
        """Both must be named, or one silently stands in for the other.

        The warnings module shows a repeated message from one call site only
        once, so identical text here would collapse the product's warning into
        the reactant's and leave the second endpoint unreported.
        """
        strained = molecule("H2O")
        strained.positions[1] += [0.5, 0.0, 0.0]

        with pytest.warns(ConvergenceWarning) as caught:
            reactant, product = optimise_reactant_product(
                strained, strained.copy(), calc, fmax=1e-3, steps=2
            )

        messages = [
            str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)
        ]
        assert sum("Reactant optimisation" in m for m in messages) == 1
        assert sum("Product optimisation" in m for m in messages) == 1
        assert reactant.info["converged"] is False
        assert product.info["converged"] is False


@pytest.fixture
def endpoints(water: Atoms) -> tuple[Atoms, Atoms]:
    """A reactant and a displaced product, for band construction."""
    product = water.copy()
    product.positions[1] += [0.4, 0.0, 0.0]
    return water, product


class TestPrepareNeb:
    def test_builds_a_band_of_the_requested_length(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms]
    ) -> None:
        reactant, product = endpoints

        neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)

        assert isinstance(neb, NEB)
        assert len(neb.images) == 5

    @pytest.mark.parametrize("geo_int", [True, False])
    def test_rejects_a_band_with_no_interior(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms], geo_int: bool
    ) -> None:
        with pytest.raises(ValueError, match="n_images must be at least 3"):
            prepare_neb(*endpoints, calc, n_images=2, geo_int=geo_int)

    def test_endpoints_are_preserved(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms]
    ) -> None:
        reactant, product = endpoints

        neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)

        assert neb.images[0].positions == pytest.approx(reactant.positions)
        assert neb.images[-1].positions == pytest.approx(product.positions)

    def test_interior_images_are_interpolated(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms]
    ) -> None:
        """Without interpolation the interior would still equal the reactant."""
        reactant, product = endpoints

        neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)

        interior = neb.images[2].positions
        assert interior != pytest.approx(reactant.positions)
        assert interior != pytest.approx(product.positions)

    def test_every_image_has_its_own_calculator(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms]
    ) -> None:
        reactant, product = endpoints

        neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)

        calcs = [image.calc for image in neb.images]
        assert all(c is not None for c in calcs)
        assert len({id(c) for c in calcs}) == len(calcs)

    def test_cached_energies_match_the_final_geometries(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms]
    ) -> None:
        """Regression: energies were cached before interpolation moved the atoms.

        Interior images then reported the reactant energy, which plot_neb
        trusted and drew as a flat profile.
        """
        reactant, product = endpoints

        neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)

        for image in neb.images:
            fresh = image.copy()
            fresh.calc = EMT()
            assert image.calc.results["energy"] == pytest.approx(
                fresh.get_potential_energy()
            )

    def test_geodesic_interpolation_builds_a_band(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms]
    ) -> None:
        """Regression: geo_int=True, the default, raised NameError.

        Extracting _build_band left prepare_neb referring to a local the
        extraction had taken with it. Every other test here passes
        geo_int=False, so the default path went unexercised and the function
        was unusable as documented.
        """
        reactant, product = endpoints

        neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=True)

        assert len(neb.images) == 5
        assert all(image.calc is not None for image in neb.images)
        assert np.all(
            np.isfinite([image.get_potential_energy() for image in neb.images])
        )

    def test_geodesic_interpolation_gets_only_the_end_states(
        self,
        monkeypatch: pytest.MonkeyPatch,
        calc: EMT,
        endpoints: tuple[Atoms, Atoms],
    ) -> None:
        """redistribute() has to be the one that sets the image count.

        A band padded to n_images before the call -- which is what ASE's own
        interpolate() needs -- leaves redistribute() with a path that is
        already the right length, so its bisection never runs and the
        smoothing starts from interior images all sitting on the reactant.
        """
        reactant, product = endpoints
        seen = {}
        original = tools_reaction.geodesic_interpolate

        def spy(images, **kwargs):
            seen["n_given"] = len(images)
            seen["kwargs"] = kwargs
            return original(images, **kwargs)

        monkeypatch.setattr(tools_reaction, "geodesic_interpolate", spy)

        neb = prepare_neb(reactant, product, calc, n_images=7, geo_int=True)

        assert seen["n_given"] == 2
        assert seen["kwargs"] == {"n_images": 7}
        assert len(neb.images) == 7

    def test_images_do_not_share_calculator_state(
        self, endpoints: tuple[Atoms, Atoms]
    ) -> None:
        """Regression: shallow copies of a used calculator share their arrays.

        Passing the same calculator to optimise_reactant_product and then to
        prepare_neb is the obvious way to write a workflow. With copy.copy
        every image ended up pointing at one set of force and energy arrays,
        so the band overwrote itself during optimisation and converged to a
        physically meaningless path without raising anything.
        """
        reactant, product = endpoints
        used = EMT()
        reactant.calc = used
        reactant.get_potential_energy()  # populate the internal arrays

        neb = prepare_neb(reactant, product, used, n_images=5, geo_int=False)

        first, second = vars(neb.images[0].calc), vars(neb.images[1].calc)
        shared = [
            name
            for name, value in first.items()
            if value is not None
            and second.get(name) is value
            and isinstance(value, (dict, list, np.ndarray))
        ]
        assert not shared

    def test_get_ts_image_does_not_share_calculator_state(
        self, chain: list[Atoms]
    ) -> None:
        """get_ts_image clones the calculator the same way prepare_neb does."""
        used = EMT()
        chain[0].calc = used
        chain[0].get_potential_energy()

        get_ts_image(chain, used)

        first, second = vars(chain[0].calc), vars(chain[1].calc)
        shared = [
            name
            for name, value in first.items()
            if value is not None
            and second.get(name) is value
            and isinstance(value, (dict, list, np.ndarray))
        ]
        assert not shared

    def test_climb_flag_is_passed_through(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms]
    ) -> None:
        reactant, product = endpoints

        climbing = prepare_neb(
            reactant, product, calc, n_images=5, climb=True, geo_int=False
        )
        plain = prepare_neb(
            reactant, product, calc, n_images=5, climb=False, geo_int=False
        )

        assert climbing.climb is True
        assert plain.climb is False

    def test_parallel_flag_is_passed_through(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms]
    ) -> None:
        reactant, product = endpoints

        parallel = prepare_neb(
            reactant, product, calc, n_images=5, parallel=True, geo_int=False
        )
        serial = prepare_neb(
            reactant, product, calc, n_images=5, parallel=False, geo_int=False
        )

        assert parallel.parallel is True
        assert serial.parallel is False

    def test_parallel_evaluation_matches_serial(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms]
    ) -> None:
        """Without an MPI launcher, parallel=True evaluates images on threads.

        The result should be identical to the serial evaluation, just spread
        across threads instead of run one image at a time.
        """
        reactant, product = endpoints

        serial = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)
        parallel = prepare_neb(
            reactant, product, calc, n_images=5, parallel=True, geo_int=False
        )

        serial_energies = [image.get_potential_energy() for image in serial.images]
        parallel_energies = [image.get_potential_energy() for image in parallel.images]
        assert parallel_energies == pytest.approx(serial_energies)


class TestOptimiseNeb:
    def test_returns_the_final_band(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms]
    ) -> None:
        reactant, product = endpoints
        neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)

        with pytest.warns(ConvergenceWarning):
            images = optimise_neb(neb, fmax=0.5, steps=5)

        assert len(images) == 5

    def test_writes_the_trajectory(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms]
    ) -> None:
        reactant, product = endpoints
        neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)

        with pytest.warns(ConvergenceWarning):
            optimise_neb(neb, fmax=0.5, steps=3, ts_traj="band.traj")

        assert Path("band.traj").exists()

    def test_uses_the_optimiser_it_is_given(
        self,
        calc: EMT,
        endpoints: tuple[Atoms, Atoms],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """FIRE is the usual second thing to try on a band BFGS cannot settle."""
        reactant, product = endpoints
        neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)

        with pytest.warns(ConvergenceWarning):
            optimise_neb(neb, fmax=0.5, steps=30, optimiser=FIRE)

        log = capsys.readouterr().out
        assert "FIRE" in log
        assert "BFGS" not in log

    def test_a_logfile_takes_the_log_off_stdout(
        self,
        calc: EMT,
        endpoints: tuple[Atoms, Atoms],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        reactant, product = endpoints
        neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)

        with pytest.warns(ConvergenceWarning):
            optimise_neb(neb, fmax=0.5, steps=3, logfile="band.log")

        assert capsys.readouterr().out == ""
        assert "Step" in Path("band.log").read_text()

    def test_no_logfile_silences_it(
        self,
        calc: EMT,
        endpoints: tuple[Atoms, Atoms],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        reactant, product = endpoints
        neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)

        with pytest.warns(ConvergenceWarning):
            optimise_neb(neb, fmax=0.5, steps=3, logfile=None)

        assert capsys.readouterr().out == ""

    def test_marks_every_image_with_the_bands_convergence(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms]
    ) -> None:
        """A band converges as a whole, so each image carries the same answer."""
        reactant, product = endpoints
        neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)

        with pytest.warns(ConvergenceWarning, match="NEB optimisation"):
            images = optimise_neb(neb, fmax=0.5, steps=3)

        assert [image.info["converged"] for image in images] == [False] * 5

    def test_records_a_converged_band(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms]
    ) -> None:
        reactant, product = endpoints
        neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)

        images = optimise_neb(neb, fmax=0.5, steps=200)

        assert all(image.info["converged"] for image in images)

    @pytest.mark.parametrize("geo_int", [False, True])
    def test_a_band_on_disk_does_not_pass_for_converged(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms], geo_int: bool
    ) -> None:
        # The end states were relaxed and say so; the images made out of them
        # were not, and the trajectory is written before anyone knows better.
        reactant, product = endpoints
        for end_state in endpoints:
            end_state.info["converged"] = True
        neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=geo_int)

        with pytest.warns(ConvergenceWarning):
            optimise_neb(neb, fmax=0.001, steps=1, ts_traj="band.traj")

        on_disk = read("band.traj", index="-5:")
        assert len(on_disk) == 5
        assert all("converged" not in image.info for image in on_disk[1:-1])

    def test_raises_instead_when_asked(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms]
    ) -> None:
        reactant, product = endpoints
        neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)

        with pytest.raises(ConvergenceError, match="NEB optimisation"):
            optimise_neb(neb, fmax=0.5, steps=3, raise_on_unconverged=True)

    def test_the_band_is_still_on_disk_when_it_raises(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms]
    ) -> None:
        """An unconverged band is the best start for the next run."""
        reactant, product = endpoints
        neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)

        with pytest.raises(ConvergenceError):
            optimise_neb(
                neb, fmax=0.5, steps=3, ts_traj="band.traj", raise_on_unconverged=True
            )

        assert Path("band.traj").exists()


@pytest.fixture
def partial_band(calc: EMT, endpoints: tuple[Atoms, Atoms]) -> list[Atoms]:
    """A band stopped well short of convergence, as a restart source.

    Comes back through the trajectory, so the images carry stored results
    exactly as a band read off disk in a later session would.
    """
    reactant, product = endpoints
    neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)
    with pytest.warns(ConvergenceWarning):
        return optimise_neb(neb, fmax=0.01, steps=3, ts_traj="partial.traj")


class TestRestartNeb:
    def test_builds_a_band_of_the_same_length(
        self, calc: EMT, partial_band: list[Atoms]
    ) -> None:
        neb = restart_neb(partial_band, calc)

        assert isinstance(neb, NEB)
        assert len(neb.images) == len(partial_band)

    def test_starts_from_the_band_it_was_given(
        self, calc: EMT, partial_band: list[Atoms]
    ) -> None:
        """The whole point: continue the path, do not rebuild it.

        With rm_ro_trans off nothing re-aligns the images, so the positions
        must come through untouched.
        """
        neb = restart_neb(partial_band, calc, rm_ro_trans=False)

        for restarted, original in zip(neb.images, partial_band):
            assert restarted.positions == pytest.approx(original.positions)

    def test_carries_the_energies_of_the_band_it_continues(
        self, calc: EMT, partial_band: list[Atoms]
    ) -> None:
        expected = [image.get_potential_energy() for image in partial_band]

        neb = restart_neb(partial_band, calc)

        assert [image.get_potential_energy() for image in neb.images] == pytest.approx(
            expected
        )

    def test_differs_from_a_freshly_interpolated_band(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms], partial_band: list[Atoms]
    ) -> None:
        """Guards the test above: it would also pass if nothing had moved."""
        reactant, product = endpoints
        fresh = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)

        continued = [
            image.get_potential_energy()
            for image in restart_neb(partial_band, calc).images
        ]
        interpolated = [image.get_potential_energy() for image in fresh.images]

        assert continued != pytest.approx(interpolated)

    def test_leaves_the_callers_images_alone(
        self, calc: EMT, partial_band: list[Atoms]
    ) -> None:
        """The band passed in is the fallback if the restart goes worse."""
        positions = [image.positions.copy() for image in partial_band]

        neb = restart_neb(partial_band, calc)
        neb.get_forces()

        for image, before in zip(partial_band, positions):
            assert image.positions == pytest.approx(before)

    def test_drops_a_stale_convergence_flag(
        self, calc: EMT, partial_band: list[Atoms]
    ) -> None:
        """The old run's verdict is not true of the band about to be relaxed."""
        assert partial_band[0].info["converged"] is False

        neb = restart_neb(partial_band, calc)

        assert all("converged" not in image.info for image in neb.images)

    def test_gives_each_image_its_own_calculator(
        self, calc: EMT, partial_band: list[Atoms]
    ) -> None:
        """ASE refuses a band whose images share one."""
        neb = restart_neb(partial_band, calc)

        assert len({id(image.calc) for image in neb.images}) == len(neb.images)

    def test_can_turn_on_climbing_for_the_second_pass(
        self, calc: EMT, partial_band: list[Atoms]
    ) -> None:
        """Running without climb and then with it is the standard two-pass."""
        neb = restart_neb(partial_band, calc, climb=True)

        assert neb.climb is True

    def test_resamples_when_asked(self, calc: EMT, partial_band: list[Atoms]) -> None:
        neb = restart_neb(partial_band, calc, n_images=9)

        assert len(neb.images) == 9

    def test_resampling_keeps_the_endpoints(
        self, calc: EMT, partial_band: list[Atoms]
    ) -> None:
        neb = restart_neb(partial_band, calc, n_images=9, rm_ro_trans=False)

        assert neb.images[0].positions == pytest.approx(partial_band[0].positions)
        assert neb.images[-1].positions == pytest.approx(partial_band[-1].positions)

    def test_rejects_a_band_with_no_interior(
        self, calc: EMT, partial_band: list[Atoms]
    ) -> None:
        """ASE would take it and fail later inside the tangent calculation."""
        with pytest.raises(ValueError, match="at least 3"):
            restart_neb([partial_band[0], partial_band[-1]], calc)

    def test_rejects_resampling_below_three_images(
        self, calc: EMT, partial_band: list[Atoms]
    ) -> None:
        with pytest.raises(ValueError, match="at least 3"):
            restart_neb(partial_band, calc, n_images=2)

    def test_accepts_a_band_read_back_from_disk(
        self, calc: EMT, partial_band: list[Atoms]
    ) -> None:
        """The band on disk is what a later session actually has to work with."""
        from_disk = read("partial.traj", index=f"-{len(partial_band)}:")

        neb = restart_neb(from_disk, calc)

        assert len(neb.images) == len(partial_band)
        assert np.isfinite(neb.get_forces()).all()

    def test_the_continued_band_can_be_optimised_further(
        self, calc: EMT, partial_band: list[Atoms]
    ) -> None:
        neb = restart_neb(partial_band, calc)

        # Whether this toy band reaches fmax is beside the point; that it
        # relaxes and writes a trajectory at all is what is being checked.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            images = optimise_neb(neb, fmax=0.5, steps=50, ts_traj="restarted.traj")

        assert len(images) == len(partial_band)
        assert Path("restarted.traj").exists()

    def test_reaches_the_same_barrier_as_an_uninterrupted_run(
        self, slab_endpoints: tuple[Atoms, Atoms]
    ) -> None:
        """Stopping and continuing must land where running straight through does.

        The Al(100) hop from the README, which converges either way. Note
        rm_ro_trans=False on the restart as well: the band records geometries
        and nothing else, so a setting the first run needed has to be given
        again, and this one stops a periodic band converging if it is not.
        """
        reactant, product = slab_endpoints
        settings = {
            "n_images": 5,
            "climb": True,
            "rm_ro_trans": False,
            "geo_int": False,
        }

        with pytest.warns(ConvergenceWarning):
            partial = optimise_neb(
                prepare_neb(reactant, product, EMT(), **settings),
                fmax=0.05,
                steps=3,
                ts_traj="stopped.traj",
            )
        continued = optimise_neb(
            restart_neb(partial, EMT(), climb=True, rm_ro_trans=False),
            fmax=0.05,
            steps=200,
            ts_traj="continued.traj",
        )

        straight_through = optimise_neb(
            prepare_neb(reactant, product, EMT(), **settings),
            fmax=0.05,
            steps=200,
            ts_traj="straight.traj",
        )

        assert continued[0].info["converged"] is True
        barrier = (
            get_ts_image(continued).get_potential_energy()
            - continued[0].get_potential_energy()
        )
        expected = (
            get_ts_image(straight_through).get_potential_energy()
            - straight_through[0].get_potential_energy()
        )
        assert barrier == pytest.approx(expected, abs=1e-3)


def emt_launcher(index: int) -> PySocketIOClient:
    """Launch EMT in its own process, as a stand-in for an external code.

    ``PySocketIOClient`` pickles the factory into a fresh interpreter that
    then speaks the i-PI protocol back over the socket, which is exactly the
    arrangement a DFT client uses. It always asks for the stress, so the test
    systems below need a three-dimensional cell for EMT to supply one.
    """
    return PySocketIOClient(EMT)


@pytest.fixture
def evaluated_endpoints(endpoints: tuple[Atoms, Atoms]) -> tuple[Atoms, Atoms]:
    """Endpoints carrying energies, as optimise_reactant_product leaves them.

    Bands built from these never reach for a socket to price an endpoint, so
    the tests can run servers with no clients behind them.
    """
    reactant, product = endpoints
    for atoms in (reactant, product):
        atoms.calc = EMT()
        atoms.get_potential_energy()
    return reactant, product


@pytest.fixture
def slab_endpoints() -> tuple[Atoms, Atoms]:
    """A gold adatom hopping between hollow sites on Al(100).

    Periodic, so EMT can report a stress, and small enough that a full
    climbing-image band converges in a couple of seconds.
    """
    slab = fcc100("Al", size=(2, 2, 3))
    add_adsorbate(slab, "Au", 1.7, "hollow")
    slab.center(axis=2, vacuum=4.0)
    slab.set_constraint(FixAtoms(mask=[atom.tag > 1 for atom in slab]))

    reactant = slab.copy()
    product = slab.copy()
    product.positions[-1, 0] += product.cell[0, 0] / 2
    for atoms in (reactant, product):
        atoms.calc = EMT()
        atoms.get_potential_energy()
    return reactant, product


@pytest.fixture
def serial_slab_band(slab_endpoints: tuple[Atoms, Atoms]) -> list[Atoms]:
    """Independent serial reference for the concurrent Al(100) hop tests."""
    reactant, product = slab_endpoints
    return optimise_neb(
        prepare_neb(
            reactant.copy(),
            product.copy(),
            EMT(),
            n_images=5,
            climb=True,
            rm_ro_trans=False,
            geo_int=False,
        ),
        fmax=0.05,
        steps=200,
        ts_traj="serial.traj",
    )


@pytest.fixture(params=("socket", "threaded"))
def concurrent_neb_builder(
    request: pytest.FixtureRequest,
) -> Callable[..., AbstractContextManager[NEB]]:
    """Run the shared contracts through both calculator-ownership routes."""
    if request.param == "socket":
        request.getfixturevalue("fake_parallel_socketio")
        return prepare_parallel_neb

    def threaded(*args: Any, **kwargs: Any) -> AbstractContextManager[NEB]:
        return nullcontext(prepare_threaded_neb(*args, **kwargs))

    return threaded


@pytest.mark.usefixtures("fake_parallel_socketio")
class TestSocketCalculators:
    def test_opens_one_calculator_per_image(self) -> None:
        with socket_calculators(4) as calcs:
            assert len(calcs) == 4
            assert all(isinstance(c, _FakeParallelSocketIOCalculator) for c in calcs)

    def test_each_calculator_listens_on_its_own_socket(self) -> None:
        with socket_calculators(3) as calcs:
            names = [c.server.unixsocket for c in calcs]

        assert len(set(names)) == 3

    def test_numbers_ports_from_the_base_upwards(self) -> None:
        with socket_calculators(3, port=31500) as calcs:
            assert [c.server.port for c in calcs] == [31500, 31501, 31502]

    def test_default_socket_names_are_unique_to_the_process(self) -> None:
        """Two jobs on one node must not fight over the same socket file."""
        with socket_calculators(2) as calcs:
            assert all(str(os.getpid()) in c.server.unixsocket for c in calcs)

    def test_passes_the_image_index_to_the_factory(self) -> None:
        seen = []

        def make_calc(index: int) -> EMT:
            seen.append(index)
            return EMT()

        with socket_calculators(3, make_calc):
            pass

        assert seen == [0, 1, 2]

    def test_closes_the_calculators_on_exit(self) -> None:
        with socket_calculators(3) as calcs:
            assert all(c.server is not None for c in calcs)

        assert all(c.server is None for c in calcs)

    def test_closes_the_calculators_when_the_block_raises(self) -> None:
        """A band that blows up mid-optimisation must not leak its clients."""
        with pytest.raises(RuntimeError, match="band diverged"):
            with socket_calculators(3) as calcs:
                raise RuntimeError("band diverged")

        assert all(c.server is None for c in calcs)

    def test_forwards_launcher_timeout_and_log_settings(self) -> None:
        launchers = [object(), object()]

        with socket_calculators(
            2,
            make_launcher=launchers.__getitem__,
            unixsocket="rt-test",
            timeout=12.5,
            log="socket",
        ) as calcs:
            assert [c.launch_client for c in calcs] == launchers
            assert [c.unixsocket for c in calcs] == ["rt-test-0", "rt-test-1"]
            assert [c.timeout for c in calcs] == [12.5, 12.5]
            assert [c.log for c in calcs] == ["socket-0.log", "socket-1.log"]

    def test_closes_earlier_calculators_when_a_later_socket_fails(
        self, fake_parallel_socketio: type[_FakeParallelSocketIOCalculator]
    ) -> None:
        fake_parallel_socketio.fail_on = 2

        with pytest.raises(OSError, match="failed to bind"):
            with socket_calculators(4):
                pass

        assert [c.closed for c in fake_parallel_socketio.instances[:2]] == [True, True]

    def test_rejects_both_a_port_and_a_unixsocket(self) -> None:
        with pytest.raises(ValueError, match="only one"):
            with socket_calculators(2, port=31500, unixsocket="rt-test"):
                pass

    def test_rejects_both_factories(self) -> None:
        with pytest.raises(ValueError, match="only one"):
            with socket_calculators(2, lambda i: EMT(), make_launcher=emt_launcher):
                pass

    def test_rejects_a_non_positive_count(self) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            with socket_calculators(0):
                pass


@pytest.mark.integration
def test_real_socket_calculator_round_trip(
    slab_endpoints: tuple[Atoms, Atoms], local_socket_access: None
) -> None:
    """Keep one genuine i-PI exchange behind the deterministic pool tests."""
    atoms = slab_endpoints[0].copy()
    expected = slab_endpoints[0].get_potential_energy()

    with socket_calculators(1, make_launcher=emt_launcher, timeout=120) as (calc,):
        assert isinstance(calc, SocketIOCalculator)
        socket_file = Path(f"/tmp/ipi_{calc._unixsocket}")
        atoms.calc = calc
        assert atoms.get_potential_energy() == pytest.approx(expected)
        assert calc.server is not None
        assert socket_file.exists()

    assert calc.server is None
    assert not socket_file.exists()


class TestPrepareConcurrentNeb:
    def test_builds_a_band_of_the_requested_length(
        self,
        concurrent_neb_builder: Callable[..., AbstractContextManager[NEB]],
        evaluated_endpoints: tuple[Atoms, Atoms],
    ) -> None:
        with concurrent_neb_builder(
            *evaluated_endpoints, lambda index: EMT(), n_images=5, geo_int=False
        ) as neb:
            assert isinstance(neb, NEB)
            assert len(neb.images) == 5

    def test_asks_ase_to_spread_the_images(
        self,
        concurrent_neb_builder: Callable[..., AbstractContextManager[NEB]],
        evaluated_endpoints: tuple[Atoms, Atoms],
    ) -> None:
        with concurrent_neb_builder(
            *evaluated_endpoints, lambda index: EMT(), n_images=5, geo_int=False
        ) as neb:
            assert neb.parallel is True

    @pytest.mark.parametrize(
        "states",
        [
            ("cached", "cached"),
            ("missing", "missing"),
            ("cached", "missing"),
            ("missing", "cached"),
            ("stale", "cached"),
            ("cached", "stale"),
            ("stale", "stale"),
        ],
    )
    def test_uses_only_current_endpoint_energies(
        self,
        concurrent_neb_builder: Callable[..., AbstractContextManager[NEB]],
        evaluated_endpoints: tuple[Atoms, Atoms],
        states: tuple[str, str],
    ) -> None:
        expected = []
        for atoms, state in zip(evaluated_endpoints, states):
            if state == "missing":
                atoms.calc = None
            elif state == "stale":
                atoms.positions[1, 0] += 0.2
            reference = atoms.copy()
            reference.calc = EMT()
            expected.append(reference.get_potential_energy())

        with concurrent_neb_builder(
            *evaluated_endpoints,
            lambda index: EMT(),
            n_images=5,
            geo_int=False,
            rm_ro_trans=False,
        ) as neb:
            assert [
                neb.images[0].get_potential_energy(),
                neb.images[-1].get_potential_energy(),
            ] == pytest.approx(expected)

    def test_preserves_a_cached_zero_energy(
        self,
        concurrent_neb_builder: Callable[..., AbstractContextManager[NEB]],
        evaluated_endpoints: tuple[Atoms, Atoms],
    ) -> None:
        reactant, product = evaluated_endpoints
        reactant.calc = SinglePointCalculator(reactant, energy=0.0)
        with concurrent_neb_builder(
            reactant, product, lambda index: EMT(), n_images=5, geo_int=False
        ) as neb:
            assert neb.images[0].get_potential_energy() == 0.0

    def test_pins_energy_against_rigid_motion_without_claiming_forces(
        self,
        concurrent_neb_builder: Callable[..., AbstractContextManager[NEB]],
        evaluated_endpoints: tuple[Atoms, Atoms],
    ) -> None:
        """A SinglePointCalculator would reject energy after NEB realignment."""
        with concurrent_neb_builder(
            *evaluated_endpoints,
            lambda index: EMT(),
            n_images=5,
            geo_int=False,
            rm_ro_trans=True,
        ) as neb:
            endpoint = neb.images[-1]
            before = endpoint.get_potential_energy()
            endpoint.rotate(30, "z")
            endpoint.positions += [1.0, 2.0, 3.0]
            assert endpoint.get_potential_energy() == pytest.approx(before)
            # ASE 3.30 asks the endpoints for forces, so they have to answer,
            # but with "unknown" rather than with a converged-looking zero.
            assert np.isnan(endpoint.get_forces()).all()
            assert "forces" not in endpoint.calc.results

    def test_pinned_endpoints_write_no_forces_to_the_trajectory(
        self,
        concurrent_neb_builder: Callable[..., AbstractContextManager[NEB]],
        evaluated_endpoints: tuple[Atoms, Atoms],
    ) -> None:
        with concurrent_neb_builder(
            *evaluated_endpoints,
            lambda index: EMT(),
            n_images=5,
            geo_int=False,
            rm_ro_trans=False,
        ) as neb:
            images = optimise_neb(neb, fmax=0.05, steps=200, logfile=None)

        for endpoint in (images[0], images[-1]):
            assert "energy" in endpoint.calc.results
            assert "forces" not in endpoint.calc.results
        assert all("forces" in image.calc.results for image in images[1:-1])

    def test_leaves_the_callers_endpoints_alone(
        self,
        concurrent_neb_builder: Callable[..., AbstractContextManager[NEB]],
        evaluated_endpoints: tuple[Atoms, Atoms],
    ) -> None:
        reactant, product = evaluated_endpoints
        calcs = (reactant.calc, product.calc)
        positions = (reactant.positions.copy(), product.positions.copy())
        with concurrent_neb_builder(
            reactant, product, lambda index: EMT(), n_images=5, geo_int=False
        ):
            pass

        assert (reactant.calc, product.calc) == calcs
        assert reactant.positions == pytest.approx(positions[0])
        assert product.positions == pytest.approx(positions[1])

    def test_rejects_a_band_with_no_interior(
        self,
        concurrent_neb_builder: Callable[..., AbstractContextManager[NEB]],
        evaluated_endpoints: tuple[Atoms, Atoms],
    ) -> None:
        with pytest.raises(ValueError, match="at least 3"):
            with concurrent_neb_builder(
                *evaluated_endpoints, lambda index: EMT(), n_images=2
            ):
                pass


@pytest.mark.usefixtures("fake_parallel_socketio")
class TestPrepareParallelNeb:
    @pytest.mark.parametrize(
        "missing", [(False, False), (True, False), (False, True), (True, True)]
    )
    def test_prices_only_missing_endpoints_on_the_first_socket(
        self,
        evaluated_endpoints: tuple[Atoms, Atoms],
        fake_parallel_socketio: type[_FakeParallelSocketIOCalculator],
        monkeypatch: pytest.MonkeyPatch,
        missing: tuple[bool, bool],
    ) -> None:
        built = []
        evaluated = []
        original = fake_parallel_socketio.calculate

        def make_calc(index: int) -> EMT:
            built.append(index)
            return EMT()

        def calculate(calc: Any, *args: Any, **kwargs: Any) -> None:
            evaluated.append(calc)
            original(calc, *args, **kwargs)

        monkeypatch.setattr(fake_parallel_socketio, "calculate", calculate)
        for atoms, no_energy in zip(evaluated_endpoints, missing):
            if no_energy:
                atoms.calc = None
        with prepare_parallel_neb(
            *evaluated_endpoints, make_calc, n_images=5, geo_int=False
        ) as neb:
            assert built == [0, 1, 2]
            # Socket preparation does not prime the interior sweep.
            assert evaluated == [neb.images[1].calc] * sum(missing)

    def test_closes_the_pool_when_endpoint_pricing_fails(
        self,
        endpoints: tuple[Atoms, Atoms],
        fake_parallel_socketio: type[_FakeParallelSocketIOCalculator],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def fail(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("endpoint evaluation failed")

        monkeypatch.setattr(fake_parallel_socketio, "calculate", fail)
        with pytest.raises(RuntimeError, match="endpoint evaluation failed"):
            with prepare_parallel_neb(*endpoints, None, n_images=5, geo_int=False):
                pass

        assert len(fake_parallel_socketio.instances) == 3
        assert all(calc.server is None for calc in fake_parallel_socketio.instances)

    def test_gives_each_interior_image_its_own_socket(
        self, evaluated_endpoints: tuple[Atoms, Atoms]
    ) -> None:
        reactant, product = evaluated_endpoints

        with prepare_parallel_neb(
            reactant, product, None, n_images=6, geo_int=False
        ) as neb:
            interior = [image.calc for image in neb.images[1:-1]]

        assert len(interior) == 4
        assert all(isinstance(c, _FakeParallelSocketIOCalculator) for c in interior)
        assert len({id(c) for c in interior}) == 4

    def test_does_not_give_the_endpoints_sockets(
        self, evaluated_endpoints: tuple[Atoms, Atoms]
    ) -> None:
        """Two more clients would idle through a run for known energies."""
        reactant, product = evaluated_endpoints

        with prepare_parallel_neb(
            reactant, product, None, n_images=5, geo_int=False
        ) as neb:
            ends = [neb.images[0].calc, neb.images[-1].calc]

        assert not any(isinstance(c, _FakeParallelSocketIOCalculator) for c in ends)

    def test_closes_the_sockets_on_exit(
        self, evaluated_endpoints: tuple[Atoms, Atoms]
    ) -> None:
        reactant, product = evaluated_endpoints

        with prepare_parallel_neb(
            reactant, product, None, n_images=5, geo_int=False
        ) as neb:
            calcs = [image.calc for image in neb.images[1:-1]]

        assert all(c.server is None for c in calcs)

    def test_ignores_an_energy_left_over_from_the_other_endpoint(
        self, slab_endpoints: tuple[Atoms, Atoms]
    ) -> None:
        """Regression: a cached energy may belong to the other endpoint.

        optimise_reactant_product sends both endpoints through one calculator,
        so its cached result belongs to whichever of them went last, and
        trusting it blind handed the reactant the product's energy. Asking the
        calculator for a fresh one was no better: after the ``with`` block that
        opened it, the socket behind an endpoint is shut, and re-evaluating
        through it died on a closed log file rather than on anything legible.
        """
        reactant, product = slab_endpoints
        # The hop is symmetric, so lift the adatom to tell the two ends apart:
        # otherwise the reactant reading the product's energy looks correct.
        product.positions[-1, 2] += 0.2
        product.calc = EMT()
        expected = [reactant.get_potential_energy(), product.get_potential_energy()]
        assert expected[0] != pytest.approx(expected[1])

        # What the documented workflow does: price both endpoints through one
        # socket, then build the band once that socket has been closed.
        with socket_calculators(1, make_launcher=emt_launcher, timeout=120) as (calc,):
            for atoms in (reactant, product):  # product priced last, and cached
                atoms.calc = calc
                atoms.get_potential_energy()

        with prepare_parallel_neb(
            reactant,
            product,
            None,
            make_launcher=emt_launcher,
            n_images=4,
            geo_int=False,
            rm_ro_trans=False,
            timeout=120,
        ) as neb:
            got = [
                neb.images[0].get_potential_energy(),
                neb.images[-1].get_potential_energy(),
            ]

        assert got == pytest.approx(expected)

    def test_relaxes_the_same_band_as_the_serial_route(
        self, slab_endpoints: tuple[Atoms, Atoms], serial_slab_band: list[Atoms]
    ) -> None:
        """The whole point: same physics, evaluated concurrently.

        Runs the Al(100) hop from the README both ways and compares the
        converged profile image by image.
        """
        reactant, product = slab_endpoints

        with prepare_parallel_neb(
            reactant,
            product,
            None,
            make_launcher=emt_launcher,
            n_images=5,
            climb=True,
            rm_ro_trans=False,
            geo_int=False,
            timeout=120,
        ) as neb:
            parallel = optimise_neb(neb, fmax=0.05, steps=200, ts_traj="parallel.traj")

        assert [image.get_potential_energy() for image in parallel] == pytest.approx(
            [image.get_potential_energy() for image in serial_slab_band], abs=1e-6
        )


@pytest.mark.integration
def test_real_parallel_neb_matches_serial(
    slab_endpoints: tuple[Atoms, Atoms],
    local_socket_access: None,
    serial_slab_band: list[Atoms],
) -> None:
    """Exercise ASE's threaded NEB over independent real socket clients."""
    reactant, product = slab_endpoints

    with prepare_parallel_neb(
        reactant,
        product,
        None,
        make_launcher=emt_launcher,
        n_images=5,
        climb=True,
        rm_ro_trans=False,
        geo_int=False,
        timeout=120,
    ) as neb:
        parallel = optimise_neb(neb, fmax=0.05, steps=200, ts_traj="real-parallel.traj")

    assert [image.get_potential_energy() for image in parallel] == pytest.approx(
        [image.get_potential_energy() for image in serial_slab_band], abs=1e-6
    )


class TestPrepareThreadedNeb:
    @pytest.mark.parametrize(
        "missing", [(False, False), (True, False), (False, True), (True, True)]
    )
    def test_prices_missing_endpoints_before_building_and_priming_the_interior(
        self,
        evaluated_endpoints: tuple[Atoms, Atoms],
        monkeypatch: pytest.MonkeyPatch,
        missing: tuple[bool, bool],
    ) -> None:
        built = []
        sweeps = []
        original = NEB.get_forces

        def make_calc(index: int) -> EMT:
            built.append(index)
            return EMT()

        def get_forces(neb: NEB) -> np.ndarray:
            # IDPP temporarily evaluates this same band before our factory runs.
            if built:
                sweeps.append((neb, len(built)))
            return original(neb)

        monkeypatch.setattr(NEB, "get_forces", get_forces)
        for atoms, no_energy in zip(evaluated_endpoints, missing):
            if no_energy:
                atoms.calc = None
        neb = prepare_threaded_neb(
            *evaluated_endpoints, make_calc, n_images=5, geo_int=False
        )

        expected = [0] * sum(missing) + [0, 1, 2]
        assert built == expected
        assert [count for band, count in sweeps if band is neb] == [len(expected)]

    def test_gives_each_interior_image_its_own_calculator(
        self, evaluated_endpoints: tuple[Atoms, Atoms]
    ) -> None:
        """A shared calculator is exactly the race this function exists to avoid."""
        reactant, product = evaluated_endpoints
        built: dict[int, EMT] = {}

        def make_calc(index: int) -> EMT:
            built[index] = EMT()
            return built[index]

        neb = prepare_threaded_neb(reactant, product, make_calc, n_images=6, geo_int=False)

        interior = [image.calc for image in neb.images[1:-1]]
        assert sorted(built) == [0, 1, 2, 3]
        assert [id(c) for c in interior] == [id(built[i]) for i in range(4)]

    def test_relaxes_the_same_band_as_the_serial_route(
        self, slab_endpoints: tuple[Atoms, Atoms], serial_slab_band: list[Atoms]
    ) -> None:
        """The whole point: same physics, evaluated in threads."""
        reactant, product = slab_endpoints

        threaded = optimise_neb(
            prepare_threaded_neb(
                reactant,
                product,
                lambda index: EMT(),
                n_images=5,
                climb=True,
                rm_ro_trans=False,
                geo_int=False,
            ),
            fmax=0.05,
            steps=200,
            ts_traj="threaded.traj",
        )

        assert [image.get_potential_energy() for image in threaded] == pytest.approx(
            [image.get_potential_energy() for image in serial_slab_band], abs=1e-6
        )


@pytest.mark.usefixtures("fake_parallel_socketio")
class TestRestartParallelNeb:
    def test_builds_a_band_of_the_same_length(self, partial_band: list[Atoms]) -> None:
        with restart_parallel_neb(partial_band, None) as neb:
            assert isinstance(neb, NEB)
            assert len(neb.images) == len(partial_band)

    def test_asks_ase_to_spread_the_images(self, partial_band: list[Atoms]) -> None:
        with restart_parallel_neb(partial_band, None) as neb:
            assert neb.parallel is True

    def test_starts_from_the_band_it_was_given(self, partial_band: list[Atoms]) -> None:
        with restart_parallel_neb(partial_band, None, rm_ro_trans=False) as neb:
            for restarted, original in zip(neb.images, partial_band):
                assert restarted.positions == pytest.approx(original.positions)

    def test_gives_each_interior_image_its_own_socket(
        self, partial_band: list[Atoms]
    ) -> None:
        with restart_parallel_neb(partial_band, None) as neb:
            interior = [image.calc for image in neb.images[1:-1]]

        assert len(interior) == 3
        assert all(isinstance(c, _FakeParallelSocketIOCalculator) for c in interior)
        assert len({id(c) for c in interior}) == 3

    def test_reuses_the_endpoint_energies_stored_with_the_band(
        self, partial_band: list[Atoms]
    ) -> None:
        """A band off disk carries them, so no client is needed to price them.

        make_calc=None here means the servers have nothing behind them: if
        the endpoints were not pinned from the stored values this would hang
        or fail rather than pass.
        """
        expected = [
            partial_band[0].get_potential_energy(),
            partial_band[-1].get_potential_energy(),
        ]

        with restart_parallel_neb(partial_band, None) as neb:
            got = [
                neb.images[0].get_potential_energy(),
                neb.images[-1].get_potential_energy(),
            ]

        assert got == pytest.approx(expected)

    def test_does_not_give_the_endpoints_sockets(
        self, partial_band: list[Atoms]
    ) -> None:
        with restart_parallel_neb(partial_band, None) as neb:
            ends = [neb.images[0].calc, neb.images[-1].calc]

        assert not any(isinstance(c, _FakeParallelSocketIOCalculator) for c in ends)

    def test_closes_the_sockets_on_exit(self, partial_band: list[Atoms]) -> None:
        with restart_parallel_neb(partial_band, None) as neb:
            calcs = [image.calc for image in neb.images[1:-1]]

        assert all(c.server is None for c in calcs)

    def test_closes_the_sockets_when_the_block_raises(
        self, partial_band: list[Atoms]
    ) -> None:
        with (
            pytest.raises(RuntimeError, match="band diverged"),
            restart_parallel_neb(partial_band, None) as neb,
        ):
            calcs = [image.calc for image in neb.images[1:-1]]
            raise RuntimeError("band diverged")

        assert all(c.server is None for c in calcs)

    def test_leaves_the_callers_images_alone(self, partial_band: list[Atoms]) -> None:
        positions = [image.positions.copy() for image in partial_band]

        with restart_parallel_neb(partial_band, None):
            pass

        for image, before in zip(partial_band, positions):
            assert image.positions == pytest.approx(before)

    def test_resamples_when_asked(self, partial_band: list[Atoms]) -> None:
        with restart_parallel_neb(partial_band, None, n_images=7) as neb:
            assert len(neb.images) == 7
            assert len([i.calc for i in neb.images[1:-1]]) == 5

    def test_rejects_a_band_with_no_interior(self, partial_band: list[Atoms]) -> None:
        with (
            pytest.raises(ValueError, match="at least 3"),
            restart_parallel_neb([partial_band[0], partial_band[-1]], None),
        ):
            pass

    def test_relaxes_the_band_it_continues(
        self, slab_endpoints: tuple[Atoms, Atoms]
    ) -> None:
        """End to end: stop a band early, then pick it up over sockets."""
        reactant, product = slab_endpoints

        neb = prepare_neb(
            reactant,
            product,
            EMT(),
            n_images=5,
            climb=True,
            rm_ro_trans=False,
            geo_int=False,
        )
        with pytest.warns(ConvergenceWarning):
            partial = optimise_neb(neb, fmax=0.05, steps=3, ts_traj="partial_slab.traj")

        with restart_parallel_neb(
            partial,
            None,
            make_launcher=emt_launcher,
            climb=True,
            rm_ro_trans=False,
            timeout=120,
        ) as band:
            finished = optimise_neb(band, fmax=0.05, steps=200, ts_traj="finished.traj")

        assert finished[0].info["converged"] is True
        assert get_fmax(get_ts_image(finished, EMT())) < 0.05


class TestGetTsImage:
    def test_returns_the_highest_energy_image(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms]
    ) -> None:
        reactant, product = endpoints
        neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)
        images = list(neb.images)

        ts = get_ts_image(images, calc)

        energies = [image.get_potential_energy() for image in images]
        assert ts is images[int(np.argmax(energies))]

    def test_attaches_a_calculator_to_bare_images(
        self, calc: EMT, chain: list[Atoms]
    ) -> None:
        """Images read from a file have no calculator until one is given."""
        for atoms in chain:
            atoms.calc = None

        ts = get_ts_image(chain, calc)

        assert ts.calc is not None

    def test_uses_the_energies_the_images_carry(
        self, slab_endpoints: tuple[Atoms, Atoms]
    ) -> None:
        """A parallel band comes back with its sockets already closed."""
        reactant, product = slab_endpoints
        neb = prepare_neb(
            reactant, product, EMT(), n_images=5, rm_ro_trans=False, geo_int=False
        )
        images = optimise_neb(neb, fmax=0.5, steps=3, ts_traj="band.traj")

        ts = get_ts_image(images)

        energies = [image.get_potential_energy() for image in images]
        assert ts is images[int(np.argmax(energies))]

    def test_a_given_calculator_still_overrides(
        self, calc: EMT, chain: list[Atoms]
    ) -> None:
        """Passing one must re-evaluate, not defer to a stale cached energy."""
        for atoms in chain:
            atoms.calc = EMT()
            atoms.get_potential_energy()
        originals = [atoms.calc for atoms in chain]

        get_ts_image(chain, calc)

        assert all(
            atoms.calc is not original for atoms, original in zip(chain, originals)
        )


class TestSummariseNeb:
    @pytest.fixture
    def band(self) -> list[Atoms]:
        """A three-image band with a known profile, built by hand.

        Energies are attached directly, so the arithmetic under test is
        checked against numbers chosen rather than whatever EMT happens to
        give: reactant 1.0 eV, top 3.5 eV, product 2.0 eV.
        """
        images = []
        for energy in (1.0, 3.5, 2.0):
            atoms = Atoms("H", positions=[[0.0, 0.0, len(images) * 0.5]])
            atoms.calc = SinglePointCalculator(atoms, energy=energy)
            images.append(atoms)
        return images

    def test_computes_the_forward_barrier(self, band: list[Atoms]) -> None:
        assert summarise_neb(band).barrier == pytest.approx(2.5)

    def test_computes_the_reverse_barrier(self, band: list[Atoms]) -> None:
        assert summarise_neb(band).reverse_barrier == pytest.approx(1.5)

    def test_computes_the_reaction_energy(self, band: list[Atoms]) -> None:
        assert summarise_neb(band).reaction_energy == pytest.approx(1.0)

    def test_finds_the_top_image(self, band: list[Atoms]) -> None:
        assert summarise_neb(band).ts_index == 1

    def test_reports_absolute_energies(self, band: list[Atoms]) -> None:
        """Not shifted, so the caller can reference them where they like."""
        assert summarise_neb(band).energies == pytest.approx([1.0, 3.5, 2.0])

    def test_agrees_with_get_ts_image(
        self, calc: EMT, endpoints: tuple[Atoms, Atoms]
    ) -> None:
        """The barrier must be the one the TS image actually sits at."""
        reactant, product = endpoints
        neb = prepare_neb(reactant, product, calc, n_images=5, geo_int=False)
        with pytest.warns(ConvergenceWarning):
            images = optimise_neb(neb, fmax=0.05, steps=5, logfile=None)

        summary = summarise_neb(images)

        expected = (
            get_ts_image(images).get_potential_energy()
            - images[0].get_potential_energy()
        )
        assert summary.barrier == pytest.approx(expected)
        assert images[summary.ts_index] is get_ts_image(images)

    def test_flags_a_downhill_band_as_barrierless(self) -> None:
        """The top image is then an endpoint, and no saddle is there to refine."""
        images = []
        for energy in (3.0, 2.0, 1.0):
            atoms = Atoms("H", positions=[[0.0, 0.0, len(images) * 0.5]])
            atoms.calc = SinglePointCalculator(atoms, energy=energy)
            images.append(atoms)

        summary = summarise_neb(images)

        assert summary.is_barrierless is True
        assert summary.ts_index == 0
        assert summary.barrier == pytest.approx(0.0)

    def test_a_real_barrier_is_not_flagged(self, band: list[Atoms]) -> None:
        assert summarise_neb(band).is_barrierless is False

    def test_rejects_an_empty_band(self) -> None:
        with pytest.raises(ValueError, match="empty band"):
            summarise_neb([])

    def test_uses_the_energies_the_images_carry(self, band: list[Atoms]) -> None:
        """No calculator needed for a band that has already been relaxed."""
        summary = summarise_neb(band, calc=None)

        assert summary.barrier == pytest.approx(2.5)

    def test_falls_back_to_the_calculator_for_bare_images(
        self, calc: EMT, chain: list[Atoms]
    ) -> None:
        summary = summarise_neb(chain, calc)

        assert len(summary.energies) == len(chain)
        assert np.all(np.isfinite(summary.energies))

    def test_images_sharing_a_calculator_keep_their_own_energies(
        self, calc: EMT
    ) -> None:
        """Regression: a shared calculator holds only its last result.

        Every image reported that one number, so the band came back flat.
        """
        band, expected = [], []
        for stretch in (0.0, 0.2, 0.1):
            image = molecule("H2O")
            image.positions[1, 1] += stretch
            image.calc = calc
            expected.append(image.get_potential_energy())
            band.append(image)
        assert np.ptp(expected) > 0.1

        assert summarise_neb(band).energies == pytest.approx(expected)
        assert summarise_neb(band, EMT()).energies == pytest.approx(expected)

    def test_a_band_moved_for_plotting_keeps_its_stored_energies(
        self, band: list[Atoms]
    ) -> None:
        for image in band:
            image.positions += [1.0, 2.0, 3.0]

        assert summarise_neb(band).energies == pytest.approx([1.0, 3.5, 2.0])

    def test_prints_a_readable_summary(self, band: list[Atoms]) -> None:
        text = str(summarise_neb(band))

        assert "Barrier:         2.500 eV" in text
        assert "Reverse barrier: 1.500 eV" in text
        assert "Reaction energy: 1.000 eV" in text
        assert "TS image:        1 of 2" in text

    def test_a_thermoneutral_reaction_prints_without_a_sign(self) -> None:
        """-0.000 eV reads as a finding rather than as the rounding it is."""
        images = []
        for energy in (0.0, 1.0, -1e-9):
            atoms = Atoms("H", positions=[[0.0, 0.0, len(images) * 0.5]])
            atoms.calc = SinglePointCalculator(atoms, energy=energy)
            images.append(atoms)

        assert "Reaction energy: 0.000 eV" in str(summarise_neb(images))


class TestGetFmax:
    def test_matches_the_largest_per_atom_force(self, calc: EMT, water: Atoms) -> None:
        water.calc = calc

        fmax = get_fmax(water)

        forces = water.get_forces()
        assert fmax == pytest.approx(np.linalg.norm(forces, axis=1).max())

    def test_is_zero_for_a_relaxed_structure(self, calc: EMT, water: Atoms) -> None:
        relaxed = optimise_geom(water, calc, fmax=0.01)
        relaxed.calc = calc

        assert get_fmax(relaxed) < 0.01


class TestGetVibrations:
    def test_returns_one_frequency_per_degree_of_freedom(
        self, calc: EMT, water: Atoms
    ) -> None:
        freqs = get_vibrations(water, calc)

        assert len(freqs) == 3 * len(water)

    def test_does_not_modify_the_input(self, calc: EMT, water: Atoms) -> None:
        before = water.positions.copy()

        get_vibrations(water, calc)

        assert water.positions == pytest.approx(before)
        assert water.calc is None

    def test_leaves_no_cached_displacements_behind(
        self, calc: EMT, water: Atoms, tmp_path: Path
    ) -> None:
        """A stale cache from an earlier geometry would be reused silently.

        ASE empties the cache but keeps the directory, which is harmless: it
        is the displacement files that would be picked up again.
        """
        get_vibrations(water, calc)

        assert list((tmp_path / "vib").iterdir()) == []


class TestOptimiseTs:
    @pytest.mark.parametrize(
        ("sella_kwargs", "expected_internal"),
        [({}, False), ({"internal": True}, True)],
    )
    def test_passes_internal_coordinate_flag(
        self,
        monkeypatch: pytest.MonkeyPatch,
        calc: EMT,
        water: Atoms,
        sella_kwargs: dict[str, bool],
        expected_internal: bool,
    ) -> None:
        seen = {}

        class FakeSella:
            def __init__(self, atoms: Atoms, **kwargs: Any) -> None:
                seen["optimizer"] = (atoms, kwargs)

            def run(self, **kwargs: Any) -> bool:
                return True

        monkeypatch.setattr(tools_reaction, "Sella", FakeSella)
        monkeypatch.setattr(
            tools_reaction,
            "read",
            lambda trajectory, index: water.copy(),
        )

        optimise_ts(water, calc, **sella_kwargs)

        assert seen["optimizer"][1]["internal"] is expected_internal

    def test_returns_a_structure_and_keeps_the_trajectory(
        self, calc: EMT, water: Atoms
    ) -> None:
        ts = optimise_ts(water, calc, fmax=0.5, steps=2)

        assert len(ts) == len(water)
        assert Path("sella.traj").exists()

    def test_does_not_modify_the_input(self, calc: EMT, water: Atoms) -> None:
        before = water.positions.copy()

        optimise_ts(water, calc, fmax=0.5, steps=2)

        assert water.positions == pytest.approx(before)

    def test_prints_the_whole_of_a_large_energy(
        self, water: Atoms, capsys: pytest.CaptureFixture[str]
    ) -> None:
        class TotalEnergy(EMT):
            """Energies the size a DFT code reports, not EMT's few eV."""

            def calculate(self, *args: Any, **kwargs: Any) -> None:
                super().calculate(*args, **kwargs)
                self.results["energy"] -= 2075.0

        optimise_ts(water, TotalEnergy(), fmax=0.5, steps=1)

        assert re.search(r"Initial energy: -207\d\.\d{3} eV", capsys.readouterr().out)

    def test_records_convergence_on_the_result(self, calc: EMT, water: Atoms) -> None:
        ts = optimise_ts(water, calc, fmax=0.5, steps=2)

        assert ts.info["converged"] is True

    def test_a_logfile_takes_sellas_log_off_stdout(
        self, calc: EMT, water: Atoms, capsys: pytest.CaptureFixture[str]
    ) -> None:
        optimise_ts(water, calc, fmax=0.5, steps=2, logfile="ts.log")

        out = capsys.readouterr().out
        assert "Initial energy" in out  # the function's own lines stay
        assert "Step" not in out
        assert Path("ts.log").exists()

    def test_warns_and_records_when_it_runs_out_of_steps(self, calc: EMT) -> None:
        strained = molecule("H2O")
        strained.positions[1] += [0.5, 0.0, 0.0]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            warnings.filterwarnings(
                "ignore",
                message="Error reading persistent compilation cache entry.*",
                category=UserWarning,
            )
            with pytest.warns(ConvergenceWarning, match="Sella TS search"):
                ts = optimise_ts(strained, calc, fmax=1e-4, steps=2)

        assert ts.info["converged"] is False

    def test_raises_instead_when_asked(self, calc: EMT) -> None:
        strained = molecule("H2O")
        strained.positions[1] += [0.5, 0.0, 0.0]

        with pytest.raises(ConvergenceError, match="Sella TS search"):
            optimise_ts(strained, calc, fmax=1e-4, steps=2, raise_on_unconverged=True)


class TestOptimiseIrc:
    def test_runs_separate_copies_before_reading_either_trajectory(
        self, monkeypatch: pytest.MonkeyPatch, calc: EMT, water: Atoms
    ) -> None:
        original_positions = water.positions.copy()
        events = []
        optimisers = []

        class RecordingIRC:
            def __init__(self, atoms: Atoms, **kwargs: Any) -> None:
                self.atoms = atoms
                self.options = kwargs
                self.initial_positions = atoms.positions.copy()
                optimisers.append(self)
                events.append(("construct", kwargs["trajectory"]))

            def run(self, **kwargs: Any) -> bool:
                self.run_options = kwargs
                events.append(("run", kwargs["direction"]))
                self.atoms.positions += 1.0
                return kwargs["direction"] == "reverse"

        def read_path(trajectory: str, index: str) -> list[Atoms]:
            assert index == ":"
            events.append(("read", trajectory))
            return [water.copy()]

        monkeypatch.setattr(tools_reaction, "IRC", RecordingIRC)
        monkeypatch.setattr(tools_reaction, "read", read_path)
        with pytest.warns(ConvergenceWarning, match="Forward IRC"):
            forward, reverse = optimise_irc(
                water,
                calc,
                fmax=0.03,
                steps=17,
                dx=0.04,
                eta=2e-4,
                gamma=0.2,
                keep_going=False,
                irc_f_traj="forward.traj",
                irc_r_traj="reverse.traj",
                logfile="directions.log",
            )

        assert events == [
            ("construct", "forward.traj"),
            ("run", "forward"),
            ("construct", "reverse.traj"),
            ("run", "reverse"),
            ("read", "forward.traj"),
            ("read", "reverse.traj"),
        ]
        assert optimisers[0].atoms is not optimisers[1].atoms
        for optimiser, direction in zip(optimisers, ("forward", "reverse")):
            assert optimiser.atoms is not water
            assert optimiser.atoms.calc is calc
            assert optimiser.initial_positions == pytest.approx(original_positions)
            assert optimiser.options == {
                "trajectory": f"{direction}.traj",
                "logfile": "directions.log",
                "dx": 0.04,
                "eta": 2e-4,
                "gamma": 0.2,
                "keep_going": False,
            }
            assert optimiser.run_options == {
                "fmax": 0.03, "steps": 17, "direction": direction
            }
        assert water.positions == pytest.approx(original_positions)
        assert water.calc is None
        assert forward[0].info["converged"] is False
        assert reverse[0].info["converged"] is True

    def test_returns_both_directions(self, calc: EMT, water: Atoms) -> None:
        with pytest.warns(ConvergenceWarning):
            forward, reverse = optimise_irc(water, calc, fmax=0.5, steps=2)

        assert len(forward) >= 1
        assert len(reverse) >= 1
        assert Path("irc_f.traj").exists()
        assert Path("irc_r.traj").exists()

    def test_the_halves_stitch_into_one_path(self, calc: EMT, water: Atoms) -> None:
        """The point of returning them: stitch_path takes it from here."""
        with pytest.warns(ConvergenceWarning):
            forward, reverse = optimise_irc(water, calc, fmax=0.5, steps=2)

        path = stitch_path(reverse, forward)

        assert len(path) == len(forward) + len(reverse) - 1

    def test_both_directions_share_one_logfile(
        self, calc: EMT, water: Atoms, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.warns(ConvergenceWarning):
            optimise_irc(water, calc, fmax=0.5, steps=2, logfile="irc.log")

        out = capsys.readouterr().out
        assert "Running IRC forward" in out and "Running IRC reverse" in out
        assert "Step" not in out
        assert Path("irc.log").exists()

    def test_reports_the_two_directions_separately(self, calc: EMT) -> None:
        """One direction commonly reaches its minimum while the other does not.

        Both checks run from the same line, so only the differing message
        keeps the warnings module from collapsing them into one.
        """
        strained = molecule("H2O")
        strained.positions[1] += [0.5, 0.0, 0.0]

        with pytest.warns(ConvergenceWarning) as caught:
            forward, reverse = optimise_irc(strained, calc, fmax=1e-4, steps=1, dx=0.05)

        messages = [
            str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)
        ]
        assert sum("Forward IRC" in m for m in messages) == 1
        assert sum("Reverse IRC" in m for m in messages) == 1
        assert all(image.info["converged"] is False for image in (*forward, *reverse))

    def test_runs_both_directions_before_raising(self, calc: EMT) -> None:
        """The reverse run is already paid for by the time the check fires."""
        strained = molecule("H2O")
        strained.positions[1] += [0.5, 0.0, 0.0]

        with pytest.raises(ConvergenceError, match="Forward IRC"):
            optimise_irc(
                strained, calc, fmax=1e-4, steps=1, dx=0.05, raise_on_unconverged=True
            )

        assert Path("irc_r.traj").exists()
