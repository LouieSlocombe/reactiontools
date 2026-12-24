"""Tests for reactiontools.tools_plumed."""

import importlib.util
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import pytest
from ase import Atoms, units
from ase.build import molecule
from ase.calculators.emt import EMT
from ase.md.langevin import Langevin

from reactiontools import (
    PLUMED_ASE_UNITS,
    combine_colvar_files,
    find_molecules,
    plumed_calculator,
    plumed_metad_input,
    plumed_selection,
    run_opes_fes,
    run_opes_reweighting,
    run_sum_hills,
    sum_hills_files,
)

# Skip only the biased runs: the input builder is string handling and works
# without PLUMED, as does everything else in the module.
plumed_required = pytest.mark.skipif(
    importlib.util.find_spec("plumed") is None,
    reason="needs the plumed Python module; see docs/installation.md",
)


class TestPlumedSelection:
    @pytest.mark.parametrize(
        "indices, expected",
        [
            ([0], "1"),
            ([0, 1, 2], "1-3"),
            ([0, 2, 4], "1,3,5"),
            ([0, 1, 2, 5], "1-3,6"),
            ([0, 1, 5, 6, 7, 20], "1-2,6-8,21"),
        ],
    )
    def test_formats_runs_compactly(self, indices: list[int], expected: str) -> None:
        assert plumed_selection(indices) == expected

    def test_converts_to_one_based_indexing(self) -> None:
        """PLUMED counts atoms from 1, ASE from 0."""
        assert plumed_selection([0]) == "1"

    def test_sorts_the_input(self) -> None:
        assert plumed_selection([4, 3, 0, 1, 2]) == "1-5"

    def test_collapses_duplicates(self) -> None:
        assert plumed_selection([0, 0, 1, 1, 2]) == "1-3"

    def test_accepts_a_numpy_array(self) -> None:
        """find_molecules returns integer arrays, which must feed straight in."""
        assert plumed_selection(np.array([0, 1, 2])) == "1-3"

    def test_accepts_a_generator(self) -> None:
        assert plumed_selection(i for i in range(3)) == "1-3"

    def test_rejects_an_empty_selection(self) -> None:
        with pytest.raises(ValueError, match="empty atom selection"):
            plumed_selection([])


class TestFindMolecules:
    def test_finds_a_single_molecule(self, water: Atoms) -> None:
        groups = find_molecules(water)

        assert len(groups) == 1
        assert sorted(groups[0]) == [0, 1, 2]

    def test_separates_two_distant_molecules(self) -> None:
        first = molecule("H2O")
        second = molecule("H2O")
        second.positions += [20.0, 0.0, 0.0]

        groups = find_molecules(first + second)

        assert len(groups) == 2
        assert sorted(len(g) for g in groups) == [3, 3]

    def test_groups_partition_every_atom(self) -> None:
        atoms = molecule("H2O") + molecule("CH4")
        atoms.positions[3:] += [20.0, 0.0, 0.0]

        groups = find_molecules(atoms)

        assert sorted(np.concatenate(groups)) == list(range(len(atoms)))

    def test_isolated_atoms_are_their_own_groups(self) -> None:
        atoms = Atoms("H3", positions=[[0, 0, 0], [20, 0, 0], [40, 0, 0]])

        assert len(find_molecules(atoms)) == 3

    def test_output_feeds_plumed_selection(self, water: Atoms) -> None:
        """The two helpers are meant to be chained."""
        group = find_molecules(water)[0]

        assert plumed_selection(group) == "1-3"


class TestRunSumHills:
    def test_builds_the_expected_command(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
    ) -> None:
        run_sum_hills(hills="HILLS", outfile="fes.dat", verbose=False)

        cmd, _ = recorded_subprocess[0]
        assert cmd == [
            "plumed",
            "sum_hills",
            "--hills",
            "HILLS",
            "--outfile",
            "fes.dat",
            "--mintozero",
        ]

    def test_mintozero_is_optional(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
    ) -> None:
        run_sum_hills(mintozero=False, verbose=False)

        cmd, _ = recorded_subprocess[0]
        assert "--mintozero" not in cmd

    def test_accepts_path_objects(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
        tmp_path: Path,
    ) -> None:
        run_sum_hills(
            hills=tmp_path / "HILLS", outfile=tmp_path / "fes.dat", verbose=False
        )

        cmd, _ = recorded_subprocess[0]
        assert all(isinstance(part, str) for part in cmd)
        assert str(tmp_path / "HILLS") in cmd

    def test_checks_the_exit_status(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
    ) -> None:
        """A failed sum_hills must not pass silently."""
        run_sum_hills(verbose=False)

        _, kwargs = recorded_subprocess[0]
        assert kwargs["check"] is True

    def test_returns_the_command_line(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
    ) -> None:
        returned = run_sum_hills(
            hills="HILLS", outfile="fes.dat", mintozero=False, verbose=False
        )

        assert returned == "plumed sum_hills --hills HILLS --outfile fes.dat"

    def test_verbose_prints_the_command(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        run_sum_hills(verbose=True)

        assert "plumed sum_hills" in capsys.readouterr().out

    def test_quiet_by_default_when_verbose_is_false(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        run_sum_hills(verbose=False)

        assert capsys.readouterr().out == ""

    @pytest.mark.parametrize(
        "runner, options",
        [
            (run_sum_hills, {}),
            (run_opes_fes, {}),
            (run_opes_reweighting, {"sigma": 0.2, "kt": 1.0}),
        ],
    )
    def test_propagates_a_plumed_failure(
        self,
        monkeypatch: pytest.MonkeyPatch,
        runner: Callable[..., str],
        options: dict[str, Any],
    ) -> None:
        def fake_run(cmd: list[str], **kwargs: Any) -> NoReturn:
            raise subprocess.CalledProcessError(1, cmd)

        monkeypatch.setattr(subprocess, "run", fake_run)

        with pytest.raises(subprocess.CalledProcessError):
            runner(verbose=False, **options)


class TestPlumedMetadInput:
    def test_builds_the_expected_lines(self) -> None:
        lines = plumed_metad_input(
            cvs=["d1: DISTANCE ATOMS=1,2"],
            sigma=0.05,
            height=0.02,
            pace=100,
            biasfactor=10,
            temperature=300,
        )

        assert lines == [
            PLUMED_ASE_UNITS,
            "d1: DISTANCE ATOMS=1,2",
            (
                "METAD ARG=d1 SIGMA=0.05 HEIGHT=0.02 PACE=100 FILE=HILLS "
                "BIASFACTOR=10 TEMP=300"
            ),
            "PRINT ARG=d1 FILE=COLVAR STRIDE=10",
        ]

    def test_declares_ase_units_first(self) -> None:
        """Without it PLUMED reads and writes nm and kJ/mol, not A and eV."""
        lines = plumed_metad_input(
            cvs=["d: DISTANCE ATOMS=1,2"], sigma=0.1, height=0.01, pace=10
        )

        assert lines[0] == PLUMED_ASE_UNITS

    def test_units_can_be_turned_off(self) -> None:
        lines = plumed_metad_input(
            cvs=["d: DISTANCE ATOMS=1,2"], sigma=0.1, height=0.01, pace=10, units=False
        )

        assert PLUMED_ASE_UNITS not in lines

    def test_biases_every_collective_variable(self) -> None:
        lines = plumed_metad_input(
            cvs=["d1: DISTANCE ATOMS=1,2", "t1: TORSION ATOMS=1,2,3,4"],
            sigma=[0.05, 0.1],
            height=0.02,
            pace=100,
        )

        metad = next(line for line in lines if line.startswith("METAD"))
        assert "ARG=d1,t1" in metad
        assert "SIGMA=0.05,0.1" in metad

    def test_one_sigma_covers_every_variable(self) -> None:
        lines = plumed_metad_input(
            cvs=["a: DISTANCE ATOMS=1,2", "b: DISTANCE ATOMS=3,4"],
            sigma=0.07,
            height=0.02,
            pace=100,
        )

        assert "SIGMA=0.07,0.07" in next(
            line for line in lines if line.startswith("METAD")
        )

    def test_hills_default_matches_run_sum_hills(self) -> None:
        """The two ends of the workflow have to agree without being told to."""
        lines = plumed_metad_input(
            cvs=["d: DISTANCE ATOMS=1,2"], sigma=0.1, height=0.01, pace=10
        )

        assert "FILE=HILLS" in next(line for line in lines if line.startswith("METAD"))

    def test_plain_metadynamics_has_no_bias_factor(self) -> None:
        lines = plumed_metad_input(
            cvs=["d: DISTANCE ATOMS=1,2"], sigma=0.1, height=0.01, pace=10
        )

        assert "BIASFACTOR" not in " ".join(lines)

    def test_the_colvar_print_can_be_dropped(self) -> None:
        lines = plumed_metad_input(
            cvs=["d: DISTANCE ATOMS=1,2"], sigma=0.1, height=0.01, pace=10, colvar=None
        )

        assert not any(line.startswith("PRINT") for line in lines)

    def test_extra_keywords_land_on_the_metad_line(self) -> None:
        lines = plumed_metad_input(
            cvs=["d: DISTANCE ATOMS=1,2"],
            sigma=0.1,
            height=0.01,
            pace=10,
            metad_extra="GRID_MIN=0 GRID_MAX=8",
        )

        assert next(line for line in lines if line.startswith("METAD")).endswith(
            "GRID_MIN=0 GRID_MAX=8"
        )

    def test_extra_lines_are_appended(self) -> None:
        lines = plumed_metad_input(
            cvs=["d: DISTANCE ATOMS=1,2"],
            sigma=0.1,
            height=0.01,
            pace=10,
            extra=["FLUSH STRIDE=100"],
        )

        assert lines[-1] == "FLUSH STRIDE=100"

    def test_accepts_a_selection_from_plumed_selection(self) -> None:
        """The two are meant to be used together."""
        cv = f"c1: COORDINATION GROUPA={plumed_selection([0, 1, 2])} GROUPB=4"

        lines = plumed_metad_input(cvs=[cv], sigma=0.1, height=0.01, pace=10)

        assert "c1: COORDINATION GROUPA=1-3 GROUPB=4" in lines
        assert "ARG=c1" in next(line for line in lines if line.startswith("METAD"))

    def test_rejects_an_empty_variable_list(self) -> None:
        with pytest.raises(ValueError, match="at least one collective"):
            plumed_metad_input(cvs=[], sigma=0.1, height=0.01, pace=10)

    def test_rejects_an_unlabelled_variable(self) -> None:
        with pytest.raises(ValueError, match="no label"):
            plumed_metad_input(
                cvs=["DISTANCE ATOMS=1,2"], sigma=0.1, height=0.01, pace=10
            )

    def test_rejects_duplicate_labels(self) -> None:
        with pytest.raises(ValueError, match="unique"):
            plumed_metad_input(
                cvs=["d: DISTANCE ATOMS=1,2", "d: DISTANCE ATOMS=3,4"],
                sigma=[0.1, 0.1],
                height=0.01,
                pace=10,
            )

    def test_rejects_a_sigma_per_variable_mismatch(self) -> None:
        with pytest.raises(ValueError, match="2 sigmas for 1"):
            plumed_metad_input(
                cvs=["d: DISTANCE ATOMS=1,2"], sigma=[0.1, 0.2], height=0.01, pace=10
            )

    def test_well_tempered_needs_a_temperature(self) -> None:
        with pytest.raises(ValueError, match="needs temperature"):
            plumed_metad_input(
                cvs=["d: DISTANCE ATOMS=1,2"],
                sigma=0.1,
                height=0.01,
                pace=10,
                biasfactor=10,
            )

    def test_rejects_a_bias_factor_of_one_or_less(self) -> None:
        with pytest.raises(ValueError, match="greater than 1"):
            plumed_metad_input(
                cvs=["d: DISTANCE ATOMS=1,2"],
                sigma=0.1,
                height=0.01,
                pace=10,
                biasfactor=1,
                temperature=300,
            )


@pytest.fixture
def dimer() -> Atoms:
    """Two copper atoms in a box, cheap to run biased dynamics on."""
    return Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )


@pytest.fixture
def metad_lines() -> list[str]:
    """Well-tempered metadynamics along the dimer's bond length."""
    return plumed_metad_input(
        cvs=["d1: DISTANCE ATOMS=1,2"],
        sigma=0.1,
        height=0.05,
        pace=5,
        biasfactor=8,
        temperature=300,
    )


def test_rejected_plumed_input_puts_the_calculator_back(
    dimer: Atoms, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PLUMED parses its input after ASE has attached the biased calculator."""

    class RejectingPlumed:
        def __init__(self, atoms: Atoms, **kwargs: Any) -> None:
            atoms.calc = self
            raise RuntimeError("unknown action")

    monkeypatch.setattr("reactiontools.tools_plumed.Plumed", RejectingPlumed)
    original = dimer.calc = EMT()

    with pytest.raises(RuntimeError, match="unknown action"):
        with plumed_calculator(dimer, original, ["NONSENSE"], timestep=1.0):
            pass

    assert dimer.calc is original


@pytest.mark.integration
@plumed_required
class TestPlumedCalculator:
    def test_biases_a_dynamics_run_and_deposits_hills(
        self,
        dimer: Atoms,
        metad_lines: list[str],
        tmp_path: Path,
    ) -> None:
        with plumed_calculator(
            dimer,
            EMT(),
            metad_lines,
            timestep=1.0 * units.fs,
            temperature=300,
            log="plumed.log",
        ):
            Langevin(dimer, 1.0 * units.fs, temperature_K=300, friction=0.02).run(30)

        hills = [
            line
            for line in (tmp_path / "HILLS").read_text().splitlines()
            if not line.startswith("#")
        ]
        assert len(hills) > 0

    def test_attaches_the_biased_calculator_for_the_block(
        self,
        dimer: Atoms,
        metad_lines: list[str],
    ) -> None:
        with plumed_calculator(
            dimer, EMT(), metad_lines, timestep=1.0 * units.fs, log="plumed.log"
        ) as biased:
            assert dimer.calc is biased

    def test_puts_the_original_calculator_back(
        self,
        dimer: Atoms,
        metad_lines: list[str],
    ) -> None:
        """Regression: an ASE calculator given atoms= hangs itself on them.

        Reading dimer.calc after constructing the Plumed calculator therefore
        captured the biased one, and the block restored it over itself.
        """
        original = EMT()
        dimer.calc = original

        with plumed_calculator(
            dimer, original, metad_lines, timestep=1.0 * units.fs, log="plumed.log"
        ):
            pass

        assert dimer.calc is original

    def test_leaves_atoms_without_a_calculator_as_it_found_them(
        self,
        dimer: Atoms,
        metad_lines: list[str],
    ) -> None:
        with plumed_calculator(
            dimer, EMT(), metad_lines, timestep=1.0 * units.fs, log="plumed.log"
        ):
            pass

        assert dimer.calc is None

    def test_restores_and_flushes_when_the_run_raises(
        self,
        dimer: Atoms,
        metad_lines: list[str],
        tmp_path: Path,
    ) -> None:
        """A blown-up simulation must not also lose the hills it did deposit."""
        with (
            pytest.raises(RuntimeError, match="blew up"),
            plumed_calculator(
                dimer,
                EMT(),
                metad_lines,
                timestep=1.0 * units.fs,
                temperature=300,
                log="plumed.log",
            ),
        ):
            Langevin(dimer, 1.0 * units.fs, temperature_K=300, friction=0.02).run(30)
            raise RuntimeError("simulation blew up")

        assert dimer.calc is None
        assert (tmp_path / "HILLS").exists()
        assert [
            line
            for line in (tmp_path / "HILLS").read_text().splitlines()
            if not line.startswith("#")
        ]

    def test_writes_the_collective_variable_in_angstrom(
        self,
        dimer: Atoms,
        metad_lines: list[str],
        tmp_path: Path,
    ) -> None:
        """The UNITS line is what makes this A rather than PLUMED's nm."""
        with plumed_calculator(
            dimer,
            EMT(),
            metad_lines,
            timestep=1.0 * units.fs,
            temperature=300,
            log="plumed.log",
        ):
            Langevin(dimer, 1.0 * units.fs, temperature_K=300, friction=0.02).run(20)

        rows = [
            line
            for line in (tmp_path / "COLVAR").read_text().splitlines()
            if not line.startswith("#")
        ]
        assert float(rows[0].split()[1]) == pytest.approx(2.5, abs=0.2)

    def test_without_the_units_line_it_comes_back_in_nanometres(
        self,
        dimer: Atoms,
        tmp_path: Path,
    ) -> None:
        """Guards the test above: 2.5 A is 0.25 nm, a factor of ten apart."""
        lines = plumed_metad_input(
            cvs=["d1: DISTANCE ATOMS=1,2"], sigma=0.01, height=0.05, pace=5, units=False
        )

        with plumed_calculator(
            dimer, EMT(), lines, timestep=1.0 * units.fs, log="plumed.log"
        ):
            Langevin(dimer, 1.0 * units.fs, temperature_K=300, friction=0.02).run(20)

        rows = [
            line
            for line in (tmp_path / "COLVAR").read_text().splitlines()
            if not line.startswith("#")
        ]
        assert float(rows[0].split()[1]) == pytest.approx(0.25, abs=0.02)

    def test_the_bias_changes_the_forces(
        self,
        dimer: Atoms,
        metad_lines: list[str],
    ) -> None:
        """Otherwise the run is just unbiased dynamics with extra files."""
        unbiased = EMT()
        dimer.calc = unbiased
        plain = dimer.get_forces().copy()

        with plumed_calculator(
            dimer,
            unbiased,
            metad_lines,
            timestep=1.0 * units.fs,
            temperature=300,
            log="plumed.log",
        ):
            Langevin(dimer, 1.0 * units.fs, temperature_K=300, friction=0.02).run(20)
            biased_forces = dimer.get_forces().copy()

        assert not np.allclose(plain, biased_forces)


class TestRunSumHillsOptions:
    def test_stride_asks_for_a_series(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
    ) -> None:
        run_sum_hills(stride=100, verbose=False)

        cmd, _ = recorded_subprocess[0]
        assert "--stride" in cmd
        assert cmd[cmd.index("--stride") + 1] == "100"

    def test_nohistory_is_optional(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
    ) -> None:
        run_sum_hills(stride=100, nohistory=True, verbose=False)

        assert "--nohistory" in recorded_subprocess[0][0]

    def test_grid_bounds_are_passed_through(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
    ) -> None:
        run_sum_hills(grid_min=1.5, grid_max=6.0, grid_bin=500, verbose=False)

        cmd, _ = recorded_subprocess[0]
        assert cmd[cmd.index("--min") + 1] == "1.5"
        assert cmd[cmd.index("--max") + 1] == "6.0"
        assert cmd[cmd.index("--bin") + 1] == "500"

    def test_grid_bounds_take_one_value_per_variable(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
    ) -> None:
        """A two-dimensional surface needs a bound for each variable."""
        run_sum_hills(
            grid_min=[1.0, -3.14],
            grid_max=[6.0, 3.14],
            grid_bin=[200, 100],
            verbose=False,
        )

        cmd, _ = recorded_subprocess[0]
        assert cmd[cmd.index("--min") + 1] == "1.0,-3.14"
        assert cmd[cmd.index("--max") + 1] == "6.0,3.14"
        assert cmd[cmd.index("--bin") + 1] == "200,100"

    def test_idw_selects_the_variables_to_keep(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
    ) -> None:
        run_sum_hills(idw="d1", kt=0.0259, verbose=False)

        cmd, _ = recorded_subprocess[0]
        assert cmd[cmd.index("--idw") + 1] == "d1"
        assert cmd[cmd.index("--kt") + 1] == "0.0259"

    def test_idw_accepts_several_labels(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
    ) -> None:
        run_sum_hills(idw=["d1", "t1"], kt=0.0259, verbose=False)

        cmd, _ = recorded_subprocess[0]
        assert cmd[cmd.index("--idw") + 1] == "d1,t1"

    def test_kt_without_idw_is_refused(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
    ) -> None:
        """Alone it would quietly do nothing; kt needs idw to mean anything."""
        with pytest.raises(ValueError, match="only applies when idw"):
            run_sum_hills(kt=0.0259, verbose=False)

        assert recorded_subprocess == []

    def test_negbias_is_optional(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
    ) -> None:
        run_sum_hills(negbias=True, verbose=False)

        assert "--negbias" in recorded_subprocess[0][0]

    def test_extra_arguments_are_appended(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
    ) -> None:
        run_sum_hills(extra=["--fmt", "%14.9f"], verbose=False)

        assert recorded_subprocess[0][0][-2:] == ["--fmt", "%14.9f"]

    def test_the_plain_command_is_unchanged(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
    ) -> None:
        """None of the new options may appear unless they were asked for."""
        run_sum_hills(verbose=False)

        cmd, _ = recorded_subprocess[0]
        assert cmd == [
            "plumed",
            "sum_hills",
            "--hills",
            "HILLS",
            "--outfile",
            "fes.dat",
            "--mintozero",
        ]


class TestSumHillsFiles:
    def _touch(self, tmp_path: Path, names: Sequence[str]) -> None:
        for name in names:
            (tmp_path / name).write_text("#! FIELDS d1 file.free\n")

    def test_collects_a_strided_series(self, tmp_path: Path) -> None:
        self._touch(tmp_path, [f"fes.dat{i}.dat" for i in range(4)])

        found = sum_hills_files(tmp_path / "fes.dat")

        assert [path.name for path in found] == [
            "fes.dat0.dat",
            "fes.dat1.dat",
            "fes.dat2.dat",
            "fes.dat3.dat",
        ]

    def test_orders_numerically_not_lexicographically(self, tmp_path: Path) -> None:
        """Regression: sorted() puts fes.dat10.dat before fes.dat2.dat.

        For a convergence series the order is the entire point, so getting it
        wrong scrambles the answer without ever looking wrong.
        """
        self._touch(tmp_path, [f"fes.dat{i}.dat" for i in range(12)])

        found = sum_hills_files(tmp_path / "fes.dat")

        indices = [int(p.name[len("fes.dat") : -len(".dat")]) for p in found]
        assert indices == list(range(12))

    def test_a_stem_outfile_gives_tidier_names(self, tmp_path: Path) -> None:
        self._touch(tmp_path, [f"fes{i}.dat" for i in range(3)])

        found = sum_hills_files(tmp_path / "fes")

        assert [path.name for path in found] == ["fes0.dat", "fes1.dat", "fes2.dat"]

    def test_an_unstrided_run_has_no_series(self, tmp_path: Path) -> None:
        self._touch(tmp_path, ["fes.dat"])

        assert sum_hills_files(tmp_path / "fes.dat") == []

    def test_ignores_unrelated_files(self, tmp_path: Path) -> None:
        self._touch(
            tmp_path,
            [
                "fes.dat0.dat",
                "fes.dat1.dat",
                "HILLS",
                "COLVAR",
                "other0.dat",
                "fes.datX.dat",
            ],
        )

        found = sum_hills_files(tmp_path / "fes.dat")

        assert [path.name for path in found] == ["fes.dat0.dat", "fes.dat1.dat"]

    def test_looks_in_the_working_directory_by_default(self, tmp_path: Path) -> None:
        """The autouse fixture puts us in tmp_path, as run_sum_hills assumes."""
        self._touch(tmp_path, ["fes.dat0.dat", "fes.dat1.dat"])

        assert len(sum_hills_files()) == 2


class TestCombineColvarFiles:
    HEADER = [
        "#! FIELDS time cv_x metad.bias",
        "#! SET min_cv_x -pi",
        "#! SET max_cv_x pi",
    ]

    @staticmethod
    def _write(path: Path, header: Sequence[str], rows: Sequence[str]) -> Path:
        path.write_text("\n".join([*header, *rows]) + "\n")
        return path

    def test_merges_sorted_by_time_keeping_one_header_block(
        self, tmp_path: Path
    ) -> None:
        first = self._write(tmp_path / "COLVAR.0", self.HEADER,
                            ["0.0 0.1 0.0", "2.0 0.3 0.2"])
        second = self._write(tmp_path / "COLVAR.1", self.HEADER,
                             ["1.0 0.2 0.1"])

        merged = combine_colvar_files([first, second], tmp_path / "COLVAR")

        lines = merged.read_text().splitlines()
        assert lines[:3] == self.HEADER
        assert lines[3:] == ["0.0 0.1 0.0", "1.0 0.2 0.1", "2.0 0.3 0.2"]

    def test_unsorted_mode_keeps_walkers_contiguous(self, tmp_path: Path) -> None:
        # The cat-recipe layout --blocks wants: one block per walker.
        first = self._write(tmp_path / "COLVAR.0", self.HEADER,
                            ["0.0 0.1 0.0", "2.0 0.3 0.2"])
        second = self._write(tmp_path / "COLVAR.1", self.HEADER,
                             ["1.0 0.2 0.1"])

        merged = combine_colvar_files([first, second], tmp_path / "COLVAR",
                                      sort_by_time=False)

        assert merged.read_text().splitlines()[3:] == [
            "0.0 0.1 0.0", "2.0 0.3 0.2", "1.0 0.2 0.1"
        ]

    def test_the_time_sort_is_stable(self, tmp_path: Path) -> None:
        # Walkers print on the same stride, so equal times are the common
        # case, and a stable sort keeps each instant in walker order.
        first = self._write(tmp_path / "COLVAR.0", self.HEADER,
                            ["1.0 0.1 0.0"])
        second = self._write(tmp_path / "COLVAR.1", self.HEADER,
                             ["1.0 0.2 0.1"])

        merged = combine_colvar_files([first, second], tmp_path / "COLVAR")

        assert merged.read_text().splitlines()[3:] == [
            "1.0 0.1 0.0", "1.0 0.2 0.1"
        ]

    def test_interior_reheaders_and_blank_lines_are_dropped(
        self, tmp_path: Path
    ) -> None:
        # A restarted walker re-prints its header block mid-file.
        first = self._write(
            tmp_path / "COLVAR.0", self.HEADER,
            ["0.0 0.1 0.0", "", *self.HEADER, "1.0 0.2 0.1"],
        )

        merged = combine_colvar_files([first], tmp_path / "COLVAR")

        lines = merged.read_text().splitlines()
        assert lines == [*self.HEADER, "0.0 0.1 0.0", "1.0 0.2 0.1"]

    def test_mismatched_header_blocks_are_rejected(self, tmp_path: Path) -> None:
        first = self._write(tmp_path / "COLVAR.0", self.HEADER, ["0.0 0.1 0.0"])
        second = self._write(tmp_path / "COLVAR.1",
                             ["#! FIELDS time cv_y metad.bias"],
                             ["0.0 0.1 0.0"])

        with pytest.raises(ValueError, match="different header block"):
            combine_colvar_files([first, second], tmp_path / "COLVAR")

    def test_a_file_without_a_fields_header_is_rejected(
        self, tmp_path: Path
    ) -> None:
        bare = self._write(tmp_path / "COLVAR.0", [], ["0.0 0.1 0.0"])

        with pytest.raises(ValueError, match="FIELDS header"):
            combine_colvar_files([bare], tmp_path / "COLVAR")

    def test_no_files_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="at least one"):
            combine_colvar_files([], tmp_path / "COLVAR")

    def test_refuses_to_overwrite_an_input(self, tmp_path: Path) -> None:
        first = self._write(tmp_path / "COLVAR", self.HEADER, ["0.0 0.1 0.0"])

        with pytest.raises(ValueError, match="one of the inputs"):
            combine_colvar_files([first], tmp_path / "COLVAR")

    def test_a_non_numeric_time_is_rejected_when_sorting(
        self, tmp_path: Path
    ) -> None:
        first = self._write(tmp_path / "COLVAR.0", self.HEADER,
                            ["oops 0.1 0.0"])

        with pytest.raises(ValueError, match="non-numeric time"):
            combine_colvar_files([first], tmp_path / "COLVAR")
