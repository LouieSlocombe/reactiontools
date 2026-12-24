"""Tests for the bundled OPES post-processing scripts and the runner for them."""

import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from reactiontools import plumed_input_2pt_2d
from reactiontools.opes import script_path
from reactiontools.tools_fes import as_fes
from reactiontools.tools_plumed import (
    _opes_fes_command,
    _opes_reweighting_command,
    combine_colvar_files,
    run_opes_fes,
    run_opes_reweighting,
)

#: A state file as ``OPES_METAD`` writes one: two kernels, the first twice the
#: height of the second, on a pair of non-periodic CVs.
TWO_KERNEL_STATE = """\
#! FIELDS time cv_diff1 cv_diff2 sigma_cv_diff1 sigma_cv_diff2 height
#! SET action OPES_METAD_state
#! SET biasfactor 10
#! SET epsilon 0.001
#! SET kernel_cutoff 5.0
#! SET compression_threshold 1
#! SET zed 0.5
#! SET sum_weights 100
#! SET sum_weights2 100
#! SET counter 100
0 -0.6 0.5 0.1 0.1 1.0
0 0.6 -0.5 0.1 0.1 0.5
"""


class TestScriptPath:
    def test_it_finds_the_bundled_script(self) -> None:
        path = script_path("FES_from_State.py")

        assert path.is_file()
        assert path.name == "FES_from_State.py"

    def test_the_default_is_the_one_the_builders_use(self) -> None:
        assert script_path().name == "FES_from_State.py"

    def test_an_unknown_script_lists_the_ones_that_are_there(self) -> None:
        with pytest.raises(FileNotFoundError, match="FES_from_State.py"):
            script_path("NoSuchScript.py")


class TestOpesFesCommand:
    def test_it_runs_under_this_interpreter(self) -> None:
        # Not "python3": the scripts need this environment's pandas, and
        # whatever python3 resolves to on PATH may not have it.
        assert _opes_fes_command()[0] == sys.executable

    def test_it_names_the_state_and_the_output(self) -> None:
        cmd = _opes_fes_command(state="STATE", outfile="fes.dat")

        assert "--state" in cmd and "STATE" in cmd
        assert "--outfile" in cmd and "fes.dat" in cmd

    def test_the_grid_is_left_out_when_no_bounds_are_given(self) -> None:
        cmd = _opes_fes_command()

        assert not any(arg.startswith(("--min", "--max")) for arg in cmd)

    def test_bounds_and_bins_are_passed_through(self) -> None:
        cmd = _opes_fes_command(grid_min=-1.1, grid_max=1.1, grid_bin=200)

        assert "--min=-1.1" in cmd
        assert "--max=1.1" in cmd
        assert cmd[cmd.index("--bin") + 1] == "200"

    def test_a_multi_dimensional_grid_is_comma_joined(self) -> None:
        cmd = _opes_fes_command(
            grid_min=[-1.1, -1.1], grid_max=[1.1, 1.1], grid_bin=[200, 200]
        )

        assert "--min=-1.1,-1.1" in cmd
        assert "--max=1.1,1.1" in cmd
        assert cmd[cmd.index("--bin") + 1] == "200,200"

    def test_kt_is_formatted_rather_than_dumped_at_full_precision(self) -> None:
        cmd = _opes_fes_command(kt=2.494338785445972)

        assert cmd[cmd.index("--kt") + 1] == "2.49434"

    def test_half_a_grid_is_rejected(self) -> None:
        # FES_from_State.py needs both bounds together to size its grid, and
        # silently ignoring one would give a surface on the wrong axis.
        with pytest.raises(ValueError, match="both grid_min and grid_max"):
            _opes_fes_command(grid_min=-1.1)

    def test_extra_arguments_are_appended(self) -> None:
        cmd = _opes_fes_command(extra=["--all_stored"])

        assert cmd[-1] == "--all_stored"


def test_two_dimensional_reweighting_supports_rectangular_grids(tmp_path: Path) -> None:
    colvar = tmp_path / "COLVAR"
    colvar.write_text(
        "#! FIELDS time cv_x cv_y\n"
        "0.0 0.0 0.0\n"
        "1.0 0.2 0.8\n"
        "2.0 0.5 0.4\n"
        "3.0 0.8 0.2\n"
        "4.0 1.0 1.0\n"
    )
    output = tmp_path / "fes.dat"

    # Negative, because argparse takes "--min -0.5,-0.5" for a missing value.
    run_opes_reweighting(
        sigma=(0.2, 0.3),
        kt=1.0,
        colvar=colvar,
        outfile=output,
        cv=("cv_x", "cv_y"),
        bias="NO",
        grid_min=(-0.5, -0.5),
        grid_max=(1.0, 1.0),
        grid_bin=(2, 3),
        verbose=False,
    )

    grid = np.loadtxt(output, comments="#!")
    assert grid.shape == (12, 3)
    assert len(np.unique(grid[:, 0])) == 3
    assert len(np.unique(grid[:, 1])) == 4


class TestStateReconstructionForReal:
    """Runs the bundled ``FES_from_State.py``, rather than checking its name."""

    KT = 2.494338785445972  # kJ/mol at 300 K

    def check(self, path: Path) -> None:
        """The surface has both kernels, where they are and as deep as they are."""
        fes = as_fes(path)
        assert fes.energy.shape == (21, 21)
        x, y = fes.cvs
        deepest = np.unravel_index(np.argmin(fes.energy), fes.energy.shape)
        assert (x[deepest], y[deepest]) == pytest.approx((-0.6, 0.5))
        assert fes.energy.min() == pytest.approx(0.0)

        second = np.isclose(x, 0.6) & np.isclose(y, -0.5)
        assert second.sum() == 1
        # Each kernel over zed * sum_weights, plus the epsilon under both
        norm, epsilon = 0.5 * 100, 0.001
        gap = self.KT * np.log((1.0 / norm + epsilon) / (0.5 / norm + epsilon))
        assert fes.energy[second][0] == pytest.approx(gap, abs=1e-4)

    def test_run_opes_fes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        Path("STATE").write_text(TWO_KERNEL_STATE)

        run_opes_fes(
            grid_min=[-1.0, -1.0], grid_max=[1.0, 1.0], grid_bin=[20, 20],
            kt=self.KT, verbose=False,
        )  # fmt: skip

        self.check(tmp_path / "fes.dat")

    def test_the_command_a_two_dimensional_builder_returns(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        Path("STATE").write_text(TWO_KERNEL_STATE)
        geometry = [[0.0, 0.0, 0.0], [1.02, 0.0, 0.0], [2.71, 0.0, 0.0]]

        _, command = plumed_input_2pt_2d(
            geometry, [0, 1, 2], [0, 1, 2], 300.0,
            grid_min=-1.0, grid_max=1.0, grid_bin=20, f_opes=True,
        )  # fmt: skip
        subprocess.run(shlex.split(command), check=True, capture_output=True)

        self.check(tmp_path / "fes.dat")


class TestOpesReweightingCommand:
    def test_it_runs_the_reweighting_script_under_this_interpreter(self) -> None:
        cmd = _opes_reweighting_command(sigma=0.2, kt=1.0)

        assert cmd[0] == sys.executable
        assert Path(cmd[1]).name == "FES_from_Reweighting.py"

    def test_the_script_requirements_are_always_named(self) -> None:
        # --sigma and one of --kt/--temp are required=True in the script's
        # argparse, which is why they lead the signature here.
        cmd = _opes_reweighting_command(sigma=0.2, kt=1.0, colvar="COLVAR",
                                        outfile="fes.dat")

        assert cmd[cmd.index("--colvar") + 1] == "COLVAR"
        assert cmd[cmd.index("--outfile") + 1] == "fes.dat"
        assert cmd[cmd.index("--sigma") + 1] == "0.2"
        assert cmd[cmd.index("--kt") + 1] == "1"

    def test_kt_is_formatted_rather_than_dumped_at_full_precision(self) -> None:
        cmd = _opes_reweighting_command(sigma=0.2, kt=2.494338785445972)

        assert cmd[cmd.index("--kt") + 1] == "2.49434"

    def test_cv_and_bias_are_left_to_the_script_by_default(self) -> None:
        cmd = _opes_reweighting_command(sigma=0.2, kt=1.0)

        assert "--cv" not in cmd
        assert "--bias" not in cmd

    def test_cv_and_bias_pass_through(self) -> None:
        cmd = _opes_reweighting_command(sigma=0.2, kt=1.0, cv="phi", bias="NO")

        assert cmd[cmd.index("--cv") + 1] == "phi"
        assert cmd[cmd.index("--bias") + 1] == "NO"

    def test_sequences_are_comma_joined(self) -> None:
        cmd = _opes_reweighting_command(
            sigma=[0.2, 0.3], kt=1.0, cv=["phi", "psi"],
            grid_min=[0.0, 0.0], grid_max=[1.0, 2.0], grid_bin=[10, 20],
        )

        assert cmd[cmd.index("--sigma") + 1] == "0.2,0.3"
        assert cmd[cmd.index("--cv") + 1] == "phi,psi"
        assert "--min=0.0,0.0" in cmd
        assert "--max=1.0,2.0" in cmd
        assert cmd[cmd.index("--bin") + 1] == "10,20"

    def test_a_column_number_works_as_the_cv(self) -> None:
        cmd = _opes_reweighting_command(sigma=0.2, kt=1.0, cv=2)

        assert cmd[cmd.index("--cv") + 1] == "2"

    def test_half_a_grid_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="both grid_min and grid_max"):
            _opes_reweighting_command(sigma=0.2, kt=1.0, grid_min=0.0)

    def test_blocks_and_stride_are_alternatives(self) -> None:
        with pytest.raises(ValueError, match="alternatives"):
            _opes_reweighting_command(sigma=0.2, kt=1.0, blocks=4, stride=100)

        blocked = _opes_reweighting_command(sigma=0.2, kt=1.0, blocks=4)
        assert blocked[blocked.index("--blocks") + 1] == "4"

        strided = _opes_reweighting_command(sigma=0.2, kt=1.0, stride=100)
        assert strided[strided.index("--stride") + 1] == "100"

    def test_skiprows_and_extra_are_appended(self) -> None:
        cmd = _opes_reweighting_command(sigma=0.2, kt=1.0, skiprows=500,
                                        extra=["--reverse"])

        assert cmd[cmd.index("--skiprows") + 1] == "500"
        assert cmd[-1] == "--reverse"


class TestRunOpesReweighting:
    def test_runs_the_built_command_and_checks_the_exit_status(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
    ) -> None:
        returned = run_opes_reweighting(sigma=0.2, kt=1.0, verbose=False)

        cmd, kwargs = recorded_subprocess[0]
        assert kwargs["check"] is True
        assert returned == " ".join(cmd)
        assert Path(cmd[1]).name == "FES_from_Reweighting.py"

    def test_verbose_prints_the_command(
        self,
        recorded_subprocess: list[tuple[list[str], dict[str, Any]]],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        run_opes_reweighting(sigma=0.2, kt=1.0)

        assert "FES_from_Reweighting.py" in capsys.readouterr().out


def test_independent_walkers_are_combined_and_reweighted_for_real(
    tmp_path: Path,
) -> None:
    # Two walkers' COLVARs, each with its own bias column, merged
    # contiguously so --blocks can put one block on each walker.
    header = ["#! FIELDS time cv_x metad.bias"]
    first = tmp_path / "COLVAR.0"
    first.write_text("\n".join([
        *header,
        "0.0 0.10 0.00",
        "1.0 0.30 0.10",
        "2.0 0.50 0.30",
        "3.0 0.70 0.20",
        "4.0 0.90 0.05",
    ]) + "\n")
    second = tmp_path / "COLVAR.1"
    second.write_text("\n".join([
        *header,
        "0.0 0.20 0.00",
        "1.0 0.40 0.15",
        "2.0 0.60 0.25",
        "3.0 0.80 0.10",
        "4.0 0.95 0.02",
    ]) + "\n")

    merged = combine_colvar_files([first, second], tmp_path / "COLVAR",
                                  sort_by_time=False)
    run_opes_reweighting(
        sigma=0.25,
        kt=1.0,
        colvar=merged,
        outfile=tmp_path / "fes.dat",
        cv="cv_x",
        grid_min=0.0,
        grid_max=1.0,
        grid_bin=4,
        blocks=2,
        verbose=False,
    )

    grid = np.loadtxt(tmp_path / "fes.dat", comments="#!")
    assert grid.shape == (5, 3)  # cv, free energy, cross-walker uncertainty
    assert np.isfinite(grid).all()

    # The error bar is not a third dimension: read back, this is still 1-D.
    surface = as_fes(tmp_path / "fes.dat")
    assert surface.ndim == 1
    assert surface.cv_labels == ["cv_x"]
    assert surface.energy == pytest.approx(grid[:, 1])
