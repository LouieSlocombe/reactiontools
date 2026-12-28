"""Shared figure styling.

Every plot in the package goes through :func:`ax_plot`, so that a NEB profile,
a free-energy surface and an MD temperature trace all come out looking like
they belong in the same paper: inward ticks on all four sides, minor ticks on,
consistent label sizes.

This lives in its own module rather than in either plotting module because
:mod:`reactiontools.tools_plotting` and :mod:`reactiontools.tools_fes` both
need it, and the former imports the latter -- putting the styling in
``tools_plotting`` would make that circular.
"""

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

__all__ = ["ax_plot", "n_plot"]

# Set on import, so it thickens the frame of every figure drawn in the
# process, not only the ones passing through ax_plot.
plt.rcParams["axes.linewidth"] = 2.0


def n_plot(xlab: str, ylab: str, xs: int = 14, ys: int = 14) -> None:
    """Style the current axes, as :func:`ax_plot` would.

    Parameters
    ----------
    xlab : str
        Label for the x-axis.
    ylab : str
        Label for the y-axis.
    xs : int, optional
        Font size for the x-axis label.
    ys : int, optional
        Font size for the y-axis label.
    """
    ax_plot(plt.gcf(), plt.gca(), xlab, ylab, xs=xs, ys=ys)


def ax_plot(
    fig: Figure,
    ax: Axes,
    xlab: str | None,
    ylab: str | None,
    xs: int = 14,
    ys: int = 14,
) -> None:
    """Style one axes: ticks inward on all four sides, minor ticks on, labels.

    The tight-layout pass is skipped when the figure manages its own layout
    (``constrained_layout=True``, say), which would otherwise warn.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure owning *ax*.
    ax : matplotlib.axes.Axes
        Axes to style.
    xlab : str or None
        Label for the x-axis. ``None`` leaves the existing label untouched,
        which is what stacked panels sharing an x-axis want.
    ylab : str or None
        Label for the y-axis. ``None`` leaves the existing label untouched.
    xs : int, optional
        Font size for the x-axis label.
    ys : int, optional
        Font size for the y-axis label.
    """
    ax.minorticks_on()
    ax.tick_params(
        axis="both", which="major", labelsize=ys - 2, direction="in", length=6, width=2
    )
    ax.tick_params(
        axis="both", which="minor", labelsize=ys - 2, direction="in", length=4, width=2
    )
    ax.tick_params(axis="both", which="both", top=True, right=True)
    if xlab is not None:
        ax.set_xlabel(xlab, fontsize=xs)
    if ylab is not None:
        ax.set_ylabel(ylab, fontsize=ys)
    if fig.get_layout_engine() is None:
        fig.tight_layout()


def _figure_from_axes(
    fig: Figure | None,
    axes: Axes | Sequence[Axes] | np.ndarray,
) -> Figure:
    """Resolve and validate the figure which owns supplied axes.

    Parameters
    ----------
    fig : matplotlib.figure.Figure or None
        Figure the caller supplied alongside the axes, checked against them
        when it is not ``None``.
    axes : matplotlib.axes.Axes or sequence of matplotlib.axes.Axes
        The axes to be drawn on, in any array shape.

    Returns
    -------
    matplotlib.figure.Figure
        The figure the axes belong to.

    Raises
    ------
    ValueError
        If the axes are spread over more than one figure, or *fig* is not the
        figure that owns them.
    """
    axes = np.atleast_1d(axes).ravel()
    owners = {axis.figure for axis in axes}
    if len(owners) != 1:
        raise ValueError("All supplied axes must belong to the same figure")
    owner = owners.pop()
    if fig is not None and fig is not owner:
        raise ValueError("The supplied figure does not own the supplied axes")
    return owner


def _resolve_axes(
    fig: Figure | None,
    axes: Axes | Sequence[Axes] | np.ndarray | None,
    fig_size: tuple[float, float],
    nrows: int = 1,
    ncols: int = 1,
    **subplot_kwargs: Any,
) -> tuple[Figure, Axes | np.ndarray]:
    """Settle what to draw on from whatever the caller supplied.

    Either argument on its own is enough: axes bring their figure with them,
    and a figure on its own is drawn on rather than replaced.

    Parameters
    ----------
    fig : matplotlib.figure.Figure or None
        Figure to draw on. A new one is made when neither argument is given.
    axes : matplotlib.axes.Axes, sequence of Axes or None
        Axes to draw on. ``None`` takes the current axes of *fig* for a single
        panel, creating them if it has none, and a fresh grid for several.
    fig_size : tuple of float
        Size in inches of a figure made here. Ignored otherwise.
    nrows, ncols : int, optional
        Shape of the grid of axes to create.
    **subplot_kwargs
        Passed to ``Figure.subplots`` for a grid, such as ``sharex``.

    Returns
    -------
    tuple
        ``(fig, axes)``, the axes as supplied or as matplotlib returned them.

    Raises
    ------
    ValueError
        If the axes do not all belong to one figure, or not to *fig*.
    """
    if axes is not None:
        return _figure_from_axes(fig, axes), axes
    if fig is None:
        fig = plt.figure(figsize=fig_size, constrained_layout=True)
    if nrows * ncols == 1:
        return fig, fig.gca()
    return fig, fig.subplots(nrows, ncols, **subplot_kwargs)


def _style_axes(
    fig: Figure,
    axes: Axes | Sequence[Axes] | np.ndarray,
    x_lab: str | None = None,
    y_lab: str | None = None,
) -> None:
    """Apply :func:`ax_plot` styling to one or more axes.

    Only the left-most axes keeps the y-label so that shared-axis panels do
    not repeat it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure owning *axes*.
    axes : matplotlib.axes.Axes or sequence of matplotlib.axes.Axes
        Axes to style.
    x_lab, y_lab : str or None, optional
        Axis labels. ``None`` leaves the existing label untouched.
    """
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        ax_plot(fig, ax, x_lab, y_lab if i == 0 else None)


def _finalise(
    fig: Figure,
    filename: str | Path | None = None,
    show: bool = False,
) -> None:
    """Optionally save and/or display a figure.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save. Saving goes through the figure itself rather than
        ``pyplot``, so the correct figure is written when several are open.
    filename : str or None, optional
        Output path. ``None`` writes nothing. A name carrying the extension of
        a format matplotlib can write is written in that format only; anything
        else is a bare stem, written as both PNG and PDF. That includes a stem
        with a dot in it, such as ``fes_0.05eV``.
    show : bool, optional
        Call ``plt.show()`` afterwards.
    """
    if filename:
        extension = os.path.splitext(str(filename))[1].lstrip(".").lower()
        if extension in fig.canvas.get_supported_filetypes():
            targets = [str(filename)]
        else:
            targets = [f"{filename}.png", f"{filename}.pdf"]
        for target in targets:
            fig.savefig(target, dpi=600)
    if show:
        plt.show()
