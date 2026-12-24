# reactiontools

% The introduction and the quickstart live in the README, which GitHub and PyPI
% show; these pages include them rather than keeping a second copy in step.

```{include} ../README.md
:start-after: "<!-- introduction -->"
:end-before: "<!-- end introduction -->"
```

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} {octicon}`download` Installation
:link: installation
:link-type: doc

Install with pip, or set up Conda with PLUMED and OPES.
:::

:::{grid-item-card} {octicon}`rocket` Quickstart
:link: quickstart
:link-type: doc

A climbing-image NEB over a real barrier, start to finish, in a few seconds.
:::

:::{grid-item-card} {octicon}`book` User guide
:link: guide/index
:link-type: doc

Choosing NEB settings, restarting bands, sockets, saddle points, metadynamics.
:::

:::{grid-item-card} {octicon}`code` API reference
:link: api/index
:link-type: doc

Every public function and class, generated from the docstrings.
:::

::::

```{toctree}
:hidden:
:maxdepth: 2

installation
quickstart
guide/index
api/index
citing
changelog
```

```{toctree}
:hidden:
:caption: Project links

Source code <https://github.com/LouieSlocombe/reactiontools>
Issue tracker <https://github.com/LouieSlocombe/reactiontools/issues>
```
