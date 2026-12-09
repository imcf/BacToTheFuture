"""Visualisation: napari, notebook widgets and matplotlib plots.

The submodules are imported lazily, because each needs its own optional
dependencies.

| module | content | needs |
| --- | --- | --- |
| `viz.napari` | Open results in napari, track browser | `napari` |
| `viz.notebook` | Jupyter slice viewer | `ipywidgets` |
| `viz.plots` | Lineage trees, growth and colony plots | `matplotlib` |
"""
