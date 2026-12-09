# 2D cocci under agar

A 2D time lapse of round cells (for example *Staphylococcus*) growing
under an agar pad, one frame every 2 min. Core install only: no GPU, no
deep learning.

```bash
pip install bactothefuture
bttf run examples/cocci_2d.yaml
```

```yaml
--8<-- "examples/cocci_2d.yaml"
```

## Choices

- **`voxel_um`**: plain TIFFs often lack a calibration; give `[y, x]`.
- **`method: spots`**: Laplacian-of-Gaussian seeds sized for round cells
  (`radius_um`) split packed cocci better than a distance watershed.
- **`min_cell_um3`**: in 2D, sizes are areas (um^2).
- **`cost: overlap`**: in a dense micro-colony with little motion, mask
  overlap links cells more reliably than centroid distance.
- **`link_um: 0.3`**: cocci touch; a smaller gap defines the colony.
- **`skeleton: false`**: centre-line length means nothing for round cells.
