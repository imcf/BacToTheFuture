# Dense 3D *E. coli* biofilm

A spinning-disk movie of a dense, multi-layer *E. coli* colony,
deconvolved, one frame every 10 min. BCM3D 2.0 segments the crowded 3D
colony, Trackastra links the cells, and the colony drift is removed
first.

```bash
pip install "bactothefuture[io,bcm3d,trackastra]"
bttf download-bcm3d models
bttf run examples/ecoli_biofilm_3d.yaml
```

```yaml
--8<-- "examples/ecoli_biofilm_3d.yaml"
```

## Choices

- **`iso_um: 0.1`**: the BCM3D models were trained on 100 nm voxels.
- **`background_um`, `depth_max_gain`**: remove out-of-focus haze and even
  out the signal lost deep inside the colony.
- **`min_cell_um3: 0.5`**: *E. coli* cells are 1-2 um^3, a newborn half the
  smallest one; smaller objects are fragments. Fewer objects also make
  Trackastra faster.
- **`register.enabled`**: tracks should hold motion inside the colony, not
  the stage or colony drift.
- **`batch_size: 1`**: larger batches can hit the Windows GPU watchdog
  (see [Performance](../guide/performance.md)).
- **`clean`**: rejects divisions that do not conserve volume or come too
  soon, and bridges up to 2 missing frames.
- **`frames: [0, 20]`**: tune on a short piece first; remove it for the
  full movie, cached steps are reused.
