# Segmentation

All methods share one interface: `get_segmenter` builds a
`fn(image) -> labels` function (loading a model once), `segment_stack`
applies it to every frame.

```python
import bactothefuture as bttf

seg = bttf.get_segmenter("watershed", voxel_um=0.1, seed_h_um=0.15)
labels = seg(volume)                                # one frame
masks = bttf.segment_stack(frames, seg)             # T(Z)YX
```

## Methods

| Method | How | Needs |
| --- | --- | --- |
| `threshold` | Otsu (or given) threshold, connected components | core |
| `watershed` | distance-transform watershed seeded by h-domes | core |
| `spots` | Laplacian-of-Gaussian seeds, watershed on intensity | core |
| `omnipose` | Omnipose network (rods, filaments, 2D and 3D) | `omnipose`, GPU advised |
| `cellpose` | Cellpose / Cellpose-SAM | `cellpose`, GPU advised |
| `stardist` | StarDist 2D / 3D star-convex polygons; with `opp=True` for long cells | `stardist` |
| `bcm3d` | BCM3D 2.0 CNN + two-round seeded watershed | `bcm3d`, GPU |
| `delta` | DeLTA U-Net, 2D phase contrast | `delta` |
| `nnunet` | nnU-Net, trained on your annotated or simulated images, 2D or 3D | `nnunet`, GPU |
| `microsam` | micro-SAM (Segment Anything for microscopy), 2D planes | `microsam` |

- **watershed**: the distance to the background (in um) peaks along the
  middle of every cell. Seeds are its *h*-dome caps: a rod's ridge stays
  one seed however long, while two touching cells split when the neck
  between them is `seed_h_um` thinner than their centres. Works for any
  shape in 2D and 3D, no training.
- **spots**: Laplacian-of-Gaussian peaks sized for round cells
  (`radius_um`) seed a watershed on intensity; suited to packed cocci.
- **omnipose / cellpose / stardist**: pretrained or custom models; 2D
  models run on 3D stacks through the Omnipose / Cellpose 3D modes.
- **stardist with `opp=True`**: StarDist describes a cell by rays from one
  point, which cannot reach the ends of a long or curved bacterium. OPP
  (Jelli et al. 2023, [doi](https://doi.org/10.1111/mmi.15064)) joins the
  overlapping pieces of each cell instead of keeping one. A 3D network
  trained on real *V. cholerae* biofilms is available
  (`bactothefuture.datasets.download_stardist_opp`, voxels of 0.1 x 0.061 x
  0.061 um). On crops of two of these biofilms (among those it was trained
  on), F1 went from 0.61 to 0.77 with OPP on one, and from 0.59 to 0.50 on
  the other: try both. For rods over six times longer than wide, set
  `opp_patience=30`. It is slow in 3D: minutes for 700 cells.
- **bcm3d**: the BCM3D 2.0 network and its two-round seeded watershed, for
  dense 3D biofilms at 100 nm voxels. A PyTorch port reads the original
  Keras weights, so it runs on the GPU on Windows too
  (`bttf download-bcm3d models`).
- **delta**: DeLTA's U-Net for 2D **phase contrast** (agar pads, or mother
  machines with the `mothermachine` preset); DeLTA's own resizing and
  windowing are reused.

Parameters of each method are listed in the
[API reference](../api/segment.md).

### Train BCM3D on your own biofilm (experimental)

For dense 3D fluorescence stacks, without any annotation. Rough masks of a
few frames give the size and crowding of your cells; simulated biofilms that
look like your images then train the network.

```python
r = bttf.train_on_stack(imgs, rough_masks, voxel, "models", "mine",
                        start="models/bcm3d_ecoli")
cubic = [bttf.to_isotropic(f, voxel, r["work_um"]) for f in imgs]
masks = bttf.segment_stack(cubic, "bcm3d", model_dir="models",
                           name="mine", voxel_um=r["work_um"])
```

- Use raw images and a GPU, and start from a published network
  (`bttf download-bcm3d`).
- Open `models/mine/simulated.tif` beside your stack. If they do not look
  alike, set `psf_sigma_um` (blur; or `psf`, the image of a bead), `cell_um`
  or `optics` and train again.
- **The blur decides.** On simulated biofilms with about the blur of the
  training images, a small network trained from scratch (13 minutes on a CPU)
  found the cells with an F1 of 0.99, and of 0.96 and 0.97 on two biofilms it
  had not seen, against 0.29 to 0.39 for the watershed. With 1.5 times more
  blur, 0.96 became about 0.79, and with twice more, 0.36. Measure the blur
  with beads if you can.
- It has not been tested on real images, nor starting from a published
  network, nor on a GPU. The training varies from run to run: an earlier one,
  shorter and with other settings, only reached 0.41. Compare with your
  present masks on a few frames checked by eye.

### Train nnU-Net on annotated images

[nnU-Net](https://doi.org/10.1038/s41592-020-01008-z) sets itself up for each
dataset. It learns the inside and the border of the cells, so that touching
cells stay apart.

```python
from bactothefuture.datasets import annotated_biofilm
from bactothefuture.segment.nnunet import save_nnunet_dataset, train_nnunet

img, true, voxel = annotated_biofilm(3)     # or your own (image, labels)
data = save_nnunet_dataset([(img, true)], "nnunet", voxel_um=voxel)
model_dir = train_nnunet(data, epochs=100)
masks = bttf.segment_stack(movie, "nnunet", model_dir=model_dir,
                           voxel_um=voxel)
```

Use a GPU. After a very short training on the CPU (31 minutes, crops of two
real *V. cholerae* biofilms), it reached an F1 of 0.46 on a crop of a third
one, where the best watershed reached 0.17; a full training has not been
tested.

### Correct masks with clicks

micro-SAM needs no training. It is best at single 2D planes (F1 0.55 to 0.58
on two planes of 3D biofilms, against 0.24 to 0.32 for the watershed) and at
adding a missed cell with a click:

```python
import napari
from bactothefuture.segment.microsam import correct_microsam, corrected_labels

viewer = correct_microsam(img, masks)   # one frame, 2D or 3D
napari.run()                            # close the window when done
better = corrected_labels(viewer)
```

In 3D, tick "Apply to Volume" first. Do not use it for automatic
segmentation in 3D: on two crops it found fewer than half of the cells (F1
0.15 and 0.20, below the watershed), and it needed 11 GB for 16 planes of 128
x 128 pixels.

## Cleaning the masks

| Function | Does |
| --- | --- |
| `filter_by_size` | drop objects outside a size range (voxels; convert with `um_to_voxels`) |
| `merge_small` | merge small fragments into the neighbour they touch most |
| `merge_fragments` | merge touching pieces of one cell, judged by the contact intensity and the merged shape |
| `split_by_cores` | cut fused cells between cores found by a stricter segmentation |
| `fill_holes`, `remove_border`, `relabel` | holes, border cells, consecutive ids |

```python
min_vox = bttf.um_to_voxels(0.5, voxel, 3)     # 0.5 um^3
masks = bttf.segment_stack(
    frames, seg, postprocess=lambda m: bttf.filter_by_size(m, min_vox))
```

### Dense colonies: merge and split

Omnipose on a dense 3D colony can both cut one cell into pieces (along z,
where the signal blurs) and fuse neighbours. Two complementary fixes:

- `merge_fragments(masks, img, voxel_um, ...)` joins two touching pieces
  when the intensity across their contact is high (`min_ratio`, stricter
  `min_ratio_xy` for side-by-side pieces) and the merged object still
  looks like one cell seen from above (`max_length_um`, `max_width_um`,
  `max_height_um`).
- `split_by_cores(masks, cores, img)` runs after a second, stricter
  segmentation (`cores`, e.g. Omnipose with a higher `mask_threshold`):
  every object holding several cores is cut between them.

### Repair with the frames before and after

A cell does not vanish for one frame, and two cells do not become one and
then two again. `repair_masks` compares every frame with the ones before and
after it and corrects what cannot be right, for any segmentation method:

```python
masks, changes = bttf.repair_masks(masks, imgs, voxel_um=0.1)
changes.action.value_counts()        # split, merge, fill
```

In the pipeline, set `repair: {}`; the changes are listed in `repairs.csv`.

On simulated *E. coli* biofilms with 2 % merged cells, 3 % cut cells and 1 %
missed cells, tracked with LAP, 0.71 and 0.68 of the links were right before
the repair and 0.84 and 0.81 after it (doubling every 45 min, imaged every
10 min). With a doubling time of 25 min it was 0.54 and 0.58 before, 0.61
and 0.64 after. On perfect masks it made 0 to 2 wrong changes per movie: with very good
masks and fast growth, leave it out.

It cannot see errors that stay for more than `max_frames` frames, nor those
in the first and last frames, and cells must overlap with themselves from one
frame to the next. Do not use it on cells that swim, or that move by more than
their width on their own: correct cells may then be cut or joined. Missed
cells are added only with `imgs`, where the image is bright.
