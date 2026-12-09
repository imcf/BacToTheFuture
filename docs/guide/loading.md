# Loading and preprocessing

## Reading a movie

```python
import bactothefuture as bttf

imgs, voxel, channels = bttf.load_image("movie.czi", scene=0)
imgs.shape        # (T, C, Z, Y, X), lazy for large files
voxel             # (z, y, x) in um, from the metadata
```

`load_image` reads czi, nd2, lif, ome-tiff and plain tiff (the `io` extra
adds the bioio readers; plain TIFF works without it). Check a file first
with `bttf info movie.czi`. If the voxel size is missing or wrong, give it
yourself (`input.voxel_um` in the [pipeline](pipeline.md)).

## Resampling

Most functions accept anisotropic voxels directly (`voxel_um=(0.3, 0.1,
0.1)`). Resample to cubic voxels when a model expects them, for example
BCM3D at 100 nm:

```python
vol = bttf.to_isotropic(imgs[0, 0], voxel, target_um=0.1)
```

## Normalisation

Deep-learning models expect intensities around 0..1. Take the limits from
one frame and apply them to all, so intensities stay comparable over time:

```python
a, b = bttf.norm_limits(first_frame, 1, 99.8)   # percentiles
frames = [bttf.apply_norm(f, a, b) for f in raw_frames]
```

`bttf.normalize(img)` does both for a single image.

## Preprocessing

`bttf.preprocess` chains optional steps, all sized in um:

| Argument | Step |
| --- | --- |
| `denoise_um` | Gaussian smoothing |
| `deconv_sigma_um`, `deconv_iter` | Richardson-Lucy deconvolution with a Gaussian PSF |
| `background_um` | haze removal: subtract a grey opening about half a cell wide |
| `depth_max_gain` | brighten deep z slices of a 3D colony, up to this factor |
| `clahe_um` | local contrast (CLAHE); slow in 3D |

```python
vol = bttf.preprocess(vol, 0.1, denoise_um=0.05, background_um=1.0,
                      depth_max_gain=3.0)
```

## Registration

Stage drift, or a colony sliding on its substrate, looks like every cell
moving together. Remove it before tracking:

```python
shifts = bttf.cluster_drift(masks, voxel_um=0.1, link_um=1.0)
bttf.apply_drift(imgs, shifts)                 # in place
bttf.apply_drift(masks, shifts, labels=True)
```

- `cluster_drift` keeps the main colony (largest cluster of cells) in
  place; cells leaving it do not pull the registration.
- `estimate_drift` registers whole images by phase correlation, for
  movies without a dominant colony. This is what the
  [pipeline](pipeline.md) runs with `register.enabled: true`.

`drift_to_um` converts the shifts to um for plotting.
