# Nuclear segmentation GUI for 3D confocal stacks

A Tkinter app for segmenting cell nuclei in 3D confocal z-stacks (multi-channel TIFF), with slice-by-slice manual review. Built for my MSc thesis on chondrocytes in viscoelastic hydrogels (Koenderink lab, TU Delft).

![Nuclear segmentation GUI](docs/screenshot.png)

## Features
- **Import** 3D or 4D (Z, C, Y, X) TIFF stacks, with a channel preview that shows a max-projection of every channel side by side
- Pick the **segmentation channel** (e.g. Hoechst) and a **context channel** (e.g. phalloidin), with a confirmation step before anything runs
- Global Otsu thresholding, per-candidate local refinement and 2D / 3D size filtering
- **Manual review** of every nucleus, slice by slice, with keyboard controls: `A` accept, `R` reject, `X` exclude, in a three-panel view (nucleus channel, context channel, white-on-black mask)
- Outputs: coloured mask overlays, nucleus volume bar charts, and per-object masks saved to **HDF5** (or a compressed `.npz` if `h5py` is unavailable)

## Runs anywhere
The only hard requirements are Python 3.7+, NumPy and tkinter. Every other dependency has a tested pure-NumPy fallback:

| Library | Fallback |
|---|---|
| matplotlib | tkinter Canvas renderer |
| scipy.ndimage | NumPy gaussian, fill-holes, labelling |
| scikit-image | NumPy thresholds, labelling, regionprops |
| tifffile | imageio, then PIL |
| h5py | compressed `.npz` |

The fallbacks were checked against the real libraries and give voxel-identical masks. This came out of a Spyder environment where compiled Cython modules kept breaking.

```bash
pip install -r requirements.txt   # optional extras
python nuclear_seg_gui.py
```

## Related work
In the thesis, this was extended into a combined nucleus + cell-body pipeline (nucleus-to-cell matching by voxel overlap) and a peripheral H3K9me3 enrichment analysis that measures radial chromatin distribution.

## Credits
The underlying segmentation approach builds on the lab's nucleus segmentation pipeline by Dr. Irène Nagle. The GUI, review workflow and fallbacks were built with help from Claude. No microscopy data is included.
