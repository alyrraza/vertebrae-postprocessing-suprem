# Vertebrae Post-processing - Warm-up Task

Ali Raza, FAST-NUCES Faisalabad
mirzaalirazafsd@gmail.com | github.com/alyrraza

This is my submission for the vertebrae post-processing warm-up task. Before I
wrote any code I went through your four research chapters and the slides, and
read the SuPreM paper (the model the task uses) along with the ShapeKit paper
you linked under Related Work. I am writing this README in the order I actually
worked, so the reasoning is visible.

## What I looked at first

The task says to open the predicted masks in ITK-SNAP next to the CT, so I did
that before writing anything. On the two demo scans (BDMAP_00000006 and
BDMAP_00000031) three problems came up again and again, and they match the
errors in the illustration on the task page:

1. Rib leakage. Pieces of a vertebra label sit out on the rib cage as small
   blobs that are not connected to the actual vertebra body. These are the white
   arrows in the example image.
2. Holes inside the bone. The vertebra bodies have gaps in the middle, because
   the spongy bone there is darker on CT than the hard outer shell, so the model
   under-segments it.
3. Out-of-place fragments. Once in a while a label survives somewhere it
   physically cannot be.

The TotalSegmentator paper itself notes that its typical failure is mixing up
neighbouring vertebrae and ribs, so this was the behaviour I expected to find.

## How I decided to fix it

I noticed your ShapeKit repo already has a `vertebrae_postprocessing.py`, but the
size-based reallocation part is marked as not finished and switched off because
it was not stable. That told me the safest contribution here is something that
is robust and does not over-correct, rather than something clever that can break
on a scan it has not seen. Your research statement keeps coming back to
generalizability across hospitals and to clinical safety, so I tried to keep
both of those in mind while choosing each step.

Two things I deliberately did NOT do:

- I avoided morphological opening / erosion to separate touching vertebrae.
  Erosion shrinks the bone, and cortical bone is exactly the part you do not want
  to eat into, so it trades one error for another.
- I avoided deleting anything based on the C1 to L5 ordering. On a scan that only
  covers part of the spine, a "wrong" order is often just the field of view, not
  a real mistake, so silently deleting there would be the brittle behaviour
  radiologists dislike.

## The steps

Each vertebra comes out of SuPreM as its own binary file, so I clean each one on
its own and then merge them back into `combined_labels.nii.gz`.

1. Keep the real bone. For each vertebra I take the connected components and keep
   the largest one plus any other piece that is at least 20% of its size. Rib
   leakage is always small compared to the vertebra body so it gets dropped,
   but if the model split one real vertebra into two big pieces, both are kept.
   I started with a plain largest-component rule, but on BDMAP_00000031 that cut
   L1, T9 and T11 by 30-50%, which meant it was deleting real bone, so I changed
   it to the fraction rule above and those drops went away.
2. Fill the holes, in 3D, so each bone is solid.
3. Drop residual noise by physical size. I use a threshold in mm^3, not in
   voxels, because the two demo scans already have different resolutions
   (0.78 x 0.78 x 2.5 mm versus 0.91 x 0.91 x 0.7 mm), so a fixed voxel count
   would behave differently on each. This is the small generalizability point I
   took from your hospital-to-hospital domain transfer work.
4. A non-destructive ordering check. I compute each vertebra centroid and walk
   from C1 down to L5 to confirm each one sits below the one above it. If
   something is out of order I only write it to the log, I never delete it. This
   is the clinical-safety idea from the anatomy-consistency side of your work
   (R-Super enforces consistency rather than throwing data away), applied here as
   a safety check instead of an automatic edit.

The head-to-foot axis is read from the NIfTI affine, not assumed to be the third
array axis, so the ordering check still works if a scan is stored in a different
orientation.

## Result on the demo scans

Both scans kept all 24 vertebrae (nothing was lost). The cleaning removed about
0.2% of the labelled voxels on BDMAP_00000006 and about 7% on BDMAP_00000031,
which had much more rib leakage. After cleaning, no vertebra dropped by more than
about 14%, and the ordering check passed with no warnings, so the spine stays in
the right C1 to L5 sequence.

`before_after.png` shows a coronal view of BDMAP_00000031 (predicted, cleaned,
and the removed voxels in red, which sit out on the rib side, not in the bone).
`sagittal.png` shows the side view after cleaning, with the bodies solid and
stacked from C1 down to L5.

## Files

- `postprocessing_vertebrae.py` - the post-processing script
- `vertebrae_postprocessing.log` - the run log (per-vertebra voxels removed, and
  the ordering-check result)
- `BDMAP_00000006/`, `BDMAP_00000031/` - the cleaned masks
  (`combined_labels.nii.gz` plus the per-vertebra files in `segmentations/`)
- `before_after.png`, `sagittal.png` - the figures above

Note: The NIfTI mask files (.nii.gz) are included in the email ZIP submission; GitHub contains only code and figures.

## How to run

```
python postprocessing_vertebrae.py \
    --pred_dir AbdomenAtlasDemoPredict \
    --out_dir AbdomenAtlasDemoPredict_refined \
    --log_file vertebrae_postprocessing.log
```

It only needs numpy, nibabel and scipy, and runs on CPU.
