"""
postprocessing_vertebrae.py

Cleaning up the vertebrae masks that SuPreM predicts on the AbdomenAtlas demo
scans.

I opened the predicted combined_labels in ITK-SNAP next to the CT first, the way
the task asked, to see what actually goes wrong. Three things kept showing up:

  - some of the vertebra label spills onto the ribs next to it, as little blobs
    sitting away from the actual bone
  - the vertebra bodies have holes inside them (the spongy bone in the middle is
    darker on CT than the hard outer shell, so the model misses it)
  - now and then a label ends up somewhere it physically cannot be, like a chest
    vertebra showing up down near the lower back

SuPreM writes each vertebra as its own file (vertebrae_C1 ... vertebrae_L5), so I
clean each one on its own and then merge them back into combined_labels.nii.gz.

I kept the cleaning careful on purpose. The first steps only throw away things
that clearly are not part of the bone, they never add anything. The last check
(the C1 to L5 ordering) does not delete anything at all, it just writes a note in
the log, because if a scan only shows part of the spine then a "wrong" order can
just mean the rest of it was outside the scan, and I did not want to risk
deleting a real vertebra over that.
"""

import os
import argparse
import logging

import numpy as np
import nibabel as nib
from scipy import ndimage


# The 24 vertebrae SuPreM predicts, written top to bottom. I need this order for
# the C1 to L5 sanity check at the end.
TOP_TO_BOTTOM = [
    "vertebrae_C1", "vertebrae_C2", "vertebrae_C3", "vertebrae_C4",
    "vertebrae_C5", "vertebrae_C6", "vertebrae_C7",
    "vertebrae_T1", "vertebrae_T2", "vertebrae_T3", "vertebrae_T4",
    "vertebrae_T5", "vertebrae_T6", "vertebrae_T7", "vertebrae_T8",
    "vertebrae_T9", "vertebrae_T10", "vertebrae_T11", "vertebrae_T12",
    "vertebrae_L1", "vertebrae_L2", "vertebrae_L3", "vertebrae_L4",
    "vertebrae_L5",
]

# The integer each vertebra gets in combined_labels.nii.gz. I took these from
# SuPreM's dataloader_test.py so my merged file matches what the model produced
# (1 = L5 going up to 24 = C1).
LABEL_OF = {
    "vertebrae_L5": 1, "vertebrae_L4": 2, "vertebrae_L3": 3, "vertebrae_L2": 4,
    "vertebrae_L1": 5, "vertebrae_T12": 6, "vertebrae_T11": 7, "vertebrae_T10": 8,
    "vertebrae_T9": 9, "vertebrae_T8": 10, "vertebrae_T7": 11, "vertebrae_T6": 12,
    "vertebrae_T5": 13, "vertebrae_T4": 14, "vertebrae_T3": 15, "vertebrae_T2": 16,
    "vertebrae_T1": 17, "vertebrae_C7": 18, "vertebrae_C6": 19, "vertebrae_C5": 20,
    "vertebrae_C4": 21, "vertebrae_C3": 22, "vertebrae_C2": 23, "vertebrae_C1": 24,
}

# A real vertebra is never smaller than this. I use a physical size in mm^3
# instead of a voxel count because the two demo scans already have different
# resolutions, so a fixed voxel number would mean different things on each.
MIN_SIZE_MM3 = 1500.0


def find_updown_axis(affine):
    # Figure out which array axis goes head to foot, and which way is up. The
    # scan is not always stored with z as the up axis, so I read it from the
    # affine instead of guessing.
    codes = nib.aff2axcodes(affine)
    for axis, code in enumerate(codes):
        if code == "S":
            return axis, 1
        if code == "I":
            return axis, -1
    return 2, 1


def keep_real_bone(mask, min_fraction=0.20):
    # A vertebra should be one connected lump, so the easy fix is to keep the
    # biggest piece. But sometimes the model breaks one vertebra into two pieces
    # that do not touch, and then keeping only the biggest would throw away half
    # a real bone. Rib leakage is always small next to the vertebra body, while a
    # broken-off piece of the same bone is fairly big. So I keep the biggest
    # piece plus anything that is at least 20 percent of its size, and drop the
    # rest as leakage.
    structure = ndimage.generate_binary_structure(3, 3)
    labels, n = ndimage.label(mask, structure=structure)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, labels, index=range(1, n + 1))
    biggest = sizes.max()
    keep = [i + 1 for i, s in enumerate(sizes) if s >= min_fraction * biggest]
    return np.isin(labels, keep)


def clean_one(mask, voxel_mm3):
    # Clean a single vertebra: drop the rib leakage, fill the holes, and if what
    # is left is too small to be a real vertebra, drop it as noise.
    if not mask.any():
        return mask, 0

    before = int(mask.sum())
    mask = keep_real_bone(mask)
    mask = ndimage.binary_fill_holes(mask)

    if mask.sum() * voxel_mm3 < MIN_SIZE_MM3:
        return np.zeros_like(mask), before

    removed = before - int(mask.sum())
    return mask, max(removed, 0)


def order_warnings(centers, axis, direction):
    # Walk down the spine from C1 to L5 and check each one really does sit below
    # the one above it. I only collect warnings here, I do not change anything,
    # because a part-spine scan can break this order for a good reason.
    present = [n for n in TOP_TO_BOTTOM if n in centers]
    height = {n: centers[n][axis] * direction for n in present}

    msgs = []
    for upper, lower in zip(present, present[1:]):
        if height[upper] <= height[lower]:
            msgs.append(f"{upper} is not sitting above {lower} "
                        f"(could be a mislabel, or the scan is cropped)")
    return msgs


def do_case(case_dir, out_dir, logger):
    seg_dir = os.path.join(case_dir, "segmentations")
    if not os.path.isdir(seg_dir):
        logger.info("skipping %s, no segmentations folder", case_dir)
        return

    present = [n for n in TOP_TO_BOTTOM
               if os.path.isfile(os.path.join(seg_dir, n + ".nii.gz"))]
    if not present:
        logger.info("skipping %s, no vertebrae files", case_dir)
        return

    ref = nib.load(os.path.join(seg_dir, present[0] + ".nii.gz"))
    voxel_mm3 = float(np.prod(ref.header.get_zooms()[:3]))
    axis, direction = find_updown_axis(ref.affine)

    out_seg = os.path.join(out_dir, "segmentations")
    os.makedirs(out_seg, exist_ok=True)

    combined = np.zeros(ref.shape, dtype=np.uint8)
    centers = {}
    case_id = os.path.basename(os.path.normpath(case_dir))

    for name in present:
        img = nib.load(os.path.join(seg_dir, name + ".nii.gz"))
        mask = np.asanyarray(img.dataobj) > 0

        cleaned, removed = clean_one(mask, voxel_mm3)
        if removed:
            logger.info("%s %s: removed %d voxels", case_id, name, removed)

        nib.save(nib.Nifti1Image(cleaned.astype(np.uint8), img.affine),
                 os.path.join(out_seg, name + ".nii.gz"))

        if cleaned.any():
            combined[cleaned] = LABEL_OF[name]
            centers[name] = np.array(ndimage.center_of_mass(cleaned))

    for msg in order_warnings(centers, axis, direction):
        logger.info("%s order check: %s", case_id, msg)

    nib.save(nib.Nifti1Image(combined, ref.affine),
             os.path.join(out_dir, "combined_labels.nii.gz"))
    logger.info("%s: finished, kept %d vertebrae", case_id, len(centers))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", required=True,
                        help="folder with the predicted cases")
    parser.add_argument("--out_dir", required=True,
                        help="folder to write the cleaned cases to")
    parser.add_argument("--log_file", default="vertebrae_postprocessing.log")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(message)s",
        handlers=[logging.FileHandler(args.log_file),
                  logging.StreamHandler()],
    )
    logger = logging.getLogger("vertebrae")

    cases = sorted(d for d in os.listdir(args.pred_dir)
                   if os.path.isdir(os.path.join(args.pred_dir, d)))
    logger.info("found %d case(s)", len(cases))

    for case in cases:
        do_case(os.path.join(args.pred_dir, case),
                os.path.join(args.out_dir, case),
                logger)


if __name__ == "__main__":
    main()
