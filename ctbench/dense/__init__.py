"""Dense (slice- and patch-level) probing pipeline.

Stages, in run order:
  1. extract     -- frozen-backbone embedding extraction
                    (extract_2d, extract_3d, extract_tapct)
  2. groundtruth -- ReXGroundingCT / TotalSegmentator label grids matched to
                    each model's token geometry
                    (groundtruth_2d, groundtruth_3d, groundtruth_tapct)
  3. probe       -- linear probe grid search + evaluation on the saved
                    embeddings and labels (probe)
"""
