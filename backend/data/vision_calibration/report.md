> **Historical experiment snapshot (November 2026, 80-house blind Street View test).** Production decision thresholds in [`streetview.py`](../../src/landlord_radar/streetview.py) were subsequently updated (`CONFIRM_MIN_SIMILARITY = 0.82`, `CONFIRM_MIN_MARGIN = 0.20`, `REFUTE_MAX_SIMILARITY = 0.55`, `REFUTE_MARGIN = -0.15`), alongside trained frontage scoring when model weights are installed.

# Blind Street View frontage test

80 random houses, each with 5.7 same-side neighbours on average.
The query image (standing in for the advert photo) is the target house from a different panorama with random heading, pitch and zoom offsets.

## How often the matcher finds the right house
- Ranks the true house above every neighbour: **38.8%**
- Median score, true house: 0.701; best-scoring neighbour: 0.732
- Separation of true house vs neighbours (AUC): 0.645 overall; by component {'deep_embedding_similarity': 0.627, 'lab_pyramid_similarity': 0.571, 'fenestration_hog_similarity': 0.572, 'orb_ransac_similarity': 0.643}
- Reweighted components (leave-one-street-out): AUC 0.662, ranks true house first 36.2%

## Current decision rules (confirm ≥0.78 with +0.20 margin; rule out <0.55 or margin < −0.02)
- Right house suggested: confirmed 11.2%, **wrongly ruled out 16.2%**
- Wrong (neighbouring) house suggested: confirmed 6.2% (95% upper bound 13.8%), ruled out 31.2%
- Street sweep: picks the right house 0.0%, a wrong house 0.0% (95% upper bound 4.6%)

## Score of the true house (to set a safe rule-out floor)
- {'1th_pct_of_true_matches': 0.478, '5th_pct_of_true_matches': 0.532, '10th_pct_of_true_matches': 0.579, '25th_pct_of_true_matches': 0.646, '50th_pct_of_true_matches': 0.701}
