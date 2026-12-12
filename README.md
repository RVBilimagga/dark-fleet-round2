# Dark Fleet: ML Challenge Round 2

Classifying ship behaviour from AIS tracks under a sea-to-sea domain shift.

Training data comes from the **Arabian Sea** (June to August, 25,000 labelled ships). Evaluation is on the **Bay of Bengal** (October to November, 15,000 test ships, plus 25,000 unlabelled tracks). Each ship gets one of 18 behaviours (transit, fishing types, anchoring, ship-to-ship transfers, GPS spoofing, identity swaps, going dark, and others). The metric is macro-F1.

**Final public leaderboard score: 0.3930** (`submission.ipynb` reproduces the submitted file).

## Repository

| File | What it is |
|---|---|
| `submission.ipynb` | Standalone end-to-end pipeline: raw competition data in, `submission.csv` out |
| `README.md` | This document |

The competition data is not included. To run, place the competition files in a `data/` folder next to the notebook and run all cells. The notebook writes every pipeline module to disk, runs the stages in order, and writes `submission.csv`.

**Requirements:** Python 3.11, polars 1.38, pandas, numpy, scipy, scikit-learn, matplotlib, lightgbm 4.7, xgboost 3.2. CPU only, about 16 GB RAM, about 3 hours on a 12-core machine. All randomness is seeded.

## Architecture

```mermaid
flowchart TD
    A[Raw AIS pings<br/>train / test / unlabelled] --> B[Train thinning augmentation<br/>3 copies mimicking Bay of Bengal reporting]
    A --> C[Bay of Bengal speed mapping<br/>per vessel type, quantile-based]
    B --> D[Per-ship features ~220]
    C --> D
    S[Side tables<br/>vessels, registry, port calls,<br/>licences, zones, ports] --> D
    D --> E[Encounter features<br/>ships within 3 km at the same time]
    E --> F[Size mapping<br/>Bay of Bengal fleet onto Arabian Sea scale]
    F --> G[Noise model: LightGBM 5-fold OOF]
    G --> H[Confident learning<br/>relabel 8,000 mislabelled ships]
    H --> I[10 gradient-boosted models<br/>XGBoost + LightGBM, 4 fold splits,<br/>with and without weather features]
    I --> J[Geometric-mean blend + temperature calibration]
    J --> K[Expected macro-F1 decision on<br/>Bay of Bengal posteriors]
    K --> L[Identity-swap rule + cluster consistency fix]
    L --> M[submission.csv]
```

### 1. Per-ship features

Every ship's track is reduced to about 220 features, built with polars:

- **Movement:** speed bins and quantiles, turning rates, rolling turn sums, circling and U-turn fractions, hourly speed regimes (set, soak and haul patterns for longlining).
- **Navigation status mix:** share of pings under way, at anchor, fishing, not under command, and so on.
- **Gaps and anomalies:** largest gaps and where they happen, implied speed between consecutive positions, position jumps.
- **Signal physics:** terrestrial signal strength falls roughly linearly with distance from shore (`rssi = -60.03 - 0.3472 * dist_shore_km`). Large positive residuals mean the reported position is fake, which flags GPS spoofing.
- **Geometry:** path length, displacement, straightness, radius of gyration.
- **Places:** distance to commercial ports, fishing ports and offshore anchorages, declared destination, time inside protected zones, fishing-licence validity per ping (sector, date and gear).
- **Transponder:** changes of antenna dimensions or draught mid-track.
- **Side tables:** vessel registry (type, size, age, owner fleet size), flag and name changes, port calls, licences.

### 2. Handling the sea-to-sea shift

The Bay of Bengal differs in fleet, reporting and operating speeds. An adversarial classifier separates raw train and test features almost perfectly, so the shift was handled explicitly:

- **Thinning augmentation:** each training track gets random receiver outages (Poisson count, 0.5 to 2 hours long) and 15% message loss. That matches the Bay of Bengal gap and cadence statistics. Three augmented copies are used for training.
- **Speed mapping:** Bay of Bengal operating speeds run about 0.8x Arabian Sea speeds. Speeds are quantile-mapped per vessel type and speed regime onto the Arabian Sea scale, keeping drift and stationary regimes unchanged.
- **Size mapping:** the Bay of Bengal fleet is about 20% shorter, with roughly half the tonnage. Length, tonnage and antenna dimensions are quantile-mapped per vessel type.
- **Validation:** coast geometry is mirrored correctly between seas (sea to the west in the Arabian Sea, to the east in the Bay of Bengal). High-precision rules for spoofing, breakdowns and transfers agree with model predictions on test 94 to 100% of the time.

### 3. Encounter features

Some behaviours involve two ships: fuel transfer, catch transshipment, rescue and identity swap. Positions are binned in time (20 minutes) and space (0.03 degrees), and neighbouring cells are joined to find ship pairs within 3 km. For each ship the best partner is kept: contact duration within 0.5, 1 and 3 km, minimum distance, speeds during contact, partner vessel type and size, and whether the pairing is mutual. Bay of Bengal pairs are computed over test and unlabelled ships together.

### 4. Label noise: confident learning

The training labels are noisy. A LightGBM model is trained with 5-fold cross-validation, and its out-of-fold probabilities are compared with the given labels. A ship is flagged when its given label scores below that class's mean self-confidence while another class scores above its own threshold. The 8,000 flagged ships with the largest margin are **relabelled** to the confident class.

Relabelling beat dropping the flagged ships, and both beat training on raw labels:

| Training labels | OOF macro-F1 (decision tuned) |
|---|---|
| Raw labels | 0.374 |
| Drop 8,000 flagged ships | 0.399 |
| Relabel 8,000 flagged ships | 0.417 |

### 5. Models

Ten gradient-boosted models are trained on the relabelled targets, each with 5 folds:

- XGBoost and LightGBM.
- With all features, and without weather/current/night features. Those carry no label signal but shift between seas.
- Four different fold splits, for variance reduction.

Folds are assigned by hashing ship IDs. Out-of-fold scores are always measured against the original labels. Class weights are the square root of inverse frequency.

### 6. Decision layer

Macro-F1 rewards every class equally, so the final decision matters as much as the model:

- **Temperature calibration** of the blended probabilities, fitted on out-of-fold predictions.
- **Expected macro-F1 bias:** a per-class additive log-bias is chosen to maximise the expected macro-F1 computed from the Bay of Bengal posteriors themselves. No labels are needed, so the decision adapts to the Bay of Bengal class mix. On out-of-fold data this label-free rule matches a bias tuned directly on labels (0.4166 vs 0.4179).
- **Identity-swap rule:** a mid-track change of antenna dimensions was 100% precise in training. In the Bay of Bengal test set, 50 of the 58 ships with this signature were also confirmed as swaps by a matched partner jump.
- **Cluster consistency:** some label pairs are indistinguishable within a vessel type. Domain-shift noise scattered test ships across those pairs, so each vessel type gets the single label the out-of-fold decision assigns to it.

## What we found in the data

These findings shaped the design:

- **Coin-flip label pairs:** within a vessel type, cargo vs tanker transit, trawling vs research survey, and anchor vs rendezvous cannot be separated by any feature (AUC 0.49 to 0.58). That includes 50 noise and generation fingerprints such as timestamp digits, rounding, file order and GPS jitter. The best strategy for these pairs is a consistent per-type assignment.
- **Fishing behaviour follows licence gear, not the label:** ships' movement perfectly separates by licence gear (AUC 1.0). Inside each gear group, the fishing labels are mixed at random.
- **Violation classes are only partly visible:** about 20% of spoofers, 10% of identity swaps and 25 to 30% of sanctioned tankers show a detectable signature. The rest look exactly like normal ships of their type. Every visible case is caught: all 50 confirmed swap ships in test are predicted correctly.
- **Different behaviour mix in the Bay of Bengal:** violation signatures fire much more often on test than in train. Identity swaps run about 9.5x the train rate, breakdowns 2.3x, and spoofing and transfers about 1.6x.
- **Weather, currents and season carry no label signal:** per-label means are flat, the label mix is constant across months, and weather has no effect on speed.

## Results

| Submission | Public LB |
|---|---|
| LightGBM, speed-mapped Bay of Bengal, ratio bias | 0.3668 |
| Confident-learning drop + expected-F1 decision | 0.3868 |
| Confident-learning relabel, XGBoost + LightGBM | 0.3923 |
| **10-model relabel ensemble + cluster consistency (final)** | **0.3930** |

The public leaderboard covers about 30% of the test ships, so scores carry roughly ±0.012 of sampling noise.

## Approaches that did not help

- Pseudo-labelling the Bay of Bengal ships (self-training): public LB dropped.
- A second round of relabelling from the relabelled model: OOF dropped.
- A transformer sequence model on raw pings: below the boosted trees, and no gain in the blend.
- EM and confusion-matrix prior estimation: unstable under the shift.
- kNN smoothing of posteriors: OOF dropped.
- Semantic relabelling of the coin-flip pairs: the test labels follow the training mapping.
