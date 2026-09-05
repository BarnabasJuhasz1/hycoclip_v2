# Selection criterion for the m0-m5 entailment-loss ablation

Written and committed before any of the six 90k-iteration runs (m0-m5) are
launched, and before any of their results exist. This file is the
pre-registration: the ranking rule below is fixed now precisely so it cannot
be adjusted after seeing which arm wins.

## Arms

`aperture.mode in {meru, domain}` x `negatives.mode in {none, reversed, batch}`:

| arm | aperture | negatives |
|-----|----------|-----------|
| m0  | meru     | none      |
| m1  | domain   | none      |
| m2  | meru     | reversed  |
| m3  | meru     | batch     |
| m4  | domain   | reversed  |
| m5  | domain   | batch     |

m0 (meru, none) is the configuration of the existing trained checkpoint
referred to elsewhere as "M0" (`hycoclip_vanila/checkpoint_00030000.pth`),
which this whole study is gated against.

## Primary gate

An arm is only eligible to be selected if **both**:

- zero-shot classification accuracy is within 1.0 point of M0
- retrieval R@1 is within 1.0 point of M0

Arms failing this gate are excluded regardless of any other metric. If an
arm's box-draw stream, RNG seed, or any other infrastructure factor is later
shown to be the cause of a gate failure rather than the actual loss
formula/aperture mode, that arm may be re-run and re-gated -- but the gate
threshold itself does not move.

## Secondary ranking, among arms that pass the gate

Applied in this order; each tier only breaks ties left by the previous one:

1. Radial ordering accuracy (fraction of pairs where the entailed/broader
   concept sits at the expected smaller Lorentz-model radius)
2. Positive-vs-random satisfaction-rate separation (entailment-cone
   satisfaction rate on true positive pairs minus on random pairs)
3. Aperture spread: p95 - p5 of half-aperture angle across the population, in
   degrees

## Predictions

Made now, before any of m1-m5 have been trained, so they can be checked
against outcomes rather than fitted to them:

1. **m4's reversed term will be inactive**, and m4 will land close to m1.
   Reasoning: annealing `theta_max` down over training shrinks `aper(ch)`,
   which makes the reversed hinge *less* active over time, not more -- so
   m4's negatives.mode="reversed" term is expected to contribute little
   beyond what m1 (domain, none) already does.
2. **m5 is the predicted winner.**
3. **m1 is expected to be the weakest arm.**

## Known confound, disclosed up front

M0 was trained before `GroundedDatasetTarMapper` had a seeded box-choice
RNG (it drew boxes from Python's unseeded global `random` module, which is
not reproducible from any seed). m1-m5 all use a newly seeded mapper and are
therefore mutually comparable under a shared seed, but none of them can
reproduce M0's exact box draws. See `hycoclip/data/webdataset_mapper.py`'s
`GroundedDatasetTarMapper` docstring and `scripts/test_box_seed.py`.
