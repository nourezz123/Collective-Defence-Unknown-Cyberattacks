> **Superseded by `AID_413_Project_Proposal_Revised_v3.pdf`.** Kept as a record only. Its line on experiment 5 is wrong (see `DECISIONS.md`, item 31).

# Collective Defence Against Unknown Cyberattacks: addendum to the proposal

AID 413 · Data Security · E-JUST

## Scope of this addendum
The seven experiments of the proposal are unchanged, and all seven were run. The three analyses below were **added after seeing the first results**.
They are extra findings, not replacements, and they had no success level set in advance.

## Original experiments: outcome

| # | Question | Outcome |
|---|---|---|
| 1 | Is the detector sound on known attacks? | Partially met: 4 of 6 organisations |
| 2 | Does host behaviour reveal unseen families? | Met: detection 29% to 70% |
| 3 | Do members gain immunity? | Partially met: password +37 points; five families between -5 and +4 |
| 4 | Does immunity cross networks? | Not proven: the 95% intervals include zero |
| 5 | Do updates leak traffic, and what does the fix cost? | Met, with a caveat: the attack failed even without noise |
| 6 | Can one member break it? | Not met: the best aggregation kept 11% of the gain in its worst case; no forged update accepted |
| 7 | What is left with every defence on? | Met: best setting named (no noise, plain averaging, +12 points) |

## Additional analyses

### A1. Can a poisoned calibration window be caught?
Attack flows are mixed into one member's benign calibration data to raise its alarm threshold. Detection of the hidden family at 5% poisoning:

| Hidden family | Clean | Poisoned, no defence | Poisoned, checked window |
|---|---|---|---|
| DoS | 84% | 16% | 99% |
| Password | 22% | 1% | 22% |
| Scan | 34% | 6% | 35% |

The defence raised false alarms on DoS (about 2.5% against 1.4%).

### A2. Are tampered updates rejected?
The legitimate update was accepted. Replayed, altered, wrongly signed and re-labelled updates were all rejected. This shows who sent an update and that it
was not changed. It does not show that the update is honest (see experiment 6).

### A3. How few attack flows does the first victim need? (password only)

| Flows shared through the update | 50 | 200 | 1000 |
|---|---|---|---|
| Gain for members not hit, net of control (points) | +33 | +35 | +37 |

Most of the gain is already there at 50 flows. The intervals are wide (3 seeds), and this holds for password attacks only.

## Changes to the method during the project
* Calibration and test benign flows are now taken from the same period, in alternating blocks (a single block gave invalid thresholds).
* Immunity is measured on the shared model with each member's own thresholds, without local fine-tuning (fine-tuning erased the new knowledge).
Both changes were made after earlier runs had been seen. Details: `DECISIONS.md`, items 23 and 27.
