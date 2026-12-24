# Collective defence against unknown cyberattacks

Six simulated organisations train an intrusion detector together. They share **signed model updates, never traffic**.
We hide one attack family from all of them and measure how much of it they can still detect at a 1% false-alarm target,
what privacy costs, and whether tampering is caught.

Course project for AID 413 Data Security, E-JUST, December 2026.
**Start with the report: [AID_413_Project_Report.pdf](AID_413_Project_Report.pdf).**

![Demo, Share step: a hidden password-guessing attack replayed at the six organisations](proposal/demo_share.png)

## Results

| # | Question | What we found | Our target |
|---|---|---|---|
| 1 | Is the detector sound on known attacks? | Improved detector within 3 points of XGBoost in 6 of 6 organisations (first detector: 4 of 6) | Met by the improved detector |
| 2 | Does host behaviour reveal unseen families? | Average detection rises from 29% to 70% | Met |
| 3 | Do members gain immunity? (core) | 81% of a hidden attack detected when sharing inside one network, 59% alone (+22.5 points) | Met; target changed after first results |
| 4 | Who should share with whom? | Members of the same network. On average, sharing across both networks is no better than training alone | Met on new runs |
| 5 | Do updates leak traffic? | Yes. Privacy noise stops the attack, but its first setting also removed the gain of a report | Met; target changed after first results |
| 6 | Are tampering attempts stopped? | All forged updates rejected. The calibration check protects detection, but also rejects clean data in 5 of 9 cases | Met on average; question changed |
| 7 | What is left with every defence on? | With the first versions of the defences, nothing | Met (name the best setting) |
| 8 | Can the weak points be fixed? | Five fixes meet their targets on new runs. Two more were developed further in experiment 9 | Met for the five we claim |
| 9 | Can one detector protect every family? | Final system: 93% of a hidden attack detected when sharing, 58% alone. Each of the six families gains 21 to 79 points on average | Met; narrowed after seeing results |

**How far to trust this.** The organisations are simulated from two public datasets, and each result is an average of three to
five runs on the same test flows. Several targets were changed after we had seen results: in experiment 9, for example, scanning gained
in two of three runs, so we claim the average gain and not a gain in every run. Section 06 of the report lists every
change, section 10 the limits, and [DECISIONS.md](DECISIONS.md) every design decision.

## Try it without the data

The saved results are in the repository, so these work right after cloning (Python 3.10):

```
pip install -r requirements.txt
```

| What | How |
|---|---|
| Demo | Open `demo/index.html` in a browser, or run `streamlit run app/dashboard.py` |
| All results and plots | `notebooks/06_results_and_plots.ipynb` (runs in seconds) |
| Rebuild the report | `python scripts/build_report.py` (needs Edge or Chrome for the PDF) |
| Test the pipeline on fake data | `python tests/smoke_test.py` |

The demo has six steps: Hit, Share, Explain, Spy, Tamper, Results. Click the page once, then use the arrow keys to move and Space
for the main button. **It replays saved test flows. It is not a live packet capture.**

## Reproduce everything

1. Download the two datasets. They are not in this repository.
   - Corrected CIC-IDS2017 (Engelen et al., 2021): the five daily CSV files go to `data/raw/cic_corrected/`
   - [CIC-UNSW-NB15](https://www.unb.ca/cic/datasets/cic-unsw-nb15.html): `CICFlowMeter_out.csv` goes to `data/raw/unsw/`
2. Finished jobs are skipped. To really run them again, first move `results/shards/` somewhere else.
3. Run notebook 01, or the first two commands below. Then run the experiments:

```
python scripts/run_pipeline.py                # audit, host behaviour, six organisations
python scripts/run_full.py prepare            # partitions and the cache that all jobs share
python scripts/run_full.py run --workers 3    # the experiments, in parallel; continues where it stopped
python scripts/run_full.py status             # which jobs are finished
```

4. The direct spy attack of experiment 5 is separate: `python scripts/spy_attack.py password 0` for each of `password`, `dos`
   and `scan` with runs 0, 1 and 2, then `python scripts/spy_attack.py merge`.
5. Run notebooks 02 to 06, then `scripts/build_demo.py` and `scripts/build_report.py`.

It needs no graphics card, but it takes many hours on a laptop. Keep the default number of threads (`IDS_THREADS`, 2): another
number changes the rounding, and that moved some detection rates by up to 50 points.

| Notebook | What it does |
|---|---|
| `01_data_and_organisations` | Audit, common features, host behaviour and gateway check, six organisations, split by time |
| `02_detector_and_federation` | Experiments 1 and 2, federation check, signature tests |
| `03_immunity` | Experiments 3 and 4 |
| `04_privacy_and_poisoning` | Experiments 5 and 6 |
| `05_everything_together_and_demo` | Experiments 7, 8 and 9, risk score, scorecard, demo data |
| `06_results_and_plots` | Reads `results/` only: every table and figure |

## Layout

| Path | Contents |
|---|---|
| `config.py` | All settings: organisations, hidden families, sizes, rounds |
| `src/` | The logic. `models.py` detector and thresholds, `features.py` host behaviour, `federated.py` signed training, `experiments.py` experiments 1 to 7, `improve.py` the fixes of experiment 8, `evidence.py` the final system of experiment 9, `privacy.py` and `attacks.py` the attacks, `report.py` the verdicts |
| `scripts/` | Job runner, spy attack, and the builders of the notebooks, demo and report |
| `results/` | Saved tables, figures, and one file per finished job in `shards/` |
| `report/`, `proposal/` | Sources of the two PDF files |
| `demo/`, `app/` | The demo page and its Streamlit wrapper |
| `tests/` | End-to-end check on fake data |

## Not included

Secure aggregation, evasion attacks on flow features, a language-model report for analysts, and the comparison of raw against
cleaned data. Protection across two different networks was tested and not found.

The current proposal is [version 3](AID_413_Project_Proposal_Revised_v3.pdf). It replaces version 2, which is still in the Git history, and
`Proposal_addendum.md`, which is kept as a record only.

## Team

Nour Ezz, Marwan Ayman, Mahmoud Amr, Amer Mohamed. Instructor: Dr. Ahmed Arafa.
