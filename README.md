# Collective defence against unknown cyberattacks

Six simulated organisations train an intrusion detector together. They share **signed model updates, never traffic**.
We hide one attack family from all of them and measure how much of it they can still detect at a 1% false-alarm target,
what privacy costs, and whether tampering is caught.

Course project for AID 413 Data Security, E-JUST, December 2026.
**Start with the report: [AID_413_Project_Report.pdf](AID_413_Project_Report.pdf).**
The research paper written from the project, in IEEE format (26 pages, 58 references): [Collective_Defence_Paper.pdf](Collective_Defence_Paper.pdf).

![Demo, Share step: a hidden password-guessing attack replayed at the six organisations](proposal/demo_share.png)

## Research gap and contributions

Each part of this system exists in the literature: federated intrusion detection, detection of unseen attacks, leakage from updates, robust aggregation.
**No study we found measures whether organisations that train a detector together, without sharing traffic, protect each other against an attack family
none of them has seen, at a fixed false-alarm rate, while also showing whom they should share with and testing the privacy, authenticity and integrity of
the same federated system.** The closest study (PROTEAN, ESORICS 2025) reports no false-alarm rate and leaves malicious members open; others measure the
benefit on known attacks, send data of a new class to the server, or test one defence at a time. Report section 03 compares eight studies column by column.

| | Contribution | Evidence |
|---|---|---|
| C1 | A stricter test: hide a family from everyone, one member reports it, the others are measured at a fixed 1% false-alarm rate against a control and against training alone | experiments 3 and 9 |
| C2 | Host behaviour over time for unseen families | 29% → 70% detected (experiment 2) |
| C3 | Whom to share with: members of the same network | 77% same network, 59% all six, 60% alone (experiment 4) |
| C4 | A detector that adds up evidence under one threshold, so every family gains | 58% → 93%, each family +21 to +79 points, 1.15% false alarms (experiment 9) |
| C5 | Privacy, authenticity, integrity and the alert threshold attacked on the same system, alone and together | experiments 5 to 9 |
| C6 | Every node and design documented and run in 22 notebooks; targets written before the runs that judge them, changes reported | `DECISIONS.md`, report section 06 |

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
5. Run notebooks 02 to 06, then `python scripts/build_node_notebooks.py --run` (notebooks 07 to 14, about 15 minutes) and `python scripts/build_extra_notebooks.py --run` (15 to 20, about 40 minutes; run 16 before 18), `python scripts/build_fl_notebook.py --run` (22, about a minute), `scripts/build_demo.py` and `scripts/build_report.py`.

It needs no graphics card, but it takes many hours on a laptop. Keep the default number of threads (`IDS_THREADS`, 2): another
number changes the rounding, and that moved some detection rates by up to 50 points.

Every number in `results/` is computed by a code cell in a notebook: notebooks 02 to 05 start with the exact code of every result shard, and notebook 21 maps each file to its cell.

| Notebook | What it does |
|---|---|
| `01_data_and_organisations` | Audit, common features, host behaviour and gateway check, six organisations, split by time |
| `02_detector_and_federation` | Experiments 1 and 2, federation check, signature tests |
| `03_immunity` | Experiments 3 and 4 |
| `04_privacy_and_poisoning` | Experiments 5 and 6 |
| `05_everything_together_and_demo` | Experiments 7, 8 and 9, risk score, scorecard, demo data |
| `06_results_and_plots` | Reads `results/` only: every table and figure |
| `07_architecture_overview` | Every part of the architecture with a drawing: system, data pipeline, nodes, models, the four detector designs, federated rounds, coordinator, threats, privacy, all settings |
| `08_node_coordinator` | The server node: keys, signed messages, a full 10-round training of A-B-C through it with the Guard, a malicious member, aggregation rules, the privacy spy |
| `09_node_A` to `14_node_F` | One organisation node each: its role, data, hosts, scaling, every model it runs (with sizes), live training, thresholds, detection by model, one signed round, DP noise, and its rows in experiments 1-9 |
| `15_data_exploration` | The two datasets: families, sub-types, time, feature distributions, redundant inputs, mutual information, the shift between networks, host behaviour by family |
| `16_thresholds_and_conformal` | The 1% threshold at every node: measured against target, drift, calibration size, design 1 against design 4, poisoned calibration and both checks |
| `17_federated_learning_mechanics` | Non-IID nodes; FedAvg, FedProx, one group per network, alone and pooled, measured after every round; update geometry; communication cost |
| `18_security_lab` | Signature cost and bit flips, a malicious member against every aggregation rule and the Guard, the spy at every privacy level |
| `19_risk_score_and_explanations` | The 0-100 risk score, choosing w, verdicts, per-feature reconstruction error, SHAP |
| `20_concepts_and_glossary` | Every concept of the project with its formula, its place in the code and a small runnable example |
| `21_every_result_file` | Register: every file and figure in `results/` with the notebook cell that computes it, its numbers, and a check that no figure is missing or empty |
| `22_federated_learning_every_model` | Federated learning model by model: every model by name and whether it is federated, the update tensor by tensor, one live round of network 1 member by member, FedAvg checked by hand, every federated setting of experiments 1-9, what each node keeps to itself |

## Layout

| Path | Contents |
|---|---|
| `config.py` | All settings: organisations, hidden families, sizes, rounds |
| `src/` | The logic. `models.py` detector and thresholds, `features.py` host behaviour, `federated.py` signed training, `experiments.py` experiments 1 to 7, `improve.py` the fixes of experiment 8, `evidence.py` the final system of experiment 9, `privacy.py` and `attacks.py` the attacks, `report.py` the verdicts, `diagrams.py` the architecture drawings, `data.py`, `partitions.py` and `pipeline.py` the data audit and the six organisations, `risk.py` the risk score |
| `scripts/` | Job runner, spy attack, and the builders of the notebooks, demo and report (`report_architecture.py` writes the architecture and node pages) |
| `results/nodes/`, `results/labs/` | Summaries of notebooks 08-14 and 22, and of 15-19, read by the report and registered in notebook 21 |
| `results/` | Saved tables, figures, and one file per finished job in `shards/` |
| `AID_413_Project_Report.pdf`, `AID_413_Project_Proposal_Revised_v3.pdf` | The report and the proposal |
| `Collective_Defence_Paper.pdf` | The research paper (IEEE format). Only the PDF is released; its LaTeX source is not in the repository |
| `report/`, `proposal/` | Sources of the report and proposal PDFs |
| `demo/`, `app/` | The demo page and its Streamlit wrapper |
| `tests/` | End-to-end check on fake data |


## Team

Nour Ezz, Marwan Ayman, Mahmoud Amr, Amer Mohamed. Instructor: Dr. Ahmed Arafa.
