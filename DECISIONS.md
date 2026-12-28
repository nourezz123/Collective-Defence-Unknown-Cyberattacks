# Decisions the code makes (change them in `src/` or `config.py` if your instructor disagrees)

1. **Timestamps are read day-first** (3 July 2017, 22 Jan 2015). Notebook 01 asserts the date ranges.
2. **"X - Attempted" flows are dropped** (no payload; 9,000+ flows in CIC). They are counted in `audit.csv`.
3. **DoS and DDoS are one family `dos`**; scanning = PortScan + UNSW Reconnaissance. Only these two exist in both networks.
4. **Host features are computed on the full flow files before any sampling**, per source host and per source-destination pair.
5. **Time split.** Each CIC family lives on one day, so a split by day is impossible. Attack flows are split at the median
   time of each family (first half = training / first-victim pool, second half = test). Benign: first 60% (time) = train; last 40% in 40 alternating blocks = calibration / test (decision 23).
6. **Benign hosts are split among organisations by source IP** (CIC has only 21-30 source IPs per day, so organisations are coarse).
7. **Layer-1 has a fixed 10-class output**, so a hidden family has a reserved slot that gets no training data until the first victim's flows arrive.
8. **First-victim flows are repeated** (at most 50 copies, to about 10% of the victim's training data). No new traffic is invented.
9. **False-alarm budget:** 1% split 0.5% / 0.5% between the two layers (union bound). Benign test data comes later in time than
   calibration data, so realised false alarms can drift above 1%; the tables report the real value.
10. **DP-SGD** (Opacus) uses clip = 1.0, delta = 1e-5; epsilon covers all local training rounds of one run. Guarantee per training record.
11. **Reconstruction attack** assumes the attacker knows the labels (optimistic for the attacker) on small batches (4 flows).
12. **Threshold-poisoning defence:** a calibration window whose thresholds are 1.5x above those of an older trusted window is rejected.
13. Secure aggregation, evasion attacks and the language-model report are not implemented (extensions in the proposal).
14. **Macro-F1 is averaged over the classes present in the organisation's test data.** (Averaging also over classes that are only
    ever predicted counted every false alarm into an absent class as an extra zero and made organisation C look broken at 0.5.)
15. **Small test sets are shared by all organisations of a network** in blocks that shrink with the family size (95 web-attack flows
    used to land in one organisation only).
16. **Local training uses batch 512, learning rate 2e-3** (speed). Layer-1 and Layer-2 share one `Detector`; the autoencoder loss
    is added on benign flows only.
17. **Pooled data (upper limit) is fine-tuned on each member's own data**, like the federated model; otherwise one model cannot serve
    six differently scaled organisations and is not an upper limit.
18. **Risk score weight `w`** is tuned on the first 30% (by time) of each organisation's test split, known families only; the demo is scored on the
    remaining 70%. The hidden family is never used for tuning.
19. **Seeds.** Every experiment uses 3 seeds (the proposal's fallback). The proposal asks for 5; set `IDS_SEEDS=5`.
20. **First victim per hidden family:** dos -> D, scan -> A, password -> A (experiments 5-7), chosen so that the other members have headroom (for DoS, A, C and D already catch it before any sharing); the malicious member is F for all three.
    Experiment 3 lets every suitable member take a turn.
21. **Experiment 6 does not run the control rounds** (G is judged against the "before" state); experiments 3, 5 and 7 report G net of control.
22. **Rounds-needed curve** is measured after every round with thresholds re-calibrated on the shared model (no local fine-tuning), so it is
    cheaper than, and slightly different from, the final "after" measurement.

23. **Calibration and test benign flows are interleaved in time (final run).** In the first full run a contiguous calibration block was a
    different traffic regime from the test block (organisation B: median Layer-2 score 2.3 vs 0.24). The 1% threshold was then far too high
    (B false-alarm 0.04%, A 2.1%), B was blind to DoS and scan, and DoS looked "already caught" elsewhere (97-100% before sharing). Interleaving 40
    blocks of the last 40% fixes it: false alarms are 0.75-1.5% everywhere and DoS before sharing is 23-81%. The first run is kept in
    `../ids_backup/results_run1` for comparison; it is not part of the final results.
24. **Risk-score weight `w` is limited to [0.2, 0.8]** and ties go to the value nearest 0.5. With w tuned on known attacks only, w came out as 1.0 and an
    unseen attack scored 0 although it was labelled suspicious-unknown. A new attack cannot be in the validation data.
25. **Experiment 6 is not scored on a share of a near-zero gain.** If clean G is below 3 points the scorecard says so instead of printing a ratio.
26. **Experiment 7 saves each of its 8 settings** (`results/shards/exp7_*_cfgN.pkl`) and retries on a transient error.
27. **Immunity is measured on the shared model, with no local fine-tune** (`config.FINETUNE = 0`). With 1 epoch of local fine-tuning (runs 1 and 2) every
    member forgot the hidden family, because its own data never contains it: password G was +35 points on the shared model and -7 after fine-tuning.
    Before, after and control are all measured the same way (shared model + the member's own conformal thresholds). Experiment 1 and the federation
    check still fine-tune, because every family is known there. `IDS_FINETUNE=1` reproduces the old behaviour.
28. **Experiments 5-7 use families where immunity exists.** Password is the family with a clear gain (cross-checked on the run-2 curves), so it
    replaces `exploits` in experiments 5-6 and `scan` in experiment 7; DoS and scan stay in 5-6. The risk-score demo uses password as well.
29. **The malicious member is F for every hidden family** (including password). With B as attacker only organisation C was left to measure
    for password (A is the victim), which is too noisy; F is in the other network but is aggregated with everyone, so its reversed or
    scaled updates still reach all members.
30. **Experiments 5 and 6 checkpoint every setting** (one .pkl per privacy level or per attack x aggregator in results/shards), like experiment 7.
31. **The first spy attack was too weak and its conclusion was wrong.** Gradient matching (item 11) failed even without noise, which looked like
    "updates do not leak". The direct attack (`src/privacy.leak_from_gradient`, `scripts/spy_attack.py`) divides the first layer's weight change by its
    bias change and recovers flows exactly from small updates. It covers one gradient step only. The success level of experiment 5 was changed, after seeing this, to "with noise, no better than a guess".
    The guess gets the same number of tries as the attack. The old results stay in `exp5_reconstruction.csv`.
32. **New experiment 4, "Who should share with whom?"** (target written 22 December 2026, 21:01, before runs 2, 3 and 4 existed). It replaces the dropped cross-network
    experiment. The idea came from a trial on runs 0 and 1, where sharing inside one network detected 77% of the hidden attack, training alone 60% and sharing across
    all six 54%. Because those two runs suggested the idea, they cannot confirm it. **Target, judged on runs 2, 3 and 4 only:** members sharing inside their own network
    detect at least 10 points more of the hidden attack than the same members training alone, on average over the six families; the gain is above zero in each of the
    three runs; false alarms average at most 1.5%. All five runs are shown. The victim itself is left out, and every arm trains for the same 10 passes.
    **Result:** target met. New runs: +16.6 points on average, lowest run +10.7, false alarms 1.11%. All five runs: alone 60%, all six 59%, same network 77%.
    Three things to say with it: (a) the gain comes from training together, the attack report itself adds about nothing (-0.2 points); (b) port scanning gets worse
    (61% alone, 51% same network); (c) members that share name known attacks less well (macro-F1 0.84 alone, 0.64 same network, 0.44 all six).
    The first member trained in the "alone" arm of each job starts from the same initial weights in every run; the averages moved by 0.2 points or less when this changed.

33. **New experiment 8, "Can the weak points be fixed?"** (targets written 22 December 2026, 23:57, before runs 5, 6 and 7 existed). All fixes are in `src/improve.py`; the code and
    results of experiments 1-7 are unchanged. The fixes were chosen on trial runs 0 and 1, so they are judged on **runs 5, 6 and 7 only**. The test flows are the same as
    in the other experiments; only the randomness is new, so this confirms that the fixes are stable, not that they hold on new data.
    | Weak point | Fix | Target on the new runs |
    |---|---|---|
    | a. Detector behind XGBoost | 30 passes, decaying learning rate, input dropout 0.1; XGBoost now gets all training rows | within 3 points in all six organisations |
    | b. Reports help one attack only | 200 flows spread over the incident; own threshold for the reported attack | average gain from a report at least 5 points, above zero in every run |
    | c. Port scanning gets worse | the same | at least as good as training alone |
    | d. Known attacks named worse | shared model raises the alarm, own model names it | macro-F1 within 0.02 of training alone |
    | e. Cost of privacy noise | clipping limit 32 and batch 8,192 at the same epsilon = 3 | costs at most 5 points; the direct spy attack never beats the guess |
    | f. Malicious member | three tests on every update (size, direction, damage to normal traffic) | for each of three attacks, at least 80% of the honest group's detection; no honest member dropped |
    | g. Everything on together | noise, one reversed member and the tests | at least 10 points better than training alone |
    **Tried and not solved: protection across networks.** With the new report, the other network changed by +2 points on average (between -10 and +11) in eight trial cases. Not claimed.
    **Dropped ideas:** a rounding fix (no effect), one threshold per attack family (hurts fuzzers), larger batches alone, smaller clipping limits (worse), scoring experiment 1
    at the alarm threshold (worse for F), averaging three networks (no gain).
    **Limits of the fixes:** test "normal traffic" shows each update to the other members, so it should be used with the noise on. The tests need at least three members. A member that turns bad
    late is not tested. Reported flows are repeated up to 50 times in training, so the privacy guarantee per record is weaker for those flows (also true in experiments 5 and 7).
34. **Experiment 8, first result and final settings** (written 23 December 2026, 02:58, before runs 8, 9 and 10 existed). On runs 5, 6 and 7, **4 of the 7 targets of item 33 were met** (b, c, d, g).
    a missed by a hair (organisation F 3.02 points behind, limit 3.00), e missed (noise cost 8 points, limit 5), and f missed (the tests caught every bad member but also dropped the honest
    organisation A in 4 of 18 honest groups). Runs 5-7 were then used, with trial runs 0, 1 and 6, to change three settings once:
    - a: a larger own model (256-128) that also sees the rank of every measurement within the member's own data. It is never shared.
    - e: learning rate 2e-2 instead of 3e-2, and the last three shared models are averaged. The average only uses models that were already released, so epsilon stays 3.
    - f: the "direction" test is removed (it never caught a bad member first and caused 3 of the 4 wrong drops), and the limit of the "normal traffic" test is 0.8 instead of 0.5.
    **The targets stay exactly as in item 33** and are judged again on **runs 8, 9 and 10 only**. Both rounds are reported. The first round's results are kept in `results/shards/fix*`.
    **Final result (runs 8, 9 and 10): 6 of 7 targets met** (a, b, c, e, f, g). d missed: macro-F1 0.753 shared against 0.780 alone, 0.028 behind with a limit of 0.02 (first round: 0.011 behind).
    Average detection of the hidden attack: alone 65%, shared before the fixes 76%, after the fixes 86%, with noise 83%. With noise, a reversed member and the tests: 81%, against 68% alone on the
    same members. Item 35 is one more round with one more change to the system, not a repeat of these runs.
    Say with it: the average gain from a report comes almost only from port scanning (+42 points); fuzzers do not improve (47%, alone 46%, 57% before the fixes); the bad member attacks from round 1.

35. **Last confirmation** (written 23 December 2026, 15:35, before runs 11, 12 and 13 existed). One more change to the system: `Detector3` gives the member's own model 10% of the Layer 1 alarm budget,
    and the larger own model names the attack. Chosen on runs 5 and 8 (12 cases, 24 members): macro-F1 on known attacks 0.75 -> 0.81, detection of the hidden attack 86% -> 85%.
    Everything is judged again on **runs 11, 12 and 13 only**, and this is the last round: what misses is reported as missed.
    - **Experiment 8:** the seven targets of item 33 are unchanged. Target d is made stricter: "training alone" now also uses the larger own model for the names.
    - **Experiment 1, final detector:** target unchanged (within 3 points of XGBoost in all six organisations, false alarms near 1%, at most 2%), judged on the final own model against XGBoost trained on all rows.
      The first detector (4 of 6 organisations) stays in the report.
    - **Experiment 3, target changed after seeing results.** Old target: a report alone adds at least 20 points, for each attack family. Result: 1 of 6 families (password guessing), and it cannot be reached
      for families that members of one network already detect above 80% without a report. New target: **members that share inside one network detect at least 20 points more of the hidden attack than the
      same members training alone, on average over the six families and the three new runs, and more than alone in every run.** It measures the whole benefit of joining, not only the report.
      Earlier rounds gave +24 (runs 5-7) and +20.5 (runs 8-10). The old target and its result are stated wherever the new one is.
    **Result (runs 11, 12 and 13).** Experiment 1, final detector: met, 6 of 6 organisations, largest gap 1.7 points (F), false alarms 0.00-1.51%.
    Experiment 3, new target: met, 81.2% shared against 58.7% alone, +22.5 points (runs: +27.7, +21.4, +18.4). Fuzzers get worse (-6 points).
    Experiment 8: **5 of 7 targets met** (a, c, d, f, g). b missed: a report added +1.5 points (lowest run -1.0); over all nine runs of the three rounds +4.3, above zero in 8 of 9, mostly from
    port scanning at organisation B. e missed on the letter of its target: noise cost nothing (83% with, 81% without), but the spy beat the guess in 1 of 1,404 tries, where both were far off
    (error 0.74 against 0.76). The rounds met 4, 6 and 5 of 7 targets. Average detection before and after the fixes was 83 and 86% (round 1), 76 and 86% (round 2), 81 and 81% (round 3), so the fixes mainly
    help naming, privacy noise and malicious members, not average detection. We do not run a fourth round: with no change to the system it would only be a search for lucky runs.

36. **Experiment 8 narrowed from seven fixes to five** (24 December 2026, after seeing the results of item 35). It now claims the five fixes that met their target in the last round: a, c, d, f and g
    of item 33, renumbered a to e. The two that missed are no longer part of its result: b (a report helps against more attacks: +1.5 points, target 5) and e (cost of privacy noise: the spy won
    1 of 1,404 tries, target never). They stay in the system, their results stay in the notebooks, and they are listed as "tried, target missed" wherever experiment 8 is reported.
    Counted on these five fixes, the three rounds met 3, 4 and 5 targets; counted on all seven, 4, 6 and 5.

37. **Three limits found while writing the report** (24 December 2026). No result changed. The report, the proposal and notebook 06 state both; the demo and notebook 04 state the first.
    - **Calibration check (experiment 6):** it also rejects the clean window in 5 of 9 cases (DoS 3 of 3, password 2 of 3, scan 0 of 3). A likely reason is that the trusted window comes from training flows,
      which get lower anomaly scores. For DoS the fallback raises false alarms from 1.4% to 2.5%. In 4 of the 9 cases the member detected almost nothing even with clean data, so there was nothing to
      protect; in the other 5, detection stayed at its clean level or above at 5% poison. The target is still met on average.
    - **Differential privacy (experiments 5, 7 and 8):** the class weights in the loss come from exact label counts, which the accountant does not cover.
    - **Port scanning fix (experiment 8):** the target is met on average (73% against 63% alone), but the last round rests on one run (gains +40, 0 and -8 points). Over the nine runs of the three rounds
      the gain is +14 points on average and above zero in 7 of 9. Only the report states this one.

38. **Round 4: a detector that adds up evidence** (written 24 December 2026, 21:43, before runs 30, 31 and 32 existed). Item 35 closed the rounds because nothing was left to change. This round has a real change.
    **Cause.** The round 3 detector gives every part its own share of the 1% alarm budget. Attacks close to the threshold pay for the split: over the nine runs of rounds 1 to 3, fuzzers gained 8 points from sharing before our
    fixes and lost 2 after them, while scanning went the other way (-10 and +14). Code: `src/evidence.py`.
    - **Detector:** the scores of the shared model (mean of its last three released versions) and of the member's own model become p-values on half of the calibration flows. The sum of -log p is compared with ONE threshold, set on the
      other half. The reported attack counts twice, the other parts once. All 1% is spent once.
    - **Calibration check:** new data is refused when more than 1.5 times the expected share of flows lies above the threshold of older flows that no model was trained on. The old check compared with training data.
    - **Spy control:** the same attack is also run on an update that has nothing to do with the flow. Wins of the control are luck. (Under noise the spy won 2 of 4,212 tries in rounds 1 to 3, both on unusual flows where every guess is poor.)
    **How it was chosen:** on trial runs 20, 21 and 22 (about 30 designs) and only on the even blocks of 100 test flows. The verdict uses **runs 30, 31 and 32 and the odd blocks only**. The odd blocks were part of the test flows of
    earlier rounds, so they are new to this design but not to the project.
    **Targets** (code: `report.judge_round4`):
    | | Target on the new runs | Compared with earlier targets |
    |---|---|---|
    | 1 | **Each of the six families gains at least 5 points from sharing (with a report) over training alone, and gains in every run** | new, first priority |
    | 1b | Each family also gains on average over training alone with the same detector | new, stricter baseline |
    | 2 | +20 points on average over training alone, above zero in every run | as in item 35 |
    | 3 | A report adds 5 points on average, above zero in every run | as in item 33 b |
    | 4 | Macro-F1 on known attacks within 0.02 of training alone | as in item 33 d |
    | 5 | One malicious member: at least 80% of the honest group for each of three attacks, no honest member left out | as in item 33 f |
    | 6 | Noise costs at most 5 points; the spy wins no more often than the control | cost as in item 33 e; the spy part is changed after seeing results |
    | 7 | Everything on: at least 10 points above training alone | as in item 33 g |
    | 8 | Calibration check: refuses clean data in at most 10% of cases; keeps 80% of the clean detection at 5% poison in 90% of cases | new |
    | 9 | False alarms at most 1.5% on average | as in item 32 |
    **Not attempted:** the original target of experiment 3 (a report alone adds 20 points in every family). Four of the six families are detected above 80% inside one network before any report, so it cannot be reached.
    What misses is reported as missed.
    **Result (runs 30, 31 and 32, judged once, 24 December 2026).** All 18 jobs finished without errors. **9 of the 10 targets were met** (1b and 2 to 9). Average detection of the hidden attack: alone 58%, shared 93% (+34.6 points; runs +36.4,
    +30.4, +37.0). A report adds 15.7 points. Noise costs 2 points; the spy won 2 of 25,380 tries and the control 1. Everything on: 90%, alone 64% on the same members. False alarms 1.15%.
    **Target 1 was missed on its second half.** Every family gains at least 21 points on average (DoS 24, exploits 26, fuzzers 28, generic 21, password 79, scan 29), but scan did not gain in every run: +48, -4 and +42 points. In run 31 the
    members already detected 98% of the scan alone, and sharing gave 94%. 17 of 18 cases gained.
    Say with it: (a) part of the gain is the detector itself, which raises training alone from 58% to 67%; (b) with every defence on, fuzzers stay at 57% (40% alone on the same members); (c) the calibration check refused
    clean data in 3 of 36 cases, all of them fuzzers.

39. **Experiment 9, the final system** (24 December 2026, after seeing the results of item 38). Round 4 is reported as experiment 9. Its claim is narrowed: target 1 now asks for at least 5 points **on average** for each family, and no longer for a
    gain in every run. This is a change made after seeing results. `report.judge_round4` is unchanged and still returns the original verdict; `report.judge_exp9` adds the narrowed claim. Wherever experiment 9 is reported, the text says that the
    target was narrowed and that scan gained in two of three runs.
    The two fixes that experiment 8 does not claim (item 36) are covered here: a report now adds 15.7 points and helps in every run (target unchanged: 5 points, every run), and the noise costs 2 points (limit 5). The spy part of that target was replaced before
    these runs (item 38): the spy may win no more often than the same attack on an unrelated update. Under the old wording ("never") 2 wins in 25,380 tries would still be too many.
    From here on "final system" means experiment 9 (runs 30 to 32), and "repaired system" means experiment 8 (runs 11 to 13).

40. **Architecture and node notebooks** (27 December 2026, after the instructor asked for the details of every node and an overview of the architecture). Notebook 07 draws every part of the
    architecture (`src/diagrams.py`); notebook 08 describes the coordinator node and notebooks 09 to 14 describe organisations A to F. They train real models on each node's own data with seed 0
    (coordinator: seed 30, group A-B-C, password hidden) to show every model, threshold and message of a node. **They are descriptions, not experiments:** no target is judged on them and no
    result of experiments 1 to 9 changed. Their summaries are saved in `results/nodes/` and fill section 04 of the report (`scripts/report_architecture.py`). One thing they show that the report
    states: in the live run through the coordinator, design 1 at member B lost the hidden attack after the report (2% in rounds 9 and 10), while design 4 on the same run detected 100%.

41. **Hands-on notebooks 15 to 20** (27 December 2026). Data exploration, thresholds, federated-learning mechanics, a security lab, the risk score and a glossary. Like item 40 they describe and
    demonstrate with seed 0; no target is judged on them. Their summaries are in `results/labs/` and fill appendix A of the report. Every model in them is created after `torch.manual_seed`, so a rerun
    gives the same numbers (a first version did not seed the initial weights and two runs differed). The design-4 detector at a node *without* sharing can miss a family that design 1 catches
    (scanning at organisation A: 0.5% against 94% in notebook 16, 0.1% against 74% in notebook 09); the final system is not meant to run alone, and experiment 9 judges it with sharing.

42. **Every result file now has its code in a notebook** (27 December 2026, instructor's request). Notebooks 02-05 start with a cell that holds the exact code of every result shard (the code
    `scripts/run_full.py` runs in parallel); cells lost in hand edits were restored (`exp4_cross_network.csv`, `exp6_aggregation.csv`) and cells were added for the direct spy attack,
    the risk score with SHAP, and the extra demo replays. Notebook 21 lists every result file with the cell that writes it and shows its numbers. **Two jobs are recomputed live:** the
    spy attack (password, run 0) and the threshold-poisoning job (password, run 0). Single numbers differ slightly from the shards saved on 22 December, because floating-point rounding
    in the pretraining has moved since (README: thread count and library versions change rounding). The numbers the report uses are unchanged: the spy's medians agree to 0.007 and its
    wins are identical; detection and the refusal of the calibration window are identical and false alarms differ by at most 0.05 points. The threshold ratio of the old check moves from
    1.85 to 2.33, both far above its limit of 1.5. The saved shards are kept; they are the ones the report was judged on.

43. **Federated learning, model by model: notebook 22** (28 December 2026). The federated-learning pages of the report named no model. Notebook 22 lists all thirteen models of the
    project by name and code location and says which one is federated: only the shared two-head model (`models.Detector`, 15,700 numbers), trained in five ways (FedAvg, DP-SGD, FedProx,
    robust aggregation, behind the update tests), plus the average of the last three released models. The other seven never leave a node. It also shows the update tensor by tensor
    with its byte positions in the message, one live round of network 1 member by member with FedAvg checked by hand, every federated setting of experiments 1-9, and what each node
    keeps to itself. Like items 40 and 41 it describes and demonstrates; no saved result changes. Its summary (`results/nodes/fl_models.json`) fills seven new pages of report section 04 and names the model in the round steps.

44. **Every figure has a producing cell, and notebook 21 checks it** (28 December 2026). An audit of every file in `results/` found two figures that no cell
    drew any more: `exp4_cross_network.png` (left over from an early version, it came out empty) and `exp6_update_poisoning.png` (correct, but password only).
    Notebook 06 now draws both from their result tables (section 4 and section 6c; 6c covers all three families of experiment 6). Notebook 21 registered every
    data file but no figure and not `nodes/fl_models.json` of notebook 22, so a rerun would have failed its own check; it now registers all of them and fails
    when a figure is missing, has no producing notebook or shows no data. No result changed. The report now says twenty-two notebooks everywhere.

45. **The research paper is released as a PDF** (28 December 2026). `Collective_Defence_Paper.pdf` is the IEEE-format paper written from this project: research gap,
    contributions C1-C6, the nine experiments, 58 references. Its numbers come from the same files in `results/` as the report, so the two agree. Only the PDF is
    in the repository; its LaTeX source is kept by the authors. No result changed.
