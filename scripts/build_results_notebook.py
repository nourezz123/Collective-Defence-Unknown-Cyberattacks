"""Writes notebooks/06_results_and_plots.ipynb. It only READS the files in results/ (no training), so it runs in seconds.
Figures are also saved to results/figures/ for the report and slides."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("""# 06 · Results and plots

All results of the final run in one place. Nothing is trained here: every number is read from `results/`.
Run notebooks 01-05 first.""")
code("""import sys, pathlib, warnings
warnings.filterwarnings('ignore')
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == 'notebooks' else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display
import config as C
from src import report as R
from src.experiments import summarise_G
FIG = C.RES / 'figures'; FIG.mkdir(exist_ok=True)
load = lambda n: pd.read_csv(C.RES / n)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .25})
pd.set_option('display.max_colwidth', 200)
def save(name):
    plt.tight_layout(); plt.savefig(FIG / f'{name}.png', dpi=200, bbox_inches='tight'); plt.show()""")

md("## Summary of the experiments\nThe success levels are those of the updated proposal; rows that are partially met or not proven are findings and belong in the report.")
code("""sc = load('scorecard.csv')
words = {'MET': 'Met', 'PARTLY': 'Partially met', 'MISSED': 'Not proven'}
colour = {'Met': 'background-color:#1f6f43;color:white', 'Partially met': 'background-color:#8a6d1d;color:white', 'Not proven': 'background-color:#5b6270;color:white'}
t = sc.assign(status='Done', target=sc.result.map(words)).drop(columns='result')
display(t.style.applymap(lambda v: colour.get(v, ''), subset=['target']).hide(axis='index'))""")

md("## 1 · Detector on known attacks")
code("""e1 = load('exp1_summary.csv')
t = e1.groupby(['org', 'model']).macro_f1.mean().unstack()
ax = t.plot.bar(figsize=(9, 3.6), rot=0); ax.set(ylabel='macro-F1', xlabel='organisation', title='Known attacks: macro-F1 per organisation'); ax.legend(fontsize=8, loc='lower right')
save('exp1_macro_f1')
display(e1.groupby(['org', 'model'])[['macro_f1', 'false_alarm']].mean().round(3).unstack())""")

md("## 2 · Unseen attacks: what host behaviour adds")
code("""e2 = load('exp2_unseen.csv')
t = e2.groupby(['hidden', 'variant']).rate.mean().unstack() * 100
ax = t.plot.bar(figsize=(9, 3.6), rot=0); ax.set(ylabel='% of unseen attack flows detected', xlabel='hidden family', title='Detection of a never-seen family at 1% false alarms')
save('exp2_unseen')
display(t.round(1))""")

md("## 3 · Immunity (core)\n`G net` = gain of the other members, minus the gain of the same extra training rounds without the victim's flows.")
code("""e3 = load('exp3_immunity.csv')
ins = summarise_G(e3, 'inside')
fig, ax = plt.subplots(figsize=(9, 4.2))
for h, g in ins.groupby('hidden'):
    ax.errorbar(g.hit_n, g.G_net, yerr=g.ci95, marker='o', capsize=3, lw=2.6 if h == 'password' else 1.2, label=h)
ax.axhline(20, ls='--', c='grey'); ax.axhline(0, c='black', lw=.8); ax.set_xscale('log')
ax.set(xlabel='attack flows sent by the first victim', ylabel='G net (points)', title='Immunity gain inside the network (dashed: success level)'); ax.legend(ncol=3, fontsize=8)
save('exp3_immunity')
display(ins.round(1))""")
code("""# password attacks: each member before and after, so the gain is visible organisation by organisation
p = e3[(e3.hidden == 'password') & (e3.hit_n == 1000)]
t = p[~p.is_victim].groupby('org')[['rate_before', 'rate_control', 'rate_after']].mean() * 100
t.columns = ['before', 'control (no victim flows)', 'after the update']
ax = t.plot.bar(figsize=(7, 3.4), rot=0); ax.set(ylabel='% of password attack flows detected', xlabel='organisation that was NOT hit', title='Password attacks: members that never saw the attack')
save('exp3_password_members')
display(t.round(1))""")

md("## 4 · Who should share with whom?\nThree ways to protect the members of the victim's network, with the same training effort: each **alone**, sharing across **all six** organisations, or sharing only inside the **same network**. The hidden attack is in nobody's training data, and the victim itself is left out. Runs 0 and 1 suggested this idea, so the target is judged on **runs 2, 3 and 4 only** (`DECISIONS.md`, item 32).")
code("""e4 = load('exp4_sharing_groups.csv')
j = R.judge_exp4(e4)
a = 'after the report'; t = j['families'][['alone', f'all six, {a}', f'same network, {a}']]; t.columns = ['alone', 'all six', 'same network']
fig, (ax, b) = plt.subplots(1, 2, figsize=(12, 3.8), width_ratios=[2.2, 1])
t.plot.bar(ax=ax, rot=0, color=['#9a9a9a', '#e8a33d', '#1f6fb4'], width=.78); ax.set(ylabel='% of the hidden attack detected', xlabel='hidden family', title='Members that were not hit, mean of 5 runs'); ax.legend(ncol=3, fontsize=8, loc='upper left'); ax.set_ylim(0, 115)
g = j['gain']; b.bar([str(s) for s in g.index], g, color=['#b9cfe2' if s < 2 else '#1f6fb4' for s in g.index]); b.axhline(10, ls='--', c='grey'); b.axhline(0, c='black', lw=.8)
b.set(ylabel='points', xlabel='run (pale: the two that suggested the idea)', title='Same network minus alone (dashed: target)')
save('exp4_sharing_groups')
display(j['overall'].assign(false_alarm=lambda x: x.false_alarm.round(2), known_f1=lambda x: x.known_f1.round(3), detected=lambda x: x.detected.round(1)).rename(columns={'detected': 'hidden attack detected (%)', 'false_alarm': 'false alarms (%)', 'known_f1': 'macro-F1, known attacks'}))
print(f"new runs: gain {j['new_gain']:.1f} points, lowest run {j['new_min']:.1f}, false alarms {j['new_fa']:.2f}% -> target {'met' if j['met'] else 'not met'}")
print(f"all {len(g)} runs: gain {g.mean():.1f} +/- {j['ci']:.1f} points (95% interval); same network is better in {j['better']} of {j['cases']} cases")""")

md("## 5 · Privacy: leakage and its cost")
md('The direct attack reads flows out of one shared gradient step. Where the solid line is below the dashed one, the spy beats guessing.')
code("""d = load('exp5_direct_attack.csv')
order = ['no privacy', 'eps=8', 'eps=3', 'eps=1']
fig, ax = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
for a, p in zip(ax, order):
    g = d[d.privacy == p]; x = range(len(g))
    a.plot(x, g.err, marker='o', label='spy'); a.plot(x, g.guess, marker='s', ls='--', c='grey', label='best of as many guesses')
    a.set_xticks(list(x)); a.set_xticklabels(g.flows); a.set_title(p); a.set_xlabel('flows in the update')
ax[0].set_ylabel('error of the rebuilt flow'); ax[0].legend(fontsize=8); plt.tight_layout()
save('exp5_direct_attack')
util = load('exp5_utility.csv')
fig, b = plt.subplots(figsize=(6.5, 3.4))
u = util[util.scope == 'inside'].groupby(['privacy', 'hidden']).G_net.mean().unstack().reindex(order)
u.plot.bar(ax=b, rot=0); b.axhline(0, c='black', lw=.8); b.set(title='Immunity gain under privacy noise', ylabel='G net (points)', xlabel='')
save('exp5_privacy')
display(u.round(1))""")

md("## 6 · Tampering\n### 6a · Poisoned calibration data, and the checked-window defence")
code("""thr = load('exp6_threshold.csv')
fams = sorted(thr.hidden.unique())
fig, axes = plt.subplots(1, len(fams), figsize=(4 * len(fams), 3.4), sharey=True)
for ax, h in zip(np.atleast_1d(axes), fams):
    (thr[thr.hidden == h].groupby(['poison_share', 'defence']).detection.mean().unstack() * 100).plot(ax=ax, marker='o')
    ax.set(title=h, xlabel='share of calibration data poisoned'); ax.legend(fontsize=8)
np.atleast_1d(axes)[0].set_ylabel('% of hidden attack detected')
save('exp6_calibration_poisoning')
display(thr.groupby(['hidden', 'poison_share', 'defence'])[['detection', 'false_alarm']].mean().round(3).unstack())""")
md("### 6b · Signed updates")
code("""display(load('signature_tests.csv'))""")

md("## 7 · Every defence together")
code("""s7 = load('exp7_summary_all.csv')
t = s7.groupby(['privacy', 'attacker', 'aggregation'])[['G_net', 'false_alarm', 'known_f1', 'minutes']].mean()
display(t.round(3))
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
lab = [' | '.join(i) for i in t.index]
a.barh(lab, t.G_net); a.axvline(0, c='black', lw=.8); a.set_title('Immunity gain G net (points)')
b.barh(lab, t.minutes); b.set_title('Training time (minutes)'); b.set_yticklabels([])
save('exp7_all_defences')""")

md("## Risk score")
code("""rs = load('risk_samples.csv')
order = [f for f in ['benign', 'password', 'dos', 'other'] if f in set(rs.truth)]
plt.figure(figsize=(7, 3.4)); plt.boxplot([rs[rs.truth == f].risk for f in order], labels=order)
plt.ylabel('risk score (0-100)'); plt.title('Organisation A; password was hidden during initial training')
save('risk_score')
display(pd.crosstab(rs.truth, rs.verdict))""")

md('## 8 · Can the weak points be fixed?\nExperiments 1-7 showed seven weak points. We tested one fix for each, against a target that was written down before the runs that judge it (`DECISIONS.md`, items 33 to 35). **Experiment 8 claims the five fixes that met their target.** The other two missed theirs and are listed below the table; the claim was narrowed after seeing this result (item 36). All fixes are in `src/improve.py`; experiments 1-7 are unchanged. The final system is judged on **runs 11, 12 and 13 only**, which chose nothing. The test flows are the same as before, so this shows that the fixes are stable, not that they hold on new data.')
code('res, leak, known = R.collect_exp8(\'last\'); j = R.judge_exp8(res, leak, known); assert j[\'complete\']\npd.set_option(\'display.max_colwidth\', 400)\ndisplay(j[\'table\'].style.set_properties(**{\'text-align\': \'left\', \'vertical-align\': \'top\'}).hide(axis=\'index\'))\nprint(f"final system: {(j[\'table\'].result == \'MET\').sum()} of 5 claimed fixes met their target; false alarms {j[\'false_alarm\']:.2f}%")\nprint("Tried, target missed, not claimed:")\ndisplay(j[\'tried\'].style.set_properties(**{\'text-align\': \'left\', \'vertical-align\': \'top\'}).hide(axis=\'index\'))\n')
code("fig, (a, b) = plt.subplots(1, 2, figsize=(13, 3.9), width_ratios=[2, 1])\nj['families'][['alone', 'shared, before', 'shared, fixed', 'everything on']].plot.bar(ax=a, rot=0, width=.82, color=['#9a9a9a', '#b9cfe2', '#1f6fb4', '#101114'])\na.set(ylabel='% of the hidden attack detected', xlabel='hidden family', title='Members that were not hit, inside one network'); a.set_ylim(0, 118); a.legend(ncol=4, fontsize=8, loc='upper left')\nj['attacks'].plot.bar(ax=b, rot=0, width=.8, color=['#d0202e', '#1f6fb4', '#9a9a9a']); b.set(ylabel='% detected', xlabel='what the bad member sends', title='One bad member of three'); b.set_ylim(0, 118); b.legend(fontsize=8, loc='upper left')\nsave('exp8_fixes'); display(j['families'].round(0))")
code('f = R.judge_final(res, known)\nprint(f"Experiment 1, final detector: {f[\'close\']} of 6 organisations within 3 points of XGBoost (first detector: 4 of 6). Largest gap {f[\'gap\'].max():.1f} points.")\nprint(f"Experiment 3, whole benefit of joining: {f[\'shared\']:.0f}% shared, {f[\'alone\']:.0f}% alone, {f[\'joining\'].mean():+.1f} points; per run {f[\'joining\'].round(1).to_dict()}")\nprint("Old target of experiment 3, a report alone adds 20+ points: 1 of 6 attack families (password guessing).")')
code('for name, k in ((\'Round 1, runs 5-7\', \'fix\'), (\'Round 2, runs 8-10\', \'fin\')):\n    q = R.judge_exp8(*R.collect_exp8(k)); met = lambda t: (t.result == \'MET\').sum(); print(f"{name}, earlier settings: {met(q[\'table\'])} of the 5 claimed fixes met their target, {met(q[\'table\']) + met(q[\'tried\'])} of all 7")\n    display(pd.concat([q[\'table\'], q[\'tried\']], ignore_index=True)[[\'weak point\', \'after the fix\', \'result\']].style.set_properties(**{\'text-align\': \'left\'}).hide(axis=\'index\'))')

md("""## Scope and limitations
* In experiment 3, immunity is clear for **password** attacks only; the other five families show a small gain or none.
* Not claimed: transfer across networks (tested twice, no reliable gain), and protection from a member that turns bad after the first rounds or from more than one bad member.
* The spy result is for one gradient step. Members really send the result of many steps on batches of 512 flows, and the direct attack was not tested on that.
* Same-network sharing (experiment 4) has a price: members name known attacks less well than alone, and port scanning gets worse. The final system of experiment 8 fixes both on average.
* Fuzzers do not improve with any fix, and a report does not help reliably: +4 points on average over nine runs, mostly against port scanning.
* The fixes mainly help naming, privacy noise and malicious members. In the last round average detection was the same before and after them (81%).
* Reported flows are repeated in training, so the privacy guarantee per record is weaker for those flows.
* The calibration check (experiment 6) is not exact. It also rejected clean data in 5 of 9 cases, which for denial of service raised false alarms from 1.4% to 2.5%. In 4 of the 9 cases there was almost no detection to protect. For port scanning it missed poison below 2%.
* Training uses exact label counts for the class weights. The privacy accounting does not include them.
* 3 runs per experiment, 5 for experiment 4, 3 + 3 + 3 for experiment 8. No raw-versus-cleaned comparison. Optional extensions not implemented.""")

nb = nbf.v4.new_notebook(); nb.cells = cells
out = ROOT / "notebooks" / "06_results_and_plots.ipynb"
nbf.write(nb, out)
print("written", out.name)
