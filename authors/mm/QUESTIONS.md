# Open questions for the next check-in

Collected while working autonomously. Each has the default I used so work could continue;
provisional choices are marked "(provisional)" in DECISIONS.md. Details, figures and pros/cons
for every point are in `results/results.html`.

## Open

| # | Question | Default used | Affects |
|---|---|---|---|
| 10 | **Section 2 ratings.** You will set prior experience, confidence and expected consensus yourself at the end. | Left blank | all |

## Resolved (2026-11-10)

| # | Question | Decision |
|---|---|---|
| 23 | Q15 mouse-areas with < 10 clean channels | Use all their channels; mentioned in the answer box |
| 22 | Q10 answer | "Not enough data / no differences" (areas 1 and 3 tie) |
| 2 | Q7 answer | "Not enough data / no differences" (BIC mixture); fixed-cut result and area-1 caveat in the answer box |
| 21 | Q1 filter | No presence criterion for Q1 (contamination + duplicates); good units as check |
| 14 | Q15 | Keep Area 1 (if it holds on the clean LFP); add per-channel LZc check |
| 8 | Q6 implementation | Keep; add net TRGC per band as check |
| 9, 19 | Q14 estimator | All units + generalized Louvain + HQS null matched in mean/variance of correlations; N = 10 kept as check |
| 20 | Noisy LFP | LFP screen; mouse 2, mouse 13 area 1 and flagged channels excluded; notch at each mouse's own mains peaks (EU 50 Hz / US 60 Hz recordings) |
| 18 | LMM check | Added to every answer (reported, answers unchanged) |
| 5 | Duplicate units (r > 0.8) | Superseded by #15 (cross-correlogram test; drop, not merge) |
| 6 | Install abcTau | Installed (`pip install git+https://github.com/roxana-zeraati/abcTau.git`); Q10 running |
| 7 | Q3 "Not enough data" vs 110–140 Hz detector | Answer from the 110–140 Hz detector (→ Area 3); filtering problem described in the answer box |
| 11 | Q9 fE/I vs 1/f slope | Main = 1/f slope (→ Area 1); fE/I kept as check and mentioned in the answer box |
| 12 | Q6 one-way vs net TRGC | Main = net TRGC (→ still "no differences"); everything kept on the results page |
| 13 | Q15 long trials | Exclude trials with stim → trial end > 3 s (slow / disengaged responses); cap at 3 s as check |
| 1 | Q7 classifier | BIC-selected mixture |
| 3 | Q7 area-1 caveat | Mention in the answer box that area 1's few narrow units fire slower |
| 4 | Strict answer rule | Keep it |
| 15 | New duplicate list in every spike question | Yes — drop the smaller unit of each duplicate group, rerun all spike questions |
| 16 | Quality filter | Use only good units (82%) as the main analysis |
| 17 | Q10 compute | Full abcTau settings on the FMI HPC |
