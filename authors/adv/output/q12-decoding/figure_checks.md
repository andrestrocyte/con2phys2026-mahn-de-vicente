# Q12 visual and analytical verification

- Inspected the six PNG figure layouts: readable text, shared scales where comparable, all mice retained in cohort plots, no observed clipping or occlusion. Inspected the revised four-panel exposure figure and the revised confusion colorbar. Figures use Helvetica Neue and black text, with inverse white labels on dark matrix cells for legibility.
- The example spike raster is a real mouse-1 trial selected by proximity to median segment durations, without selecting for prediction success. All 88 released units are shown. One trial illustrates feature construction; cohort claims use all 18 mice.
- The primary heatmap and all plotted controls reproduce the original 270 mouse estimates. All 378 estimates, including the two exploratory conditions, were independently recalculated from saved held-out labels and predictions with zero numerical difference.
- Verified 400,866 held-out test instances across 702 mouse/condition/epoch/repetition groups. These are repeated analyses of the same trials, not independent biological observations. Confusion counts, class support, fold membership and two-retained-trial guards were independently checked.
- The fixed 200 ms and full-window subset analyses use identical trials, labels and fold boundaries in every mouse. They retain 9,840 of 10,361 complete trials (94.97%). Their contrasting rankings do not follow from trial selection alone; they change duration and time within each segment together.
- Original within-trial matching remains inconclusive for during versus after. The exploratory fixed 200 ms result favors after; its intervals correct three segment comparisons within that condition, without claiming correction over all exploratory model variants.
- Each PDF has one page; SVG labels remain editable text. Input, plotting source, table and figure hashes agree with their manifests.
- The local HTML was tested in an offline browser at 1100×1000 and 375×1000. All 378 selector combinations display the correct scores and number of classes. Mouse 17's singleton class and its zero recall are visible. All six figure images decode. No JavaScript errors, external requests or horizontal page overflow occurred. The desktop screenshot was visually inspected.

Machine-readable results: `verification.json` and `browser_checks.json`.
Browser screenshots: `../playwright/q12/desktop.png`, `../playwright/q12/mobile.png`, and `../playwright/q12/confusion-inspector.png`.
