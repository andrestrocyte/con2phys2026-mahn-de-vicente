# Q04 figure checks

- Inspected both PNG exports. The nine matrices share a single blue–red scale and show unit and pair counts. The two centering methods use opposite triangles with a grey diagonal. Axis labels, mouse labels, scale, and point symbols are legible.
- Checked 5,349 unique neuron pairs across the nine example panels. Their mean absolute correlations reproduce both stored mouse-level estimators within 0.000001. The display saturates at ±0.4 for 1.8% of pairs under each method. The CSV preserves the full signed values.
- Checked the 54 mouse–area rows for completeness and uniqueness. All 18 weights sum to one in each area. The 5-second values and equal-mouse means agree with the original Q04 summary. Both centering methods use 20,000 mouse-bootstrap draws for the mean-row intervals.
