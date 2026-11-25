"""Shared question text for the paper and the editable questionnaire."""
import numpy as np
TITLES=[
'Which area fires least?',
'Where is broadband field power highest?',
'Where are ripple candidates most frequent?',
'Which local spike trains covary most?',
'Which pair shares the strongest lagged field rhythm?',
'Which direction best predicts future spiking?',
'Where are narrow-spiking units most frequent?',
'Where do spikes lock most strongly to theta?',
'Which area has the strongest relative excitation?',
'Where does baseline spike-count memory decay fastest?',
'Which area carries most information about A?',
'When is C easiest to decode?',
'Which stimulus-period population spans most dimensions?',
'Which area splits least into spike-count communities?',
'Where is field-signal complexity highest during the trial?']
METHODS=[
'Divide each released unit’s spike count by the full LFP recording duration. Average the unit rates within each area and give every mouse equal weight.',
'At the quarter, middle and three-quarter channel ranks, integrate the 1–100 Hz Welch spectrum in linear power. Use 2 s Hann windows with 50% overlap over the full recording, then average the three sites.',
'At the middle site, detect 120–200 Hz bursts lasting 20–120 ms with at least five polarity changes. Require a peak above five robust SD, a 2–30 Hz sharp deflection within 30 ms and ripple-band support at a flanking site within 10 ms.',
'Bin spikes at 100 ms and subtract each unit’s mean within successive 5 s blocks. Compute the absolute Pearson correlation for each local unit pair and average the upper triangle within mouse.',
'Use the middle site in each area. Estimate cross-spectra in 2 s windows and average the absolute imaginary component of coherency over 4–30 Hz. This weights reproducible phase lags and suppresses instantaneous shared voltage.',
'Pool spikes within each area in 20 ms bins. In five contiguous test blocks, compare the target’s squared prediction error with and without the source’s five history bins, keeping the third area and target histories in both models. Positive log error ratios favor the source.',
'Measure the interval from the negative trough to the largest following peak within 1.5 ms on each baseline-centered, best-channel waveform at 30 kHz. Use widths up to 0.35 ms as a proxy for fast-spiking interneurons and divide by the count of classifiable units.',
'Filter each selected site at 4–10 Hz and sample Hilbert phase at the nearest spike time. For units with at least 50 spikes beyond the 1 s edge guards, calculate pairwise phase consistency (PPC), then average across units and sites.',
'As an extracellular proxy, sum the firing rates of broad and narrow units separately and take the log₂ ratio after adding 1 Hz to each population sum. Compare with the 30–70 Hz log spectral slope, omitting bins within 2 Hz of 50 and 60 Hz.',
'Use the last full second of the inter-trial interval. In 50 ms bins, remove each neuron’s across-trial mean at each bin and average variance-normalized autocovariances across neurons. Fit an exponential plus an offset from the largest of the first three lags through 750 ms.',
'For each area, concatenate the three within-trial log(1 + rate) vectors and predict A by ridge logistic regression. Average 16 yield-matched ensembles. Score the held-out log probability gain over the training class prior in bits per trial.',
'Use all recorded units in each mouse. Decode C separately from log(1 + rate) in each of three epochs using equal-prior shrinkage linear discriminant analysis. Score held-out recall equally across the labels present in that mouse.',
'Bin at 100 ms within each stimulus-to-outcome interval, discarding partial bins. Standardize each neuron, then compute the participation ratio, (sum of eigenvalues)² / sum of squared eigenvalues. Average 16 yield-matched draws per area.',
'Build a weighted graph from positive whole-recording 100 ms spike-count correlations, omitting self-edges. Maximize Newman–Girvan modularity with Louvain at resolution 1. Average 16 matched-size draws, with one seeded optimization per draw.',
'Within stimulus-to-trial-end windows, count the rank ordering of five LFP samples spaced 4 ms apart. Exclude ties and boundary-crossing patterns, pool the pattern counts within each site, and divide their entropy by log₂(120) before averaging sites.']
NOTE='Regional intervals are mouse-bootstrap 95% intervals. The choice uses paired differences, with three comparisons per question.'
def fmt(x,q):
    if x is None or not np.isfinite(x):return 'n/a'
    if q==2:return f'{x:,.0f}' if x>=100 else f'{x:.1f}'
    digits={1:2,3:2,4:3,5:3,6:2,7:1,8:2,9:2,10:0,11:3,12:1,13:2,14:3,15:3}[q]
    return f'{x:.{digits}f}'

def assemble(questions,docs):
    def diagnostic(k):return np.array([d['diagnostics'][k] for d in docs],float)
    def triplet(k,digits,scale=1):
        return ' / '.join(f'{x:.{digits}f}' for x in np.nanmean(diagnostic(k)*scale,axis=0))
    result=[]
    for row in questions:
        q=row['q'];c=row['choice'];labels=row['labels']
        winner=labels[row['lead']]
        contrasts=[x for x in row['contrasts'] if x['n']]
        close=min(contrasts,key=lambda p:p['gap']) if contrasts else None
        close_label=labels[close['other']] if close else ''
        evidence=(f'{winner} leads {close_label} in {close["wins"]} of {close["n"]} paired mice.' if close else '')
        readings={
        1:'A unit contributes once even in a low-yield area. '+evidence,
        2:'Power retains the voltage calibration of the supplied reference. '+evidence,
        3:'Removing the sharp-wave and flanking-site requirements gives '+triplet('relaxed_ripples',1)+' bursts/min in Areas 1–3. A candidate in an anonymous area still needs laminar or anatomical confirmation.',
        4:'Leaving slow drift in the counts gives mean |r| of '+triplet('raw_abs_r',3)+' in Areas 1–3. Taking the absolute value gives positive and negative correlations equal weight.',
        5:'Ordinary magnitude-squared coherence gives '+triplet('imag_control_msc',3)+' for pairs 1–2, 1–3 and 2–3. Shared input and referencing can contribute to this second measure.',
        6:'Matching unit yield gives '+triplet('yield_matched_flow',2,1000)+' in the listed arrow order. Reversing time gives '+triplet('time_reversed',2,1000)+'. Common task drive can also improve a forecast.',
        7:'At a 0.45 ms cutoff, the fractions become '+triplet('narrow_045',1)+'%. Waveform width supports a putative class assignment. Transmitter identity requires independent evidence.',
        8:'PPC subtracts the finite-spike-count bias of squared phase concentration. '+evidence,
        9:'Broad and narrow classes use a trough-to-peak cutoff of 0.35 ms. The spectral slopes are '+triplet('q9_psd_slope',2)+' in Areas 1–3, with Area 1 flattest. Area 1 has no classified narrow-spiking units in '+str(sum(d['q']['7'][0]==0 for d in docs))+' of 18 mice, making those ratios depend on the added 1 Hz.',
        10:'Keep interior fits with R² of at least 0.5. The number of usable mice differs by area ('+' / '.join(map(str,row['n']))+'). Slow state changes can occupy much of a one-second baseline.',
        11:'Adding the neural features to the three epoch durations changes held-out information by '+triplet('added_A_over_duration',3)+' bits/trial. Label shifts give '+triplet('shift_A',3)+'. These scores measure decodable information under this readout.',
        12:'Restricting all mice to their two common labels gives '+triplet('common_C',1)+'% across epochs. With equal within-trial exposure, accuracy is '+triplet('matched_C',1)+'%.',
        13:'Each mouse supplies the same ensemble size for all three regions. A larger ratio means that variance spreads across more independent axes of the sampled population.',
        14:'A small value means the best partition adds little within-community weight above the graph’s strength-based expectation. '+evidence,
        15:'With samples spaced 16 ms apart, the entropies become '+triplet('slow_entropy',3)+'. The measure describes the temporal ordering of field voltage and is sensitive to bandwidth and noise.'}
        meta=NOTE if q not in (6,9,10,11,12,13,14) else {
            6:'Units are 1,000 times the natural-log error ratio. The choice compares the three offered directions.',
            9:'Select Area 1 as the best-supported inference of relative excitation from these extracellular proxies. Each of 18 mice contributes equally. Regional 95% intervals and paired 98.33% intervals use 20,000 mouse-bootstrap resamples. The synaptic E/I interpretation remains sensitive to cell sampling and waveform-based classification.',
            10:'Fit bounds were 10 to 1,500 ms. Failed and boundary fits were excluded. Paired comparisons require at least nine mice.',
            11:'Use five contiguous folds with a two-trial guard, train-only scaling clipped at ±5, L2 penalty 4, and 2% training-prior probability mixing.',
            12:'Use five contiguous folds with a two-trial guard, training-only scaling clipped at ±5 and 20% identity covariance shrinkage.',
            13:'Match unit count to the smallest recorded area in each mouse, capped at 12. Intervals resample mice.',
            14:'Match unit count to the smallest area in each mouse, capped at 12. Intervals resample mice.'}[q]
        reading=readings[q]
        if q==3:
            reading='Requiring a coincident local population burst gives '+triplet('ripple_with_spike_burst',1)+' events/min in Areas 1–3. The stricter counts change the regional ordering. An anatomical or laminar landmark would help distinguish a hippocampal event from a local high-frequency transient.'
        if q==12:
            reading+=' Matching exposure changes which epoch has the largest mean.' if np.argmax(diagnostic('matched_C').mean(0))!=row['lead'] else ' The peak epoch survives matching exposure.'
        gap=''
        if close and close['ci'][0] is not None:
            # Signed so that a positive gap always favors the nominal leader.
            if q==9:
                gap=(f'{winner} exceeds {close_label} by {fmt(close["gap"],q)} '
                     f'(paired interval {fmt(close["ci"][0],q)} to {fmt(close["ci"][1],q)}).')
                meta+=' '+gap
            else:
                gap=(f'{winner} versus {close_label}: {fmt(close["gap"],q)} '
                     f'[{fmt(close["ci"][0],q)}, {fmt(close["ci"][1],q)}], n = {close["n"]}.')
                meta+=' Closest paired margin: '+gap
        result.append(dict(title=TITLES[q-1],method=METHODS[q-1],reading=reading,form_note=meta,gap=gap))
    return result
