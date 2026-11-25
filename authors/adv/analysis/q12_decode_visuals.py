"""Reconstruct Q12 from spikes; save held-out predictions and visualize controls.

The primary decoder and all five original conditions remain unchanged. A
constant 200 ms prefix analysis is a separately labeled exploratory check,
paired with full-epoch decoding on the identical eligible trial subset.
"""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from ripple_plot_style import cns_rcparams,CNSPLOTS_COMMIT
from spikes import split_folds,decode
from summarize import interval

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/q12-decoding'
EPOCHS=['Before stimulus','Stimulus to outcome','After outcome']
SHORT=['Before','During','After']
COLORS=['#3C5488','#007563','#B54129']
CONDITIONS=['full_epoch','matched_within_trial','duration_only','shifted_labels','common_labels',
            'full_200ms_subset','fixed_200ms']
CONDITION_LABELS={'full_epoch':'Full epochs','matched_within_trial':'Within-trial matched',
 'duration_only':'Duration only','shifted_labels':'Shifted labels','common_labels':'Common C codes',
 'full_200ms_subset':'Full, same eligible trials','fixed_200ms':'Fixed 200 ms prefixes'}


def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()


def native(x):
 if isinstance(x,dict):return {k:native(v) for k,v in x.items()}
 if isinstance(x,(list,tuple,np.ndarray)):return [native(v) for v in list(x)]
 if isinstance(x,np.integer):return int(x)
 if isinstance(x,np.bool_):return bool(x)
 if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
 return x


def table(stem,rows):
 p=OUT/f'{stem}.csv'
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 return p


def fit_predict(x,y):
 """Same equal-prior, 20%-identity LDA as spikes.decode, exposing test predictions."""
 labels,codes=np.unique(y,return_inverse=True);k=len(labels)
 assert k>=2
 prediction=np.full(len(y),-1,int);fold_id=np.full(len(y),-1,int)
 standardized=np.full_like(x,np.nan,dtype=float)
 folds=[]
 for fold,(train,test) in enumerate(split_folds(len(y))):
  assert len(np.intersect1d(train,test))==0
  assert np.min(abs(train[:,None]-test[None,:]))>=3
  counts=np.bincount(codes[train],minlength=k)
  mean,sd=x[train].mean(0),x[train].std(0)
  z=np.clip((x-mean)/np.where(sd>1e-8,sd,1),-5,5)
  present=np.flatnonzero(counts)
  centroids=np.stack([z[train][codes[train]==c].mean(0) for c in present])
  residual=z[train]-centroids[np.searchsorted(present,codes[train])]
  covariance=residual.T@residual/max(1,len(train)-k)
  covariance=.8*covariance+.2*np.eye(covariance.shape[0])
  coefficients=np.linalg.solve(covariance,centroids.T)
  score=z[test]@coefficients-.5*np.einsum('ij,ji->i',centroids,coefficients)
  prediction[test]=present[score.argmax(1)]
  fold_id[test]=fold;standardized[test]=z[test]
  for c,label in enumerate(labels):
   folds.append(dict(fold=fold,label=int(label),train_trials=int(counts[c]),
     test_trials=int(np.sum(codes[test]==c)),train_total=len(train),test_total=len(test)))
 assert np.all(prediction>=0) and np.all(fold_id>=0)
 cm=np.zeros((k,k),int);np.add.at(cm,(codes,prediction),1)
 recall=np.diag(cm)/cm.sum(1)
 balanced=100*recall.mean();raw=100*np.mean(codes==prediction)
 return dict(labels=labels,true=y,predicted=labels[prediction],fold=fold_id,confusion=cm,
             balanced=balanced,raw=raw,fold_support=folds,z=standardized)


def load_and_decode():
 scores=[];checks=[];predictions=[];confusions=[];support=[];trial_rows=[];sources={};store={}
 for mouse in range(1,19):
  path=ROOT/'source/derived_inputs'/f'm{mouse:02d}.npz'
  with np.load(path) as f:u=dict(f)
  duration=u['n_samples'].item()/500
  trains=np.split(u['spike_times'],u['spike_times_index'][:-1]);trains=[s[(s>=0)&(s<duration)] for s in trains]
  # Independent trial CSV check before forming neural features.
  with (ROOT/'source/trials'/f'm{mouse:02d}.csv').open(encoding='utf-8-sig') as f:csv_trials=list(csv.DictReader(f))
  for key,column in [('start_time','trial_start'),('stim_start','stim_start'),('outcome','outcome'),('stop_time','trial_end'),('variable_C','variable_C')]:
   external=np.array([float(row[column]) if row[column].strip() else np.nan for row in csv_trials])
   np.testing.assert_allclose(u[key],external,rtol=0,atol=1e-6,equal_nan=True)
  all_times=np.column_stack([u[key] for key in ['start_time','stim_start','outcome','stop_time']])
  valid=np.isfinite(all_times).all(1)&(np.diff(all_times,axis=1)>.00001).all(1)&(all_times[:,0]>=0)&(all_times[:,-1]<=duration)
  original_indices=np.flatnonzero(valid);times=all_times[valid];labels=u['variable_C'][valid].astype(int)
  durations=np.diff(times,axis=1)
  counts=np.stack([np.diff(np.searchsorted(s,times),axis=1) for s in trains],axis=-1)
  features=np.log1p(counts/durations[:,:,None])
  exposure=np.minimum(.5,durations.min(1))
  matched_counts=np.stack([np.searchsorted(s,times[:,:3]+exposure[:,None])-np.searchsorted(s,times[:,:3]) for s in trains],axis=-1)
  matched=np.log1p(matched_counts/exposure[:,None,None])
  common=np.isin(labels,[0,2]);eligible=np.all(durations>=.2,axis=1)
  fixed_counts=np.stack([np.searchsorted(s,times[eligible,:3]+.2)-np.searchsorted(s,times[eligible,:3]) for s in trains],axis=-1)
  fixed=np.log1p(fixed_counts/.2)
  saved=json.loads((ROOT/'results'/f'm{mouse:02d}.json').read_text())
  np.testing.assert_equal(np.unique(labels,return_counts=True)[1],saved['meta']['C_counts'])
  assert len(times)==saved['meta']['complete_trials']
  conditions={
   'full_epoch':(features,labels,original_indices,saved['q']['12']),
   'matched_within_trial':(matched,labels,original_indices,saved['diagnostics']['matched_C']),
   'duration_only':(np.log(durations)[:,:,None],labels,original_indices,saved['diagnostics']['duration_C']),
   'common_labels':(features[common],labels[common],original_indices[common],saved['diagnostics']['common_C']),
   'full_200ms_subset':(features[eligible],labels[eligible],original_indices[eligible],None),
   'fixed_200ms':(fixed,labels[eligible],original_indices[eligible],None),
  }
  decoded={};cache={}
  for condition,(x,y,indices,reference) in conditions.items():
   decoded[condition]=[]
   for epoch in range(3):
    result=fit_predict(x[:,epoch],y);decoded[condition].append(result)
    if reference is not None:
     np.testing.assert_allclose(result['balanced'],reference[epoch],rtol=0,atol=1e-10)
     checks.append(dict(mouse=mouse,condition=condition,epoch=epoch,reconstructed=result['balanced'],saved=reference[epoch],absolute_difference=abs(result['balanced']-reference[epoch])))
    else:
     np.testing.assert_allclose(result['balanced'],decode(x[:,epoch],y,'acc'),rtol=0,atol=1e-10)
    record_result(mouse,condition,epoch,result,indices,scores,predictions,confusions,support)
   cache[condition+'_trial_indices']=indices;cache[condition+'_true_C']=y
   cache[condition+'_predicted_C']=np.column_stack([r['predicted'] for r in decoded[condition]])
  decoded['shifted_labels']=[]
  shift_amounts=np.linspace(.15*len(labels),.85*len(labels),7).astype(int)
  for epoch in range(3):
   results=[]
   for repeat,shift in enumerate(shift_amounts):
    result=fit_predict(features[:,epoch],np.roll(labels,int(shift)));results.append(result)
    record_predictions(mouse,'shifted_labels',epoch,result,original_indices,predictions,support,repeat,shift)
   aggregate=dict(labels=results[0]['labels'],confusion=sum(r['confusion'] for r in results),
      balanced=float(np.mean([r['balanced'] for r in results])),raw=float(np.mean([r['raw'] for r in results])))
   np.testing.assert_allclose(aggregate['balanced'],saved['diagnostics']['shift_C'][epoch],rtol=0,atol=1e-10)
   checks.append(dict(mouse=mouse,condition='shifted_labels',epoch=epoch,reconstructed=aggregate['balanced'],saved=saved['diagnostics']['shift_C'][epoch],absolute_difference=abs(aggregate['balanced']-saved['diagnostics']['shift_C'][epoch])))
   record_summary(mouse,'shifted_labels',epoch,aggregate,len(labels),scores,confusions,repeats=7)
   decoded['shifted_labels'].append(aggregate)
  for j,(index,t,y,d,exp,ok) in enumerate(zip(original_indices,times,labels,durations,exposure,eligible)):
   trial_rows.append(dict(mouse=mouse,original_trial_index=int(index),retained_trial_index=j,C=int(y),
     trial_start=t[0],stim_start=t[1],outcome=t[2],trial_end=t[3],
     before_s=d[0],during_s=d[1],after_s=d[2],within_trial_prefix_s=exp,fixed_200ms_eligible=bool(ok)))
  np.savez_compressed(OUT/f'm{mouse:02d}_decoding.npz',times=times,durations=durations,original_indices=original_indices,
     true_C=labels,features_log1p_rate=features,heldout_standardized_features=np.stack([r['z'] for r in decoded['full_epoch']],axis=1),
     cluster_id=u['cluster_id'],brain_area=u['brain_area'],matched_exposure_s=exposure,**cache)
  store[mouse]=dict(decoded=decoded,times=times,durations=durations,labels=labels,original_indices=original_indices,
     features=features,exposure=exposure,eligible=eligible,brain_area=u['brain_area'],cluster_id=u['cluster_id'])
  sources[str(path.relative_to(ROOT))]=sha(path)
  sources[f'source/trials/m{mouse:02d}.csv']=sha(ROOT/'source/trials'/f'm{mouse:02d}.csv')
  print(f'Mouse {mouse:02d}: {len(times)} trials; C support {np.unique(labels,return_counts=True)[1].tolist()}; fixed-window eligible {eligible.sum()}',flush=True)
 for name,rows in [('scores_by_mouse',scores),('reconstruction_checks',checks),('heldout_predictions',predictions),('confusion_counts',confusions),('fold_label_support',support),('trial_durations_and_labels',trial_rows)]:table(name,rows)
 for name in ['analysis/spikes.py','analysis/summarize.py','results/summary.json']:
  sources[name]=sha(ROOT/name)
 return store,scores,confusions,trial_rows,sources


def record_summary(mouse,condition,epoch,result,n_trials,scores,confusions,repeats=1):
 labels=result['labels'];cm=result['confusion']
 np.testing.assert_allclose(result['balanced'],100*np.mean(np.diag(cm)/cm.sum(1)),rtol=0,atol=1e-10)
 scores.append(dict(mouse=mouse,condition=condition,epoch=epoch,segment=EPOCHS[epoch],
   balanced_accuracy=result['balanced'],raw_accuracy=result['raw'],n_trials=n_trials,n_labels=len(labels),
   chance_balanced_accuracy=100/len(labels),mouse_weight=1/18,repeats=repeats))
 for i,true in enumerate(labels):
  for j,predicted in enumerate(labels):
   confusions.append(dict(mouse=mouse,condition=condition,epoch=epoch,true_C=int(true),predicted_C=int(predicted),
      count=int(cm[i,j]),true_label_test_instances=int(cm[i].sum()),percent_of_true_class=100*cm[i,j]/cm[i].sum(),repeats=repeats))


def record_predictions(mouse,condition,epoch,result,indices,predictions,support,repeat=0,shift=0):
 for index,true,pred,fold in zip(indices,result['true'],result['predicted'],result['fold']):
  predictions.append(dict(mouse=mouse,condition=condition,epoch=epoch,repeat=repeat,label_shift_trials=int(shift),
      original_trial_index=int(index),true_C=int(true),predicted_C=int(pred),correct=bool(true==pred),fold=int(fold)))
 for row in result['fold_support']:support.append(dict(mouse=mouse,condition=condition,epoch=epoch,repeat=repeat,**row))


def record_result(mouse,condition,epoch,result,indices,scores,predictions,confusions,support):
 record_summary(mouse,condition,epoch,result,len(indices),scores,confusions)
 record_predictions(mouse,condition,epoch,result,indices,predictions,support)


def summarize(scores):
 cohort=[];contrasts=[]
 for condition in CONDITIONS:
  x=np.array([[next(r['balanced_accuracy'] for r in scores if r['mouse']==m and r['condition']==condition and r['epoch']==e) for e in range(3)] for m in range(1,19)])
  for e in range(3):
   lo,hi=interval(x[:,e],17012)
   chances=[r['chance_balanced_accuracy'] for r in scores if r['condition']==condition and r['epoch']==e]
   cohort.append(dict(condition=condition,epoch=e,segment=EPOCHS[e],mean_accuracy=x[:,e].mean(),ci95_low=lo,ci95_high=hi,
       mean_chance=np.mean(chances),mice=18))
  for a,b in [(1,2),(1,0),(2,0)]:
   delta=x[:,a]-x[:,b];lo,hi=interval(delta,32012,1-.05/3)
   p=stats.ttest_rel(x[:,a],x[:,b]).pvalue
   contrasts.append(dict(condition=condition,first_epoch=a,second_epoch=b,mean_difference_pp=delta.mean(),
       ci98_33_low=lo,ci98_33_high=hi,mice_first_higher=int((delta>0).sum()),paired_t_p=p,bonferroni_t_p=min(1,3*p)))
 original=json.loads((ROOT/'results/summary.json').read_text())['questions'][11]
 primary=[r for r in cohort if r['condition']=='full_epoch']
 np.testing.assert_allclose([r['mean_accuracy'] for r in primary],original['means'],rtol=0,atol=1e-10)
 np.testing.assert_allclose([[r['ci95_low'],r['ci95_high']] for r in primary],original['ci'],rtol=0,atol=1e-10)
 table('cohort_estimates',cohort);table('paired_comparisons',contrasts)
 return cohort,contrasts


def export(fig,stem,caption,tables,sources):
 paths=[]
 for suffix in ['png','pdf','svg']:
  p=OUT/f'{stem}.{suffix}';fig.savefig(p,dpi=300,bbox_inches='tight',pad_inches=.07,facecolor='white',transparent=False);paths.append(p)
 plt.close(fig)
 (OUT/f'{stem}_manifest.json').write_text(json.dumps(dict(figure=stem,caption=caption,
   size_inches=fig.get_size_inches().tolist(),style_commit=CNSPLOTS_COMMIT,font='Helvetica Neue, black text',
   script_sha256=sha(__file__),inputs_sha256=sources,tables_sha256={p.name:sha(p) for p in tables},
   outputs_sha256={p.name:sha(p) for p in paths}),indent=2)+'\n')


def header(fig,title,subtitle):
 fig.text(.045,.955,title,fontsize=14,weight='medium',va='top')
 fig.text(.045,.902,subtitle,fontsize=8.3,va='top')


def matrix(scores,condition):
 return np.array([[next(r['balanced_accuracy'] for r in scores if r['condition']==condition and r['mouse']==m and r['epoch']==e) for e in range(3)] for m in range(1,19)])


def primary_figure(scores,contrasts,sources):
 x=matrix(scores,'full_epoch')
 fig=plt.figure(figsize=(7.5,5.6));header(fig,'When can C be decoded from the neural population?','All recorded neurons, separately within each mouse. Scores come only from held-out trials.')
 fig.text(.065,.807,'Balanced accuracy by mouse (%)',fontsize=9.7)
 fig.text(.51,.807,'Within-mouse segment comparisons',fontsize=9.7)
 ax=fig.add_axes([.10,.11,.30,.635]);ax.imshow(x,cmap='Blues',vmin=30,vmax=100,aspect='auto',interpolation='nearest')
 ax.set_xticks(range(3),SHORT);ax.xaxis.tick_top();ax.set_yticks(range(18),[f'{m:02d}' for m in range(1,19)]);ax.set_ylabel('Mouse');ax.tick_params(length=0);ax.spines[:].set_visible(False)
 for m,row in enumerate(x):
  for e,v in enumerate(row):ax.text(e,m,f'{v:.1f}',ha='center',va='center',fontsize=7,color='white' if v>76 else 'black')
  for e in np.flatnonzero(row==row.max()):ax.add_patch(Rectangle((e-.48,m-.47),.96,.94,fill=False,ec='black',lw=.7))
 forest=fig.add_axes([.53,.38,.435,.32]);forest.axvline(0,c='gray',ls='--',lw=.75)
 for j,(a,b) in enumerate([(1,2),(1,0),(2,0)]):
  delta=x[:,a]-x[:,b];order=np.argsort(delta);jitter=np.resize([-.13,-.04,.06,.14],18)
  forest.scatter(delta[order],2-j+jitter,s=11,c='#aeb7b1')
  r=next(r for r in contrasts if r['condition']=='full_epoch' and r['first_epoch']==a and r['second_epoch']==b)
  mean,lo,hi=r['mean_difference_pp'],r['ci98_33_low'],r['ci98_33_high']
  forest.errorbar(mean,2-j,xerr=[[mean-lo],[hi-mean]],fmt='D',c='black',ms=4,lw=1.4,capsize=3)
  forest.text(.01,2-j+.29,f'{SHORT[a]} − {SHORT[b]}',transform=forest.get_yaxis_transform(),fontsize=8)
 forest.set(yticks=[],ylim=(-.5,2.65),xlabel='Balanced-accuracy difference (percentage points)');forest.spines['left'].set_visible(False)
 fig.text(.51,.25,'Diamonds: paired mean differences.',fontsize=8)
 fig.text(.51,.21,'Whiskers: 98.33% mouse-bootstrap intervals.',fontsize=8)
 fig.text(.51,.15,'Full-epoch decoding favors stimulus-to-outcome.',fontsize=8.3)
 fig.text(.51,.11,'Its lead over after-outcome is +6.4 pp.',fontsize=8.3)
 fig.text(.065,.051,'Boxes mark the highest segment score within each mouse.',fontsize=7.7)
 export(fig,'paired_mouse_evidence','Original Q12, reproduced from the retained spike times and native trial CSVs. Each cell is held-out balanced accuracy, averaging class recalls within that mouse; each mouse then has equal cohort weight. Boxes mark within-mouse maxima. Differences use paired 98.33% bootstrap intervals correcting three segment comparisons. Before = trial start to stimulus; during = stimulus to outcome; after = outcome to trial end. The before-stimulus estimate must be interpreted relative to mouse-specific 1/K chance levels, not a universal 50%.',[OUT/'scores_by_mouse.csv',OUT/'paired_comparisons.csv'],sources)


def trial_figure(store,sources):
 d=store[1];target=np.median(d['durations'],axis=0)
 j=int(np.argmin(abs(np.log(d['durations']/target)).sum(1)))
 t=d['times'][j];relative=t-t[0];C=int(d['labels'][j])
 with np.load(ROOT/'source/derived_inputs/m01.npz') as z:
  trains=np.split(z['spike_times'],z['spike_times_index'][:-1]);areas=z['brain_area'];cluster=z['cluster_id']
 order=np.lexsort((cluster,areas));raster=[];rows=[]
 for row,i in enumerate(order):
  spikes=trains[i][(trains[i]>=t[0])&(trains[i]<t[-1])]-t[0];raster.append(spikes)
  rows.extend(dict(mouse=1,trial_index=int(d['original_indices'][j]),unit_row=row,cluster_id=int(cluster[i]),area=int(areas[i]),relative_s=s) for s in spikes)
 fig=plt.figure(figsize=(7.6,6.2));header(fig,'From a trial spike raster to three decoding problems',f'Mouse 01 · trial {int(d["original_indices"][j])+1} (1-based) · C code {C} · all {len(trains)} recorded units')
 grid=fig.add_gridspec(2,2,left=.09,right=.97,top=.79,bottom=.15,height_ratios=[1.1,1],hspace=.55,wspace=.4)
 ax=fig.add_subplot(grid[0,:])
 for e in range(3):
  ax.axvspan(relative[e],relative[e+1],color=COLORS[e],alpha=.10,lw=0)
  ax.text((relative[e]+relative[e+1])/2,len(trains)+6,SHORT[e],ha='center',fontsize=8,color='black')
 ax.eventplot(raster,lineoffsets=np.arange(len(trains)),linelengths=.8,linewidths=.5,colors='black')
 for boundary in relative:ax.axvline(boundary,c='gray',lw=.6,ls=':')
 ax.set(xlim=(0,relative[-1]),ylim=(-1,len(trains)+2),ylabel='Recorded unit index',xlabel='Time from trial start (s)')
 ax.set_xticks(relative,[f'{v:.2f}' for v in relative])
 ax=fig.add_subplot(grid[1,0]);features=d['features'][j][:,order].T
 im=ax.imshow(features,origin='lower',aspect='auto',cmap='Greys',interpolation='nearest',vmin=0,vmax=features.max(),rasterized=True)
 ax.set(xticks=range(3),xticklabels=SHORT,ylabel='Same recorded unit index',title='One population-rate vector per segment')
 fig.colorbar(im,ax=ax,label='log(1 + rate in Hz)',fraction=.05,pad=.03)
 ax=fig.add_subplot(grid[1,1]);ax.axis('off')
 ax.text(0,1,'Prediction on this held-out trial',fontsize=9,va='top')
 for e in range(3):
  pred=int(d['decoded']['full_epoch'][e]['predicted'][j])
  ax.text(0,.73-e*.25,f'{SHORT[e]}: predicted C = {pred}',fontsize=9)
  ax.text(0,.62-e*.25,'Correct' if pred==C else f'Incorrect (true C = {C})',fontsize=8,color='black')
 fig.text(.045,.067,'For each segment: count spikes / segment duration, apply log(1 + rate), and train a separate population decoder.',fontsize=7.9)
 fig.text(.045,.025,'Five contiguous test folds; neighboring trials are guarded. The test trial never determines its model’s scaling or class means.',fontsize=7.9)
 table('example_trial_spikes',rows)
 feature_rows=[dict(mouse=1,trial_index=int(d['original_indices'][j]),cluster_id=int(cluster[i]),area=int(areas[i]),epoch=e,log1p_rate=d['features'][j,e,i]) for i in order for e in range(3)]
 table('example_trial_features',feature_rows)
 export(fig,'trial_spikes_to_decoding','A real Mouse 1 trial nearest the session’s median durations in log-duration distance, selected without using prediction success. The raster and feature heatmap contain all released neurons, ordered by area and cluster ID for display only. Each segment supplies a count/duration vector transformed by log1p; models are fit separately by segment with training-only standardization and covariance shrinkage. Predicted labels shown are genuinely held-out predictions. One illustrative trial does not establish cohort performance.',[OUT/'example_trial_spikes.csv',OUT/'example_trial_features.csv',OUT/'trial_durations_and_labels.csv'],sources)


def confusion_figure(store,sources):
 fig=plt.figure(figsize=(7.6,7.25));header(fig,'Which C labels are confused on held-out trials?','Rows are true C codes; columns are predicted C codes. Each row sums to 100%.')
 grid=fig.add_gridspec(3,3,left=.10,right=.89,top=.80,bottom=.15,hspace=.60,wspace=.5)
 for row,m in enumerate([1,9,18]):
  for e in range(3):
   r=store[m]['decoded']['full_epoch'][e];cm=r['confusion'];norm=100*cm/cm.sum(1)[:,None];k=len(r['labels'])
   ax=fig.add_subplot(grid[row,e]);im=ax.imshow(norm,cmap='Blues',vmin=0,vmax=100,interpolation='nearest')
   for (i,j),v in np.ndenumerate(norm):ax.text(j,i,f'{v:.0f}%',ha='center',va='center',fontsize=7.5,color='white' if v>70 else 'black')
   ax.set_xticks(range(k),r['labels']);ax.set_yticks(range(k),[f'{c} (n={n})' for c,n in zip(r['labels'],cm.sum(1))]);ax.tick_params(length=0,pad=3)
   ax.set_title(f'Mouse {m:02d} · {SHORT[e]}\nBalanced accuracy {r["balanced"]:.1f}%',fontsize=8.1,pad=7)
   ax.spines[:].set_visible(False)
   if row==2:ax.set_xlabel('Predicted C code')
   if e==0:ax.set_ylabel('True C code')
 cax=fig.add_axes([.925,.31,.015,.32]);fig.colorbar(im,cax=cax,label='Percent within true class (%)')
 fig.text(.045,.074,'Balanced accuracy is the average diagonal percentage, giving each label equal weight regardless of its trial count.',fontsize=7.8)
 fig.text(.045,.029,'C codes are anonymized categorical labels. A class with few trials can make its recall highly uncertain.',fontsize=7.8)
 export(fig,'heldout_confusion_matrices','Fixed example mice 1, 9 and 18; original full-epoch condition. Confusion matrices use every held-out prediction exactly once. Rows normalize within true class and display its trial support; balanced accuracy is the unweighted mean of the diagonal recalls. Mouse 9 includes the sparse C=1 code, unlike mice 1 and 18. Color scale is shared at 0–100%.',[OUT/'confusion_counts.csv',OUT/'heldout_predictions.csv'],sources)


def controls_figure(scores,cohort,contrasts,sources):
 fig,axs=plt.subplots(1,3,figsize=(7.6,4.8),sharey=True);fig.subplots_adjust(left=.09,right=.98,top=.76,bottom=.28,wspace=.22)
 header(fig,'Timing and label controls qualify the full-epoch result','All 18 mice contribute equally. Matched prefixes have the same duration within a trial, not across all trials.')
 conditions=['full_epoch','matched_within_trial','duration_only','shifted_labels'];labels=['Full','Matched\nprefix','Duration\nonly','Shifted\nlabels']
 for e,ax in enumerate(axs):
  x=np.array([[next(r['balanced_accuracy'] for r in scores if r['mouse']==m and r['condition']==c and r['epoch']==e) for c in conditions] for m in range(1,19)])
  offsets=np.linspace(-.07,.07,18)
  for m,line in enumerate(x):ax.plot(np.arange(4)+offsets[m],line,c='#c0c7c3',lw=.55,zorder=1)
  for j,c in enumerate(conditions):
   ax.scatter(j+offsets,x[:,j],s=9,c=COLORS[e],alpha=.65,zorder=2)
   r=next(r for r in cohort if r['condition']==c and r['epoch']==e)
   ax.errorbar(j,r['mean_accuracy'],yerr=[[r['mean_accuracy']-r['ci95_low']],[r['ci95_high']-r['mean_accuracy']]],fmt='D',c='black',ms=4,capsize=2,lw=1.1,zorder=4)
  ax.axhline(45.37037037037,c='#777',ls='--',lw=.7)
  ax.set(xticks=range(4),xticklabels=labels,ylim=(20,105),xlim=(-.3,3.3),title=EPOCHS[e])
 axs[0].set_ylabel('Held-out balanced accuracy (%)')
 fig.text(.045,.145,'Dashed line: equal-mouse theoretical chance (45.4%): 13 mice have two labels, five have three.',fontsize=8)
 fig.text(.045,.095,'Stimulus-to-outcome duration alone yields 55.8%. Label shifts are an empirical control, not a proof of no confounding.',fontsize=7.8)
 fig.text(.045,.043,'Matched windows use the first min(0.5 s, shortest segment) in each trial; this also changes which part of each segment is sampled.',fontsize=7.7)
 export(fig,'duration_and_shift_controls','Original conditions exactly reproduced: full-epoch neural rates, equal-duration within-trial neural prefixes, a decoder using only log segment duration, and the average of seven circular C-label shifts. Lines connect the same mouse; diamonds and whiskers are equal-mouse means and 95% bootstrap intervals. No universal 50% chance line is used because five mice have three labels. Prefix matching changes both exposure and time-within-segment and does not make window length constant across trials.',[OUT/'scores_by_mouse.csv',OUT/'cohort_estimates.csv',OUT/'trial_durations_and_labels.csv'],sources)


def exposure_figure(scores,cohort,contrasts,store,sources):
 fig,axs=plt.subplots(2,2,figsize=(7.6,7.4),sharey=True);fig.subplots_adjust(left=.09,right=.98,top=.80,bottom=.22,wspace=.22,hspace=.55)
 header(fig,'The preferred segment depends on the readout window','Lines connect each mouse across segments. The bottom pair uses identical trials, C labels and test folds.')
 conditions=['full_epoch','matched_within_trial','full_200ms_subset','fixed_200ms']
 for panel,(ax,c) in enumerate(zip(axs.flat,conditions)):
  x=matrix(scores,c);offsets=np.linspace(-.07,.07,18)
  for m,line in enumerate(x):ax.plot(np.arange(3)+offsets[m],line,c='#bbc4bf',lw=.55,zorder=1)
  for e in range(3):
   ax.scatter(e+offsets,x[:,e],s=10,c=COLORS[e],alpha=.7,zorder=2)
   r=next(r for r in cohort if r['condition']==c and r['epoch']==e)
   ax.errorbar(e,r['mean_accuracy'],yerr=[[r['mean_accuracy']-r['ci95_low']],[r['ci95_high']-r['mean_accuracy']]],fmt='D',c='black',ms=4,capsize=2,zorder=4)
  ax.set(xticks=range(3),xticklabels=SHORT,ylim=(20,105),xlim=(-.3,2.3),title=f'{chr(97+panel)}  {CONDITION_LABELS[c]}')
  r=next(r for r in contrasts if r['condition']==c and r['first_epoch']==1 and r['second_epoch']==2)
  ax.text(.5,-.24,f'During − after: {r["mean_difference_pp"]:+.1f} pp [{r["ci98_33_low"]:+.1f}, {r["ci98_33_high"]:+.1f}]',ha='center',transform=ax.transAxes,fontsize=7.5)
 axs[0,0].set_ylabel('Held-out balanced accuracy (%)');axs[1,0].set_ylabel('Held-out balanced accuracy (%)')
 fig.text(.045,.135,'Original full segments favor during; the original matched prefixes do not clearly separate during from after.',fontsize=7.8)
 fig.text(.045,.097,'On identical eligible trials, full segments favor during but the first 200 ms favors after (17 of 18 mice).',fontsize=7.8)
 fig.text(.045,.059,'Fixed 200 ms is exploratory and requires all three segments ≥200 ms. It changes both exposure and temporal coverage.',fontsize=7.8)
 fig.text(.045,.021,'Diamonds: equal-mouse means with 95% intervals. Annotated differences: paired 98.33% intervals within each condition.',fontsize=7.6)
 export(fig,'exposure_sensitivity','Top: original full epochs and original within-trial matched prefixes use all complete trials. Bottom: the exploratory constant 200 ms analysis and full-epoch analysis use exactly the same eligible trials, labels and test folds; every segment must last at least 200 ms. On this identical subset, the full-window ranking favors stimulus-to-outcome, whereas the fixed-prefix ranking favors after-outcome. This comparison changes exposure and time within the segment together, so the reversal cannot be attributed solely to window duration. Diamonds are equal-mouse means with 95% intervals; annotated during-minus-after differences use 98.33% paired intervals for three comparisons within each condition. No global multiplicity correction across all exploratory conditions is claimed.',[OUT/'scores_by_mouse.csv',OUT/'cohort_estimates.csv',OUT/'paired_comparisons.csv',OUT/'trial_durations_and_labels.csv'],sources)


def support_figure(store,scores,sources):
 fig=plt.figure(figsize=(7.6,5.7));header(fig,'Class support changes what a decoding percentage means','Balanced accuracy gives each observed C code equal weight, even when one code has only a handful of trials.')
 support=np.zeros((18,3),int)
 for m,d in store.items():
  labels,counts=np.unique(d['labels'],return_counts=True);support[m-1,labels]=counts
 ax=fig.add_axes([.10,.13,.25,.63]);color=np.log10(np.maximum(support,1));ax.imshow(color,cmap='Greys',vmin=0,vmax=3,aspect='auto',interpolation='nearest')
 ax.set_xticks(range(3),['C=0','C=1','C=2']);ax.xaxis.tick_top();ax.set_yticks(range(18),[f'{m:02d}' for m in range(1,19)]);ax.set_ylabel('Mouse');ax.tick_params(length=0);ax.spines[:].set_visible(False)
 for (i,j),n in np.ndenumerate(support):ax.text(j,i,str(n) if n else '—',ha='center',va='center',fontsize=7,color='white' if n>100 else 'black')
 ax=fig.add_axes([.47,.38,.48,.36])
 original=matrix(scores,'full_epoch');common=matrix(scores,'common_labels')
 for e in range(3):
  differences=common[:,e]-original[:,e]
  ax.scatter(np.linspace(e-.14,e+.14,18),differences,c=COLORS[e],s=13,alpha=.75)
  lo,hi=interval(differences,17012);mean=differences.mean()
  ax.errorbar(e,mean,yerr=[[mean-lo],[hi-mean]],fmt='D',c='black',ms=4,capsize=2)
 ax.axhline(0,c='gray',ls='--',lw=.7);ax.set(xticks=range(3),xticklabels=SHORT,ylabel='Common-label − original accuracy (pp)',title='Restricting all mice to C codes 0 and 2')
 fig.text(.45,.24,'Thirteen mice contain two codes; five contain three.',fontsize=8)
 fig.text(.45,.19,'The sparse third code receives one third of the score.',fontsize=8)
 fig.text(.45,.13,'Mouse 17 has one C=1 trial: its held-out fold cannot',fontsize=8)
 fig.text(.45,.09,'learn that class from any training example.',fontsize=8)
 fig.text(.045,.035,'Counts are actual complete-trial counts, not neural unit counts. Codes remain anonymized.',fontsize=7.8)
 table('class_support',[dict(mouse=m+1,C=label,trials=int(support[m,label])) for m in range(18) for label in range(3)])
 export(fig,'class_support_and_common_labels','Left: all complete-trial C-label counts; color is log-scaled for display while cells give exact counts. Right: within-mouse change in balanced accuracy after restricting to the two common codes, with equal-mouse means and 95% bootstrap intervals. The common-label condition has a 50% chance level for every mouse, unlike the original mixed two-/three-class cohort. Filtering out rare-code trials also moves cross-validation block boundaries; this is a sensitivity analysis, not a pure correction of class weighting. Fold-level training and test label supports are retained separately.',[OUT/'class_support.csv',OUT/'scores_by_mouse.csv',OUT/'fold_label_support.csv'],sources)


def report_and_gallery(store,scores,confusions,cohort,contrasts,sources):
 primary=[r for r in cohort if r['condition']=='full_epoch']
 condition_results={c:dict(means=[r['mean_accuracy'] for r in cohort if r['condition']==c],
    during_minus_after=next(r for r in contrasts if r['condition']==c and r['first_epoch']==1 and r['second_epoch']==2)) for c in CONDITIONS}
 conclusion=dict(primary=primary,conditions=condition_results,
    interpretation='Full-epoch population decoding favors stimulus-to-outcome. Original within-trial exposure matching changes the largest mean to after-outcome without clearly separating that pair. In an exploratory fixed 200 ms analysis, after-outcome exceeds stimulus-to-outcome by 11.93 pp (paired 98.33% CI 6.83 to 17.55); full segments on the identical trial subset still favor stimulus-to-outcome. The ranking is conditional on the readout window, which changes both exposure and temporal coverage.',
    balanced_accuracy='Mean recall across observed C codes, then equal mean over mice. Chance is 1/K per mouse, not always 50%.',
    sparse_labels='Five mice have a rare C=1 code, with counts 7,13,3,5,1; one held-out example cannot support learning its own class.',
    causality='Predictability does not identify the biological meaning of C or prove dedicated/causal representation.')
 (OUT/'conclusion.json').write_text(json.dumps(native(conclusion),indent=2,allow_nan=False)+'\n')
 lines=['# Q12: decoding variable C across trial segments','',
 'All outputs are local. The original questionnaire and its primary answer remain a full-epoch result. This supplement independently reconstructs the feature arrays, decoder, held-out predictions and controls from the retained spikes and native trial CSVs.','',
 '## What Q12 compares','',
 'The three entries are trial segments, not brain areas: trial start to stimulus, stimulus to outcome, and outcome to trial end. All released units from all three areas are combined within each mouse. A separate model is fit in each segment and each mouse.','',
 'For each complete trial, count each neuron’s spikes in the segment, divide by its duration in seconds, and apply log(1 + rate). Five contiguous test folds have two retained-trial guard bands. Scaling uses training-fold means/SDs only; z-scores are clipped to ±5. Class-mean population patterns and a shared within-class covariance are estimated on training trials. The covariance is 0.8 empirical covariance + 0.2 identity; equal-prior linear discriminant scores select the class. This custom implementation is reproduced exactly rather than replaced by a library implementation with potentially different shrinkage normalization.','',
 'Balanced accuracy is the arithmetic mean of held-out recall across the C codes present in that mouse. Correct predictions for a rare class therefore receive the same class-level weight as those for a common class. We then average the 18 mouse scores equally. Chance is 1/K: 50% for 13 mice and 33.3% for five mice, averaging 45.37% across mice. Circular label shifts yield empirical averages near that value.','',
 '| Segment | Mean balanced accuracy | 95% mouse-bootstrap CI |','|---|---|---|']
 lines += [f'| {r["segment"]} | {r["mean_accuracy"]:.2f}% | {r["ci95_low"]:.2f}–{r["ci95_high"]:.2f}% |' for r in primary]
 for c in CONDITIONS:
  values=condition_results[c];r=values['during_minus_after']
  lines+=['',f'**{CONDITION_LABELS[c]}:** before/during/after means '+ '/'.join(f'{v:.2f}' for v in values['means'])+f'%. During − after = {r["mean_difference_pp"]:.2f} percentage points, adjusted paired interval [{r["ci98_33_low"]:.2f}, {r["ci98_33_high"]:.2f}].']
 lines+=['','## Interpretation of the controls','',
 'The original matched-prefix condition uses the first min(0.5 s, shortest segment in that trial) seconds in each segment. It equalizes exposure among the three segments within a trial, but not across trials. The highest mean changes to after-outcome, while the paired during-versus-after interval includes zero. Prefix matching changes both duration and the sampled time within each segment, so the reversal cannot be attributed solely to unequal spike counts. Window duration can still covary with C across trials in this original control.','',
 'An additional exploratory analysis therefore fixes every analyzed segment window at 200 ms. Only trials with all three segments at least 200 ms are eligible. The analysis also fits full-epoch decoders on that identical eligible subset, using identical folds and labels, to expose effects of trial selection. Full segments on this subset still favor stimulus-to-outcome (66.86% versus 61.10%); fixed prefixes favor after-outcome (67.13% versus 55.20%), with after higher in 17 of 18 mice. The after-minus-during paired 98.33% interval is [6.83, 17.55] percentage points. This condition supplements the original analysis and does not replace its estimand. The 200 ms window was chosen as a constant-duration diagnostic before its scores were computed, not as an optimized window.','',
 'The duration-only decoder uses one feature, log segment length, with the same classifier and folds. It reveals association between task timing and C; its accuracy must not be subtracted from neural accuracy and interpreted as an information decomposition. The shifted-label control averages seven deterministic circular shifts and is not a proof that all temporal/task confounding has been removed.','',
 'The two common C codes are 0 and 2 as stored in the supplied arrays/CSV. Thirteen mice contain only those codes; five also contain code 1, with 7, 13, 3, 5 and 1 complete trials. Code meanings remain unknown. In a fold with no training example of a test label, the decoder cannot predict that unseen label. This is especially consequential for mouse 17’s single code-1 trial. All fold-level supports and every held-out prediction are saved, without silently removing the sparse class from the primary score. Restricting to common labels changes both target classes and the filtered sequence’s fold boundaries.','',
 'Bootstrap estimates use 20,000 seeded mouse resamples, reproducing the original 95% intervals; paired regional/segment differences use 98.33% intervals for three comparisons per condition. Controls and the fixed-window extension are exploratory; no global familywise guarantee is made across all alternative models. Model predictions show readout feasibility under these conditions, not causal or exclusive neural representation of C.','',
 '## Files and reproduction','',
 'Six figure sets have PNG, editable PDF/SVG, exact plotting tables and manifests. Each mouse’s compact NPZ retains feature arrays, trial clocks, C labels and predictions. heldout_predictions.csv, confusion_counts.csv and fold_label_support.csv expose score calculation and training support. All original trial labels/clocks are checked against independent CSVs.','',
 'Reproduce with the reference Miniforge interpreter: OPENBLAS_NUM_THREADS=1 /Users/deviandr/miniforge3/bin/python3 analysis/q12_decode_visuals.py.','',
 'The definition of balanced accuracy is documented in the [scikit-learn metric reference](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html). The original custom decoder is in analysis/spikes.py.']
 (OUT/'README.md').write_text('\n'.join(lines)+'\n')
 figures=[('trial_spikes_to_decoding','One real trial: spikes to population features'),
   ('paired_mouse_evidence','All 18 mice and paired segment comparisons'),
   ('heldout_confusion_matrices','Which C codes are confused?'),
   ('duration_and_shift_controls','Duration and label-shift controls'),
   ('exposure_sensitivity','Sensitivity to the readout window'),
   ('class_support_and_common_labels','Sparse classes and balanced accuracy')]
 cards=''.join(f'<figure><h2>{label}</h2><a href="{stem}.pdf"><img src="{stem}.png" alt="{label}" loading="lazy"></a><figcaption>{json.loads((OUT/(stem+"_manifest.json")).read_text())["caption"]}</figcaption><p><a href="{stem}.pdf">PDF</a> · <a href="{stem}.svg">SVG</a></p></figure>' for stem,label in figures)
 data=dict(scores=scores,confusions=confusions,conditions=CONDITIONS,condition_labels=CONDITION_LABELS,epochs=EPOCHS,cohort=cohort)
 template=(ROOT/'analysis/q12_gallery.html').read_text()
 (OUT/'index.html').write_text(template.replace('<!-- Q12_DATA -->',json.dumps(native(data),separators=(',',':'),allow_nan=False)).replace('<!-- Q12_FIGURES -->',cards))
 (OUT/'analysis_manifest.json').write_text(json.dumps(dict(script_sha256=sha(__file__),template_sha256=sha(ROOT/'analysis/q12_gallery.html'),inputs_sha256=sources,
   original_estimates_reconstructed=270,neural_features='All released unit log1p rates, within mouse.',
   controls='Original four sensitivity conditions plus a fixed 200 ms extension and full-epoch comparison on identical eligible trials.',
   visual_qa='Pending final inspection.'),indent=2)+'\n')


def main():
 OUT.mkdir(parents=True,exist_ok=True)
 store,scores,confusions,trials,sources=load_and_decode();cohort,contrasts=summarize(scores)
 style=cns_rcparams();style.update({'font.sans-serif':['Helvetica Neue','Helvetica','Arial','DejaVu Sans'],
  'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black',
  'figure.facecolor':'white','savefig.facecolor':'white','savefig.transparent':False,'axes.titleweight':'regular'})
 with plt.rc_context(style):
  primary_figure(scores,contrasts,sources);trial_figure(store,sources);confusion_figure(store,sources)
  controls_figure(scores,cohort,contrasts,sources);exposure_figure(scores,cohort,contrasts,store,sources)
  support_figure(store,scores,sources)
 report_and_gallery(store,scores,confusions,cohort,contrasts,sources)
 print('Q12 reconstruction, figures and local confusion inspector complete.',flush=True)


if __name__=='__main__':main()
