"""Trial-grouped out-of-fold prediction, with test trials excluded from model selection."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.covariance import oas
from scipy.special import softmax

from spike_metrics import load, count_matrix


def folds(index, n=5, guard=3):
    for block in np.array_split(np.arange(len(index)), n):
        gap = (index >= index[block[0]]-guard) & (index <= index[block[-1]]+guard)
        yield np.flatnonzero(~gap), block


def transformed(x, train, test):
    mean, sd = x[train].mean(0), x[train].std(0)
    z = np.clip((x-mean)/np.where(sd>1e-8,sd,1),-5,5)
    return z[train], z[test]


def probabilities(x, y, train, test, c, classes):
    x_train, x_test = transformed(x,train,test)
    model = LogisticRegression(C=c,max_iter=300).fit(x_train,y[train])
    p = np.full((len(test),len(classes)),1e-6)
    p[:,np.searchsorted(classes,model.classes_)] = model.predict_proba(x_test)
    p = np.maximum(p, 1e-9)
    return p/p.sum(1,keepdims=True)


def choose_c(x,y,index,classes):
    choices = [.01,.1,1.,10.]
    losses = np.zeros(len(choices))
    n = 0
    for train,test in folds(index,n=3):
        if len(np.unique(y[train])) < 2:
            continue
        for i,c in enumerate(choices):
            p = probabilities(x,y,train,test,c,classes)
            losses[i] -= np.log(p[np.arange(len(test)),np.searchsorted(classes,y[test])]).sum()
        n += len(test)
    return choices[np.argmin(losses)] if n else .1


def held(x,y,idx,fixed=None,lda=False):
    classes, label = np.unique(y,return_inverse=True)
    prediction = np.zeros((len(y),len(classes)))
    prior = prediction.copy()
    fold_id = np.full(len(y),-1)
    for j,(train,test) in enumerate(folds(idx)):
        hist = np.bincount(label[train],minlength=len(classes))
        prior[test] = (hist+.5)/(len(train)+.5*len(classes))
        fold_id[test] = j
        if np.count_nonzero(hist) < 2:
            prediction[test] = prior[test]
        elif lda:
            x0,x1 = transformed(x,train,test)
            present = np.flatnonzero(hist)
            class_id = np.searchsorted(present,label[train])
            centers = np.stack([x0[class_id==k].mean(0) for k in range(len(present))])
            residual = x0-centers[class_id]
            covariance,_ = oas(residual,assume_centered=True)
            covariance.flat[::len(covariance)+1] += 1e-6
            coefficients = np.linalg.solve(covariance,centers.T)
            decision = x1@coefficients - .5*np.einsum('ij,ji->i',centers,coefficients)
            prediction[np.ix_(test,present)] = softmax(decision,axis=1)
        else:
            c = fixed if fixed is not None else choose_c(x[train],y[train],idx[train],classes)
            prediction[test] = probabilities(x,y,train,test,c,classes)
    prediction = .98*prediction+.02*prior
    return prediction,prior,fold_id


def bits(p,y):
    return np.log2(p[np.arange(len(y)),y])


def class_score(p,y):
    classes,label = np.unique(y,return_inverse=True)
    assert len(classes)==p.shape[1]
    pred = p.argmax(1)
    return np.mean([np.mean(pred[label==k]==k) for k in range(len(classes))])


def feature_matrix(trains, clock):
    widths = np.diff(clock,axis=1)
    return np.log1p(count_matrix(trains,clock[:,:-1],clock[:,1:])/widths[:,:,None])


def analyze(mouse):
    u, _, trains, groups, clock, good = load(mouse)
    rng = np.random.default_rng(28000+mouse)
    a0,c0 = u['is_variable_A'],u['variable_C']
    rows = np.flatnonzero(good & np.isfinite(a0) & np.isfinite(c0))
    a = a0[rows].astype(int)
    classes,c = np.unique(c0[rows],return_inverse=True)
    trials = clock[rows]
    durations = np.diff(trials,axis=1)
    duration = np.log(durations)
    full = feature_matrix(trains,trials)
    stable = np.minimum(.5,durations.min(1))
    equal = np.log1p(count_matrix(trains,trials[:,:-1],trials[:,:-1]+stable[:,None])/stable[:,None,None])
    fixed_keep = (durations >= .2).all(1)
    fixed = np.log1p(count_matrix(trains,trials[fixed_keep,:-1],trials[fixed_keep,:-1]+.2)/.2)
    p_d,prior,fold_id = held(duration,a,rows)
    base_a = bits(prior,a)
    duration_a = bits(p_d,a)
    min_n = min(map(len,groups))
    area_results = []
    for group in groups:
        draws = [np.sort(rng.choice(group,min_n,replace=False)) for _ in range(24)] if len(group)>min_n else [group]
        pred, joint, fixed_draw, shift = [], [], [], []
        for j, ids in enumerate(draws):
            x = full[:,:,ids].reshape(len(a),-1)
            p,_,_ = held(x,a,rows)
            p_joint,_,_ = held(np.column_stack([duration,x]),a,rows)
            pred.append(bits(p,a)-base_a)
            joint.append(bits(p_joint,a)-duration_a)
            if j < 8:
                x_match = equal[:,:,ids].reshape(len(a),-1)
                fixed_draw.append(bits(held(x_match,a,rows,fixed=.1)[0],a)-base_a)
                y_shift = np.roll(a,(j+1)*len(a)//10)
                ps,ps0,_ = held(x,y_shift,rows,fixed=.1)
                shift.append(np.mean(bits(ps,y_shift)-bits(ps0,y_shift)))
        x_all = full[:,:,group].reshape(len(a),-1)
        all_score = np.mean(bits(held(x_all,a,rows)[0],a)-base_a)
        area_results.append(dict(area_score=float(np.mean(pred)), added_over_duration=float(np.mean(joint)),
                                 equal_exposure=float(np.mean(fixed_draw)), all_units=float(all_score),
                                 shifted=shift, draws=np.mean(pred,axis=1).tolist(),
                                 per_trial=np.mean(pred,axis=0).tolist()))
    c_results = []
    common = np.isin(classes[c],[0,2])
    pooled = len(c)
    # Common support means exactly the two codes present in every recording.
    for k in range(3):
        p,_,_ = held(full[:,k],c,rows,lda=True)
        p_log,_,_ = held(full[:,k],c,rows)
        p_equal,_,_ = held(equal[:,k],c,rows,lda=True)
        p_fixed,_,_ = held(fixed[:,k],c[fixed_keep],rows[fixed_keep],lda=True)
        p_fixed_full,_,_ = held(full[fixed_keep,k],c[fixed_keep],rows[fixed_keep],lda=True)
        p_common,_,_ = held(full[common,k],c[common],rows[common],lda=True)
        p_clock,_,_ = held(duration[:,k:k+1],c,rows,lda=True)
        c_null = []
        for fraction in [.15,.25,.35,.45,.55,.65,.75,.85]:
            yc = np.roll(c,int(fraction*pooled))
            c_null.append(class_score(held(full[:,k],yc,rows,lda=True)[0],yc))
        c_results.append(dict(full=class_score(p,c), logistic=class_score(p_log,c),
                              equal=class_score(p_equal,c), fixed_200ms=class_score(p_fixed,c[fixed_keep]),
                              full_on_fixed_trials=class_score(p_fixed_full,c[fixed_keep]),
                              common=class_score(p_common,c[common]), duration=class_score(p_clock,c),
                              shifted=c_null,prediction=p.argmax(1).tolist()))
    return dict(mouse=mouse, n_trials=len(rows), row_index=rows.tolist(), A=a.tolist(), C=c.tolist(),
                C_codes=classes.tolist(), durations=durations.tolist(), folds=fold_id.tolist(),
                fixed_exposure_trials=int(fixed_keep.sum()), matched_units=min_n,
                duration_A=float(np.mean(duration_a-base_a)), a=area_results, c=c_results)
