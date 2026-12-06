"""Leakage-aware, local tabular classification diagnostics."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, balanced_accuracy_score, confusion_matrix
from time import perf_counter
from sklearn.dummy import DummyClassifier
from scipy.stats import ks_2samp


def read_dataset_csv(source, has_header=True):
    """Read comma, semicolon, or other delimited datasets."""
    frame = pd.read_csv(source, sep=None, engine='python', header=0 if has_header else None)
    if not has_header:
        frame.columns = [f'Column {i + 1}' for i in range(len(frame.columns))]
    return frame


def default_target_index(columns, has_header=True):
    if not has_header:
        return 0
    names = [str(column).strip().casefold() for column in columns]
    for label in ('target', 'class', 'label', 'wine class', 'wine type', 'cultivar', 'quality'):
        if label in names:
            return names.index(label)
    return len(names) - 1


def prepare(df, target):
    if target not in df or df.columns.duplicated().any():
        raise ValueError('Select a valid target and unique column names.')
    if len(df)>50000 or len(df.columns)>101:
        raise ValueError('Limit: 50,000 rows and 100 features.')
    original_rows = len(df)
    df=df.dropna(subset=[target]).copy()
    df=df.replace([np.inf,-np.inf],np.nan)
    df=df.dropna(subset=[target])
    y=df.pop(target).astype(str)
    X=df.copy()
    for c in X.select_dtypes(exclude='number'):
        X[c]=X[c].map(lambda v: str(v) if pd.notna(v) else np.nan)
        if X[c].nunique()>500: raise ValueError(f'High cardinality: {c}; remove IDs or free text.')
    counts = y.value_counts()
    if X.shape[1] == 0:
        raise ValueError('Only one column was read. Check the file delimiter and include a feature and a target.')
    if len(y) < 100:
        raise ValueError(f'Target {target!r} has {len(y)} usable rows out of {original_rows}. At least 100 are required.')
    if not 2 <= len(counts) <= 20:
        raise ValueError(f'Target {target!r} has {len(counts)} distinct values. Choose a target with 2–20 classes.')
    if counts.min() < 12:
        rare_class = counts.idxmin()
        raise ValueError(f'Target {target!r}: class {rare_class!r} has {counts.min()} rows. Each class needs at least 12.')
    return X.reset_index(drop=True),y.reset_index(drop=True)


def model(X, seed, weighted=False, imputation='median', kind='logistic'):
    num=list(X.select_dtypes(include='number').columns); cat=[c for c in X if c not in num]
    pre=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy=imputation,keep_empty_features=True),StandardScaler()),num),('cat',make_pipeline(SimpleImputer(strategy='constant',fill_value='__missing__'),OneHotEncoder(handle_unknown='ignore')),cat)])
    weight='balanced' if weighted else None
    clf=LogisticRegression(max_iter=1000,class_weight=weight,random_state=seed) if kind=='logistic' else RandomForestClassifier(n_estimators=80,min_samples_leaf=2,class_weight=weight,random_state=seed,n_jobs=1)
    return make_pipeline(pre,clf)


def diagnose(X,y,seed=42,kind='logistic'):
    started = perf_counter()
    if kind not in ('logistic', 'forest'):
        raise ValueError('Choose logistic or forest.')
    # Group exact feature duplicates before splitting; no identical feature rows cross partitions.
    groups=pd.util.hash_pandas_object(X,index=False)
    unique=groups.drop_duplicates().to_numpy()
    a,b=train_test_split(unique,test_size=.25,random_state=seed)
    tr=groups.isin(a); te=groups.isin(b)
    A,B=X.loc[tr].reset_index(drop=True),X.loc[te].reset_index(drop=True)
    u,v=y.loc[tr].reset_index(drop=True),y.loc[te].reset_index(drop=True)
    if set(u)!=set(y) or set(v)!=set(y) or u.value_counts().min()<5: raise ValueError('Grouped split lacks class coverage; provide more diverse samples.')
    base=model(A,seed,kind=kind); base.fit(A,u); pred=base.predict(B)
    score=lambda p: float(f1_score(v,p,average='macro',zero_division=0))
    baseline=score(pred)
    # OOF label scores on unique training features only, preventing duplicate leakage.
    keep=~A.duplicated(); U=A.loc[keep].reset_index(drop=True); z=u.loc[keep].reset_index(drop=True)
    if z.value_counts().min()<3 or set(z)!=set(u): raise ValueError('Too few unique training examples per class.')
    cv=StratifiedKFold(3,shuffle=True,random_state=seed)
    prob=cross_val_predict(model(U,seed,kind=kind),U,z,cv=cv,method='predict_proba')
    classes=np.sort(z.unique()); assigned=prob[np.arange(len(z)),np.searchsorted(classes,z)]
    suspect=(assigned<.25)&(prob.max(axis=1)>.75)
    # Unsupervised anomaly scoring on training only.
    num=U.select_dtypes(include='number'); out=np.zeros(len(U),dtype=bool)
    if num.shape[1]:
        mat=SimpleImputer(strategy='median',keep_empty_features=True).fit_transform(num)
        out=IsolationForest(contamination=.05,random_state=seed,n_jobs=1).fit_predict(mat)==-1
    variants=[('Class imbalance',A,u,True,'median'),('Missing values',A,u,False,'mean'),('Exact duplicates',U,z,False,'median'),('Suspected label errors',U.loc[~suspect],z.loc[~suspect],False,'median'),('Anomaly candidates',U.loc[~out],z.loc[~out],False,'median')]
    rows=[]
    rng = np.random.default_rng(seed)
    # Paired, stratified bootstrap: the same held-out rows for both predictions.
    bootstrap = [np.concatenate([rng.choice(np.flatnonzero(v.to_numpy() == c),
                    size=int((v == c).sum()), replace=True) for c in sorted(v.unique())])
                 for _ in range(150)]
    dedup_model = model(U,seed,kind=kind).fit(U,z)
    dedup_pred = dedup_model.predict(B)
    for name,C,w,weighted,imp in variants:
        if set(w)!=set(u): continue
        # For filtering experiments use deduplicated control to isolate the intervention.
        control=baseline
        if name in ('Suspected label errors','Anomaly candidates'):
            control=score(dedup_pred)
        m=model(C,seed,weighted,imp,kind); m.fit(C,w); p=m.predict(B)
        control_pred = dedup_pred if name in ('Suspected label errors','Anomaly candidates') else pred
        deltas = [float(f1_score(v.iloc[idx], p[idx], average='macro', zero_division=0)
                        - f1_score(v.iloc[idx], control_pred[idx], average='macro', zero_division=0))
                  for idx in bootstrap]
        low, high = np.quantile(deltas, [.025, .975])
        rows.append({'issue':name,'control_f1':control,'variant_f1':score(p),'delta_f1':score(p)-control,'ci_low':float(low),'ci_high':float(high),'training_rows':len(C)})
    drift=[]
    for c in num:
        x=A[c].dropna(); t=B[c].dropna()
        if len(x)>1 and len(t)>1:
            r=ks_2samp(x,t); drift.append({'feature':c,'ks':float(r.statistic),'p_raw':float(r.pvalue)})
    profiles = [{'feature':str(c), 'dtype':str(X[c].dtype),
                 'missing_fraction':float(A[c].isna().mean()), 'unique_values':int(A[c].nunique()),
                 'constant':bool(A[c].nunique() <= 1)} for c in X]
    source_rows = X.index[tr][keep].to_numpy()
    findings = [{'row_index':int(source_rows[i]), 'observed_label':str(z.iloc[i]),
                 'suggested_label':str(classes[prob[i].argmax()]),
                 'assigned_probability':float(assigned[i]),
                 'model_confidence':float(prob[i].max()),
                 'suspected_label':bool(suspect[i]), 'anomaly':bool(out[i])}
                for i in np.flatnonzero(suspect | out)]
    dummy=DummyClassifier(strategy='most_frequent').fit(A,u)
    return {'schema_version':2, 'seed':seed, 'classifier':kind, 'runtime_seconds':round(perf_counter()-started,3), 'features':profiles, 'findings':findings, 'confusion_matrix':confusion_matrix(v,pred,labels=sorted(y.unique())).tolist(), 'classes':sorted(y.unique()), 'baseline_f1':baseline,'balanced_accuracy':float(balanced_accuracy_score(v,pred)),'dummy_f1':score(dummy.predict(B)), 'train_rows':len(A),'validation_rows':len(B),'missing_fraction':float(A.isna().mean().mean()),'duplicate_fraction':float(A.duplicated().mean()),'class_counts':u.value_counts().to_dict(),'suspect_fraction':float(suspect.mean()),'anomaly_fraction':float(out.mean()),'impacts':sorted(rows,key=lambda r:r['delta_f1'],reverse=True),'drift':sorted(drift,key=lambda r:r['ks'],reverse=True)}
