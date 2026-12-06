import json
import numpy as np
from sklearn.datasets import load_breast_cancer,load_wine
from engine import prepare,diagnose

def run():
    results=[]
    for loader in (load_breast_cancer,load_wine):
        df=loader(as_frame=True).frame
        for seed in (42,43,44):
            for rate in (0,.1,.2):
                X,y=prepare(df,'target'); rng=np.random.default_rng(seed)
                # Corrupt training partition only; preserve held-out labels.
                from sklearn.model_selection import train_test_split
                import pandas as pd
                g=pd.util.hash_pandas_object(X,index=False)
                train,_=train_test_split(g.drop_duplicates().to_numpy(),test_size=.25,random_state=seed)
                eligible=np.flatnonzero(g.isin(train)); idx=rng.choice(eligible,int(rate*len(eligible)),replace=False)
                classes=sorted(y.unique())
                for i in idx: y.iloc[i]=rng.choice([c for c in classes if c!=y.iloc[i]])
                r=diagnose(X,y,seed); results.append({'dataset':loader.__name__,'seed':seed,'injected_train_label_noise':rate,**r})
    return results
if __name__=='__main__':
    with open('benchmark_results.json','w') as f: json.dump(run(),f,indent=2)
