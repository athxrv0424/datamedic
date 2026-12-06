import pytest
from sklearn.datasets import load_breast_cancer
from engine import prepare,diagnose

def test_report():
    X,y=prepare(load_breast_cancer(as_frame=True).frame,'target'); r=diagnose(X,y)
    assert 0<=r['baseline_f1']<=1
    assert r['train_rows']+r['validation_rows']==len(X)
    assert len(r['impacts'])==5
    assert all(abs(x['delta_f1']-(x['variant_f1']-x['control_f1']))<1e-9 for x in r['impacts'])

def test_invalid():
    with pytest.raises(ValueError): prepare(load_breast_cancer(as_frame=True).frame,'absent')


def test_review_and_uncertainty():
    import numpy as np
    import pandas as pd
    data = load_breast_cancer(as_frame=True).frame
    # Exercise preprocessing with numeric missingness and categorical features.
    data.loc[::9, 'mean radius'] = np.nan
    data['site'] = pd.Series(['north', 'south'] * 285)[:len(data)]
    X, y = prepare(data, 'target')
    r = diagnose(X, y)
    assert sum(map(sum, r['confusion_matrix'])) == r['validation_rows']
    assert len(r['features']) == X.shape[1]
    assert all(x['ci_low'] <= x['ci_high'] for x in r['impacts'])
    assert all(0 <= x['assigned_probability'] <= 1 for x in r['findings'])
    assert all(x['suspected_label'] or x['anomaly'] for x in r['findings'])
    assert all(0 <= x['row_index'] < len(X) for x in r['findings'])
    import json
    json.dumps(r, allow_nan=False)


def test_dashboard():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file('app.py', default_timeout=90).run()
    assert not app.exception
    assert len(app.tabs) == 4
    assert len(app.metric) >= 7
    # A configuration change must hide the old report until recomputed.
    app.selectbox[2].select('forest').run()
    assert not app.exception
    assert any('Inputs have changed' in w.value for w in app.warning)


@pytest.mark.parametrize('separator,has_header', [(';', True), (',', False)])
def test_wine_upload_formats(separator, has_header):
    from io import StringIO
    from sklearn.datasets import load_wine
    from engine import default_target_index, read_dataset_csv

    wine = load_wine(as_frame=True).frame.rename(columns={'target': 'Class'})
    wine = wine[['Class', *wine.columns.drop('Class')]]
    source = StringIO(wine.to_csv(index=False, sep=separator, header=has_header))
    parsed = read_dataset_csv(source, has_header)
    target = parsed.columns[default_target_index(parsed.columns, has_header)]
    X, y = prepare(parsed, target)
    assert X.shape == (178, 13)
    assert y.nunique() == 3
    assert diagnose(X, y)['baseline_f1'] > .8
