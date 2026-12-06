"""DataMedic's local, interactive dataset diagnosis workbench."""
import hashlib
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import load_breast_cancer, load_wine

from engine import default_target_index, diagnose, prepare, read_dataset_csv

st.set_page_config(page_title='DataMedic', layout='wide')
st.markdown('''<style>
.block-container {padding-top:3rem;max-width:1320px;}
h1,h2,h3 {letter-spacing:-.025em;}
[data-testid="stSidebar"] {border-right:1px solid #d8d5cb;}
[data-testid="stMetric"] {background:#fffdf8;border:1px solid #d8d5cb;border-top:3px solid #843d30;border-radius:4px;padding:14px 16px;}
[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;font-size:2rem;}
[data-testid="stMetricLabel"] {color:#524f47;}
.workspace-header {border-bottom:1px solid #d8d5cb;margin-bottom:16px;padding-bottom:16px;}
.workspace-header h1 {color:#242822;font-size:clamp(2rem,5vw,3.25rem);line-height:1.1;margin:0 0 8px;font-family:Georgia,serif;font-weight:500;}
.workspace-header p {color:#524f47;margin:0;font-size:1rem;}
</style>''', unsafe_allow_html=True)

COLORS = ['#335849', '#843d30', '#8c6b3c', '#4e6177']

def chart(fig):
    fig.update_layout(template='plotly_white', paper_bgcolor='rgba(0,0,0,0)',
                      plot_bgcolor='rgba(0,0,0,0)', font=dict(family='Arial',color='#3c4037'),
                      margin=dict(l=10,r=20,t=30,b=20), colorway=COLORS)
    fig.update_xaxes(gridcolor='#e3dfd5')
    fig.update_yaxes(gridcolor='#e3dfd5')
    st.plotly_chart(fig, theme=None, config={'displaylogo': False})

@st.cache_data(show_spinner=False)
def run(data, target, seed, kind):
    X,y = prepare(data,target)
    return diagnose(X,y,seed,kind)

with st.sidebar:
    st.markdown('## DataMedic')
    st.caption('Run configuration')
    st.divider()
    source=st.selectbox('Workspace dataset',['Breast cancer · demo','Wine classification · demo','Upload a CSV'])
    uploaded=st.file_uploader('CSV file · up to 10 MB',type=['csv']) if source=='Upload a CSV' else None
    has_header = st.checkbox('First row contains column names', value=True) if uploaded is not None else True
    st.caption('The app processes uploads on the server running DataMedic.')

st.markdown('''<header class="workspace-header">
<h1>Dataset diagnostics</h1>
<p>Compare data fixes on the same validation set and review flagged rows.</p>
</header>''', unsafe_allow_html=True)

try:
    if source=='Upload a CSV':
        if uploaded is None:
            st.info('Choose a CSV in the sidebar to open your workspace.'); st.stop()
        if uploaded.size > 10*1024*1024: raise ValueError('File exceeds the 10 MB limit.')
        df=read_dataset_csv(uploaded, has_header)
        name=uploaded.name
    else:
        df=(load_wine if source.startswith('Wine') else load_breast_cancer)(as_frame=True).frame
        name='Wine classification' if source.startswith('Wine') else 'Breast cancer classification'
    if df.empty or not len(df.columns): raise ValueError('The dataset is empty.')
    with st.sidebar:
        target=st.selectbox('Classification target',df.columns,index=default_target_index(df.columns, has_header))
        if uploaded is not None:
            st.caption(f'{len(df):,} rows · {df[target].nunique():,} distinct target values')
        kind=st.selectbox('Model',['logistic','forest'],format_func=lambda x: {'logistic':'Logistic regression','forest':'Random forest'}[x])
        seed=st.number_input('Reproducibility seed',min_value=0,max_value=99999,value=42)
        launch=st.button('Run diagnosis ↗',type='primary',width='stretch')
        st.divider()
        st.caption('VALIDATION PROTOCOL')
        st.markdown('75% training / 25% validation\n\nDuplicate-aware partitions\n\n3-fold out-of-fold label scoring\n\n150 paired bootstrap resamples')
    signature=hashlib.sha256(pd.util.hash_pandas_object(df,index=True).values.tobytes()+str((list(df.columns),target,kind,seed)).encode()).hexdigest()
    st.caption(f'WORKSPACE / {name.upper()}')
    if launch or ('report' not in st.session_state and source != 'Upload a CSV'):
        with st.spinner('Fitting models, testing interventions, and estimating uncertainty…'):
            st.session_state.report=run(df,target,int(seed),kind)
            st.session_state.signature=signature
    if 'report' not in st.session_state:
        st.dataframe(df.head(20),width='stretch')
        st.info('Select a target and run diagnosis to generate your report.'); st.stop()
    if st.session_state.signature != signature:
        st.warning('Inputs have changed. Run diagnosis to update the report.')
        st.dataframe(df.head(10),width='stretch'); st.stop()
    r=st.session_state.report
    best=max(r['impacts'],key=lambda x:x['delta_f1'])
    a,b,c,d=st.columns(4)
    a.metric('Baseline macro F1',f"{r['baseline_f1']:.3f}",f"{r['baseline_f1']-r['dummy_f1']:+.3f} vs dummy")
    b.metric('Best measured change',f"{best['delta_f1']*100:+.2f} pp")
    c.metric('Training missingness',f"{r['missing_fraction']:.1%}")
    d.metric('Rows evaluated',f"{r['train_rows']+r['validation_rows']:,}")
    st.caption(f"{r['train_rows']:,} training · {r['validation_rows']:,} validation · {len(r['features'])} features · {r['runtime_seconds']:.1f}s · seed {seed}")
    overview,quality,review,method=st.tabs(['Interventions','Dataset','Row review','Methods & exports'])
    with overview:
        st.subheader('Intervention results')
        st.caption('Change in macro F1 against each intervention’s control. Error bars show paired bootstrap 95% intervals on validation rows.')
        impacts=pd.DataFrame(r['impacts']).sort_values('delta_f1')
        fig=go.Figure(go.Bar(x=impacts.delta_f1*100,y=impacts.issue,orientation='h',
            marker_color=['#335849' if x>0 else '#843d30' if x<0 else '#77756b' for x in impacts.delta_f1],
            error_x=dict(type='data',symmetric=False,array=(impacts.ci_high-impacts.delta_f1)*100,arrayminus=(impacts.delta_f1-impacts.ci_low)*100),
            hovertemplate='%{y}<br>Δ macro F1: %{x:.2f} pp<extra></extra>'))
        fig.update_layout(height=350,xaxis_title='Change in macro F1 (percentage points)')
        fig.add_vline(x=0,line_color='#718496',line_dash='dot'); chart(fig)
        if best['ci_low']>0:
            st.success(f"Priority to investigate: {best['issue']}. Improvement remains positive across its bootstrap interval.")
        else:
            st.info('No intervention has a clearly positive bootstrap interval. Keep the baseline and inspect findings before making changes.')
        st.dataframe(pd.DataFrame(r['impacts']),hide_index=True,width='stretch')
        left,right=st.columns(2)
        with left:
            st.subheader('Class balance · training')
            counts=pd.DataFrame({'Class':list(r['class_counts']), 'Rows':list(r['class_counts'].values())})
            chart(px.bar(counts,x='Class',y='Rows',color_discrete_sequence=COLORS))
        with right:
            st.subheader('Validation confusion matrix')
            fig=px.imshow(r['confusion_matrix'],x=r['classes'],y=r['classes'],text_auto=True,
                          color_continuous_scale=['#f5f2e7','#a6b7a5','#335849'],labels=dict(x='Predicted label',y='Observed label',color='Rows'))
            fig.update_xaxes(type='category'); fig.update_yaxes(type='category'); chart(fig)
    with quality:
        st.subheader('Feature quality inventory')
        profiles=pd.DataFrame(r['features'])
        st.dataframe(profiles,hide_index=True,width='stretch')
        lft,rgt=st.columns(2)
        with lft:
            st.subheader('Missingness by feature')
            missing=profiles.sort_values('missing_fraction',ascending=False).head(15)
            chart(px.bar(missing,x='missing_fraction',y='feature',orientation='h',color_discrete_sequence=COLORS))
        with rgt:
            st.subheader('Exploratory partition shift')
            st.caption('KS statistics compare numeric features across train and validation. Raw p-values are unadjusted; these are exploratory checks.')
            st.dataframe(pd.DataFrame(r['drift']),hide_index=True,width='stretch')
        with st.expander('Source data preview'):
            st.dataframe(df.head(100),width='stretch')
    with review:
        st.subheader('Rows flagged for review')
        st.caption('Candidates come from unique training feature rows. Row indices are zero-based positions after dropping missing targets, not original CSV line numbers. Suggested labels are model predictions, not corrections.')
        a,b,c=st.columns(3)
        a.metric('Suspected labels',f"{r['suspect_fraction']:.1%}")
        b.metric('Anomaly candidates',f"{r['anomaly_fraction']:.1%}")
        c.metric('Duplicate training rows',f"{r['duplicate_fraction']:.1%}")
        findings=pd.DataFrame(r['findings'])
        if findings.empty: st.success('No row review candidates detected.')
        else:
            mode=st.radio('Show candidates',['All','Suspected labels','Anomalies'],horizontal=True)
            shown=findings if mode=='All' else findings[findings['suspected_label' if mode=='Suspected labels' else 'anomaly']]
            st.dataframe(shown,hide_index=True,width='stretch')
            st.download_button('Download review queue · CSV',findings.to_csv(index=False),'datamedic-review.csv','text/csv')
    with method:
        st.subheader('Validation methods')
        st.markdown('''Exact feature duplicates stay in the same partition. Preprocessing fits training data only. Label candidates use three-fold out-of-fold probabilities on deduplicated training rows; no labels are automatically replaced.

Filtering interventions use a deduplicated control. Missing-value experiments compare mean and median imputation. Isolation Forest flags approximately 5% of numeric training rows by design; this is not an estimate of real-world anomaly prevalence.

Bootstrap intervals resample validation rows within classes with fixed fitted models. They do not capture training variability or adjust for testing several interventions. Shared validation results guide exploration; reserve an independent test set before selecting or publishing a final model.

The breast cancer demo is a public machine-learning dataset, for demonstration only. This tool is not a clinical system.''')
        st.download_button('Download full report · JSON',json.dumps(r,indent=2),'datamedic-report.json','application/json',type='primary')
        st.download_button('Download intervention results · CSV',pd.DataFrame(r['impacts']).to_csv(index=False),'datamedic-interventions.csv','text/csv')
except (ValueError,TypeError,pd.errors.ParserError,UnicodeDecodeError) as exc:
    st.error(str(exc))
