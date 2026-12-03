"""Build and execute verification of the freshly computed BDM analysis."""
from pathlib import Path
import json
import os
import sys
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]
md=nbformat.v4.new_markdown_cell
code=nbformat.v4.new_code_cell
cells=[
md('''# Customer retention analysis from the original source

Harshwardhan Prabhakar | 22f3003027 | BDM Capstone | 3 November 2026

This notebook checks the independently rebuilt analysis. The source is synthetic and CloudPulse is the proposal case context. No legacy fitted models or tables are inputs. The full rebuild command trains the models; the cells below independently check the saved evidence and score fresh rows.'''),
code('''from pathlib import Path
import sys, json, hashlib, subprocess
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score, brier_score_loss, confusion_matrix
from IPython.display import display, Image
ROOT=Path.cwd()
if not (ROOT/'src').exists(): ROOT=ROOT.parent
assert (ROOT/'src/independent_analysis.py').exists()
sys.path.insert(0,str(ROOT))
from src.independent_analysis import clean_source, risk_tiers, capacity_table
OUT=ROOT/'outputs/independent'
REBUILD=False
if REBUILD:
    subprocess.run([sys.executable,'-m','src.independent_analysis'],cwd=ROOT,check=True)
summary=json.loads((OUT/'summary.json').read_text())
decisions=json.loads((OUT/'model_decisions.json').read_text())
def table(name): return pd.read_csv(OUT/'tables'/f'{name}.csv')
def figure(name): display(Image(filename=str(OUT/'figures'/f'{name}.png'),width=780))
print('Independent run:',summary['run_date'],'seed:',summary['seed'])
print('No legacy analytical output is read by this notebook.')'''),
md('## Source integrity and cleaning\nThe source is preserved and verified against a fresh version-1 download. Literal `None` complaints remain categories. Resolution-duration units and currency are unspecified.'),
code('''source=ROOT/'data/raw/customer_churn_business_dataset.csv'
raw,data,audit=clean_source(source)
assert hashlib.sha256(source.read_bytes()).hexdigest()==summary['raw_sha256']
verification=json.loads((ROOT/'references/requirements/source_verification.json').read_text())
assert verification['local_matches_remote'] and verification['csv_sha256']==summary['raw_sha256']
assert raw.shape==(10000,32) and data.shape==(10000,35)
assert data.customer_id.is_unique and data.complaint_type.eq('None').sum()==2045
display(audit)
display(data[['customer_id','monthly_charges','resolution_time','support_intensity','revenue_per_month','activity_ratio']].head())
display(data.churn.value_counts().rename_axis('label').to_frame('customers'))'''),
md('## Descriptive evidence for the business questions\nRates use explicit group denominators. Short tenure is a snapshot comparison, not a six-month cancellation probability. Usage decline and price increases are reported even when they do not support the proposal mechanisms.'),
code('''display(table('descriptive_statistics'))
for name in ['login_band_rates','tenure_band_rates','usage_change_rates','price_increase_last_3m_rates','payment_failures_band_rates','csat_band_rates']:
    print(name)
    display(table(name))
figure('01_login')
figure('02_tenure')
figure('05_charges')'''),
md('## Independent hypothesis recalculation with SciPy\nWelch tests mean equality without assuming equal variances. Contract chi-square tests independence. Non-significance does not prove equality or independence.'),
code('''saved=table('hypothesis_tests')
a=data.loc[data.churn.eq(1),'resolution_time']
b=data.loc[data.churn.eq(0),'resolution_time']
welch=stats.ttest_ind(a,b,equal_var=False)
assert np.isclose(welch.statistic,saved.iloc[0].statistic)
assert np.isclose(welch.pvalue,saved.iloc[0].p_value)
contacts=data.loc[data.support_tickets.gt(0)]
sensitivity=stats.ttest_ind(contacts.loc[contacts.churn.eq(1),'resolution_time'],contacts.loc[contacts.churn.eq(0),'resolution_time'],equal_var=False)
assert np.isclose(sensitivity.pvalue,saved.iloc[1].p_value)
contingency=pd.crosstab(data.contract_type,data.churn).reindex(columns=[0,1])
chi2,pvalue,df,expected=stats.chi2_contingency(contingency,correction=False)
assert np.isclose(pvalue,saved.iloc[3].p_value)
display(saved)
display(contingency)
print('Minimum expected contract count:',expected.min())
figure('07_support')'''),
md('## Partition and target audit\nFixed stratified train/validation/test partitions are disjoint. Tuning is confined to training folds. Validation chooses the probability version, model and F2 threshold; test data are used only after those decisions are saved.'),
code('''splits=table('split_assignments')
assert splits.customer_id.is_unique
assert splits.split.value_counts().to_dict()=={'train':6000,'validation':2000,'test':2000}
assert set(splits.customer_id)==set(raw.customer_id)
assert np.array_equal(splits.label,raw.set_index('customer_id').loc[splits.customer_id,'churn'])
display(splits.groupby('split').agg(customers=('customer_id','count'),positive_labels=('label','sum')))
display(table('cross_validation'))
display(table('validation_metrics'))
display(decisions)'''),
md('## Recompute test metrics from the frozen probabilities\nThe selected model must follow validation average precision. Test metrics and confusion counts are recalculated below rather than trusted as report text.'),
code('''validation=table('validation_metrics')
assert validation.loc[validation.average_precision.idxmax(),'model']==decisions['selected_model']
predictions=pd.read_csv(OUT/'scores/test_predictions.csv')
assert set(predictions.customer_id)==set(splits.loc[splits.split.eq('test'),'customer_id'])
assert np.array_equal(predictions.actual_churn,raw.set_index('customer_id').loc[predictions.customer_id,'churn'])
metrics=table('test_metrics')
for row in metrics.to_dict(orient='records'):
    y=predictions.actual_churn
    p=predictions[row['model']]
    flags=p>=row['threshold']
    measured={'precision':precision_score(y,flags,zero_division=0),'recall':recall_score(y,flags),'f1':f1_score(y,flags),'roc_auc':roc_auc_score(y,p),'average_precision':average_precision_score(y,p),'brier':brier_score_loss(y,p)}
    assert all(np.isclose(value,row[key],atol=1e-12,rtol=0) for key,value in measured.items())
    assert confusion_matrix(y,flags).ravel().tolist()==[row[key] for key in ['tn','fp','fn','tp']]
display(metrics)
display(table('test_uncertainty'))
figure('08_model_curves')
figure('09_confusion')
figure('10_calibration')'''),
md('## Fresh scoring from the newly fitted artifact\nThe following cell loads the new selected model, takes source rows for 25 test customers, and recomputes their probabilities. This also checks alignment and feature definitions.'),
code('''import joblib
artifact=joblib.load(OUT/'models/selected_model.joblib')
assert artifact['selected_model']==summary['selected_model']
sample=data.set_index('customer_id').loc[predictions.customer_id.iloc[:25]]
fresh=artifact['model'].predict_proba(sample[artifact['features']])[:,1]
expected=predictions[artifact['selected_model']].iloc[:25].to_numpy()
np.testing.assert_allclose(fresh,expected,rtol=0,atol=1e-12)
print('Fresh predictions match all 25 saved held-out probabilities.')'''),
md('## Tiers and review capacity\nThe proposal cutoffs are retained exactly. Capacity review is a retrospective ranking analysis at prespecified 5%, 10%, 20% and 30% shares. It does not estimate intervention success.'),
code('''scores=pd.read_csv(OUT/'scores/heldout_customer_scores.csv')
assert risk_tiers([.299999,.3,.65,.650001]).tolist()==['Low','Medium','Medium','High']
assert np.array_equal(scores.risk_tier,risk_tiers(scores.predicted_probability))
assert np.array_equal(scores.flag_at_validation_threshold,(scores.predicted_probability>=summary['selected_metrics']['threshold']).astype(int))
observed=scores.risk_tier.value_counts().reindex(['Low','Medium','High'],fill_value=0).to_dict()
assert observed==summary['tier_counts']
recomputed=capacity_table(scores.actual_churn,scores.predicted_probability,'test')
saved=table('capacity_review').query('scope == "test"').reset_index(drop=True)
for c in ['review_fraction','reviewed','positive_labels','precision','capture','lift']:
    np.testing.assert_allclose(recomputed[c],saved[c],rtol=0,atol=1e-12)
display(table('risk_tiers'))
display(saved)
display(scores.sort_values('predicted_probability',ascending=False).head(10))
figure('12_capacity')'''),
md('## Importance and adjusted associations\nPermutation importance is measured on validation data. The separate eight-variable GLM is fitted to training customers with robust standard errors. Both describe associations in synthetic data, not causal intervention effects.'),
code('''display(table('permutation_importance'))
display(table('adjusted_associations'))
figure('11_importance')
figure('13_correlations')'''),
md('## Conclusions\nEarly account engagement, low satisfaction and repeated payment failures justify contextual investigation. The anticipated price-increase and support-delay mechanisms are not established. Validate predictor timing and performance on real dated records before attempting a controlled retention pilot.\n\nThe report acknowledges AI assistance. The candidate remains responsible for reviewing the evidence and complying with the course policy.'),
code('''m=summary['selected_metrics']
print('Selected model:',summary['selected_model'])
print(f"Test ROC-AUC {m['roc_auc']:.3f}; precision {m['precision']:.1%}; recall {m['recall']:.1%}.")
print('Fixed tier counts:',summary['tier_counts'])
print('All source, hypothesis, split, metric, fresh-score and capacity checks completed.')''')
]
notebook=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'BDM independent analysis','language':'python','name':'bdm-independent'},'language_info':{'name':'python','version':sys.version.split()[0]}})
jupyter=ROOT/'tmp/independent_jupyter'
kernel=jupyter/'kernels/bdm-independent'
kernel.mkdir(parents=True,exist_ok=True)
(kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'BDM independent analysis','language':'python'}),encoding='utf-8')
os.environ['JUPYTER_PATH']=str(jupyter)
os.environ['JUPYTER_RUNTIME_DIR']=str(jupyter/'runtime')
(jupyter/'runtime').mkdir(exist_ok=True)
client=NotebookClient(notebook,timeout=300,kernel_name='bdm-independent',resources={'metadata':{'path':str(ROOT)}})
client.execute()
target=ROOT/'notebooks/churn_analysis.ipynb'
nbformat.write(notebook,target)
print('Executed',sum(c.cell_type=='code' for c in notebook.cells),'code cells with no errors:',target)
