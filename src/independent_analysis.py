"""Independent BDM analysis, written from the raw source without legacy imports.

Run: python -m src.independent_analysis
Only data/raw/customer_churn_business_dataset.csv is an analytical input.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import platform
import time

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import scipy
import sklearn
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/independent'
SOURCE = ROOT / 'data/raw/customer_churn_business_dataset.csv'
SEED = 20261103
BLUE, ORANGE, GREY = '#244B67', '#BF693D', '#89949C'
ALIASES = {'monthly_fee': 'monthly_charges', 'avg_resolution_time': 'resolution_time'}
FIELDS = {
    'customer_id': ('Customer identifier', 'Identifier', 'identifier', 'Audit only'),
    'gender': ('Reported gender category', 'Category', 'categorical', 'Customer context'),
    'age': ('Customer age', 'Years', 'numeric', 'Customer context'),
    'country': ('Unverified country label', 'Category', 'categorical', 'Excluded geography'),
    'city': ('Unverified city label', 'Category', 'categorical', 'Excluded geography'),
    'customer_segment': ('Individual SME or Enterprise', 'Category', 'categorical', 'Customer context'),
    'tenure_months': ('Subscription tenure at snapshot', 'Months', 'numeric', 'PS1 and PS3'),
    'signup_channel': ('Account acquisition channel', 'Category', 'categorical', 'Customer context'),
    'contract_type': ('Monthly Quarterly or Yearly commitment', 'Category', 'categorical', 'Primary hypothesis and PS3'),
    'monthly_logins': ('Monthly login count', 'Logins per source month', 'numeric', 'PS1 and PS3'),
    'weekly_active_days': ('Reported weekly activity', 'Days per source week', 'numeric', 'PS1 and PS3'),
    'avg_session_time': ('Average session duration', 'Unspecified source time units', 'numeric', 'PS1 and PS3'),
    'features_used': ('Number of product features used', 'Count', 'numeric', 'PS1 and PS3'),
    'usage_growth_rate': ('Source usage growth indicator', 'Fraction baseline period unspecified', 'numeric', 'PS1 and PS3'),
    'last_login_days_ago': ('Time since last login', 'Days', 'numeric', 'PS1 and PS3'),
    'monthly_fee': ('Monthly subscription charge', 'Source monetary units currency unspecified', 'numeric', 'PS1 and PS3'),
    'total_revenue': ('Simulated cumulative account revenue', 'Source monetary units', 'numeric', 'Excluded deterministic field'),
    'payment_method': ('Account payment method', 'Category', 'categorical', 'PS1 and PS3'),
    'payment_failures': ('Recorded failed payments', 'Count window unspecified', 'numeric', 'PS1 and PS3'),
    'discount_applied': ('Discount indicator', 'Yes or No', 'categorical', 'PS1 and PS3'),
    'price_increase_last_3m': ('Recent price increase indicator', 'Yes or No over source three months', 'categorical', 'PS1 and PS3'),
    'support_tickets': ('Support tickets', 'Count window unspecified', 'numeric', 'PS2 and PS3'),
    'avg_resolution_time': ('Average support resolution duration', 'Unspecified source time units', 'numeric', 'PS2 and PS3'),
    'complaint_type': ('Complaint category including literal None', 'Category', 'categorical', 'PS2 and PS3'),
    'csat_score': ('Customer satisfaction score', 'Scale 1 to 5', 'numeric', 'PS2 and PS3'),
    'escalations': ('Support escalations', 'Count window unspecified', 'numeric', 'PS2 and PS3'),
    'email_open_rate': ('Email open fraction', 'Fraction window unspecified', 'numeric', 'PS3'),
    'marketing_click_rate': ('Marketing click fraction', 'Fraction window unspecified', 'numeric', 'PS3'),
    'nps_score': ('Source customer recommendation score', 'Scale minus 100 to 100', 'numeric', 'PS3'),
    'survey_response': ('Survey response category', 'Category', 'categorical', 'PS3'),
    'referral_count': ('Recorded referrals', 'Count window unspecified', 'numeric', 'PS3'),
    'churn': ('Rule generated synthetic target label', 'Binary 0 or 1 no dated outcome', 'target', 'Outcome'),
}
EXCLUDED = ['customer_id', 'country', 'city', 'total_revenue', 'support_intensity',
            'revenue_per_month', 'activity_ratio', 'churn']


def save_json(path, value):
    def native(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value, indent=2, default=native, allow_nan=False), encoding='utf-8')


def safe_ratio(numerator, denominator):
    return numerator / denominator.where(denominator.gt(0))


def risk_tiers(probabilities):
    p = np.asarray(probabilities, dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Probabilities must be finite values in [0,1]')
    return np.where(p < .30, 'Low', np.where(p <= .65, 'Medium', 'High'))


def clean_source(path):
    raw = pd.read_csv(path, keep_default_na=False)
    if set(raw.columns) != set(FIELDS):
        raise ValueError('Source schema differs from the documented 32 columns')
    data = raw.copy()
    for c in data.select_dtypes(include=['object', 'str']).columns:
        data[c] = data[c].astype(str).str.strip().replace('', np.nan)
    if data.customer_id.isna().any(): raise ValueError('Blank customer identifiers')
    duplicate_rows = int(data.duplicated().sum())
    data = data.drop_duplicates().copy()
    if data.customer_id.duplicated().any(): raise ValueError('Multiple different observations for a customer')
    numeric = [c for c, v in FIELDS.items() if v[2] in ['numeric', 'target']]
    for c in numeric:
        data[c] = pd.to_numeric(data[c], errors='raise')
        if np.isinf(data[c].dropna()).any(): raise ValueError(f'Infinite values in {c}')
    if data.churn.isna().any() or not data.churn.isin([0, 1]).all() or data.churn.nunique() != 2:
        raise ValueError('Target must contain both binary labels and no missing values')
    data.churn = data.churn.astype(int)
    nonnegative = set(numeric) - {'usage_growth_rate', 'nps_score', 'churn'}
    for c in nonnegative:
        if data[c].lt(0).any(): raise ValueError(f'Negative {c}')
    for c, lo, hi in [('age', 0, 120), ('weekly_active_days', 0, 7), ('csat_score', 1, 5),
                      ('nps_score', -100, 100), ('email_open_rate', 0, 1), ('marketing_click_rate', 0, 1)]:
        if (data[c].notna() & ~data[c].between(lo, hi)).any(): raise ValueError(f'Invalid range {c}')
    missing_count = int(data.isna().sum().sum())
    revenue_identity = int(np.isclose(data.total_revenue, data.monthly_fee * data.tenure_months).sum())
    data = data.rename(columns=ALIASES).reset_index(drop=True)
    data['support_intensity'] = safe_ratio(data.support_tickets, data.tenure_months)
    data['revenue_per_month'] = safe_ratio(data.total_revenue, data.tenure_months)
    data['activity_ratio'] = data.monthly_logins / 30
    audit = pd.DataFrame([
        ['Source rows', len(raw), 'Raw file preserved'],
        ['Source fields', raw.shape[1], '32 documented variables'],
        ['Exact duplicate rows', duplicate_rows, 'Remove exact duplicate rows only'],
        ['Repeated customer IDs after exact deduplication', 0, 'Different repeated observations cause failure'],
        ['Missing source cells after whitespace cleanup', missing_count, 'Training fold imputation available for predictors'],
        ['Literal None complaint category', int(data.complaint_type.eq('None').sum()), 'Retain as a category'],
        ['Zero tenure records', int(data.tenure_months.eq(0).sum()), 'Derived tenure ratios remain undefined'],
        ['Duration populated for zero ticket accounts', int((data.support_tickets.eq(0) & data.resolution_time.notna()).sum()), 'Ticket contact sensitivity analysis'],
        ['Revenue equals charge times tenure', revenue_identity, 'Exclude redundant revenue predictors'],
        ['Final rows', len(data), 'No outlier removal based on outcome'],
    ], columns=['check', 'value', 'decision'])
    return raw, data, audit


def wilson(successes, n):
    if n == 0: return np.nan, np.nan
    z = stats.norm.ppf(.975)
    p = successes / n
    centre = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
    return centre-half, centre+half


def rate_table(data, values, name):
    frame = pd.DataFrame({name: values, 'churn': data.churn})
    table = frame.groupby(name, observed=False, dropna=False).churn.agg(['count', 'sum']).reset_index()
    table = table.rename(columns={'count': 'customers', 'sum': 'label_1'})
    table['rate'] = table.label_1 / table.customers.replace(0, np.nan)
    intervals = [wilson(k, n) for k, n in zip(table.label_1, table.customers)]
    table['ci_low'], table['ci_high'] = zip(*intervals)
    return table


def statistical_tests(data):
    results = []
    for scope, frame in [('All customers', data), ('At least one support ticket', data.loc[data.support_tickets.gt(0)])]:
        a = frame.loc[frame.churn.eq(1), 'resolution_time'].dropna().to_numpy()
        b = frame.loc[frame.churn.eq(0), 'resolution_time'].dropna().to_numpy()
        va, vb = a.var(ddof=1), b.var(ddof=1)
        se2 = va/len(a) + vb/len(b)
        df = se2**2 / ((va/len(a))**2/(len(a)-1) + (vb/len(b))**2/(len(b)-1))
        difference = a.mean() - b.mean()
        t_result = stats.ttest_ind(a, b, equal_var=False)
        half = stats.t.ppf(.975, df) * np.sqrt(se2)
        pooled = np.sqrt(((len(a)-1)*va+(len(b)-1)*vb)/(len(a)+len(b)-2))
        g = (1-3/(4*(len(a)+len(b))-9)) * difference/pooled
        results.append({'test': 'Welch t', 'scope': scope, 'n_1': len(a), 'n_0': len(b),
                        'mean_1': a.mean(), 'mean_0': b.mean(), 'statistic': t_result.statistic,
                        'df': df, 'p_value': t_result.pvalue, 'difference_1_minus_0': difference,
                        'ci_low': difference-half, 'ci_high': difference+half,
                        'effect': g, 'effect_name': 'Hedges g'})
    a = data.loc[data.churn.eq(1), 'resolution_time'].dropna()
    b = data.loc[data.churn.eq(0), 'resolution_time'].dropna()
    u = stats.mannwhitneyu(a, b, alternative='two-sided')
    results.append({'test': 'Mann Whitney U', 'scope': 'All customers', 'n_1': len(a), 'n_0': len(b),
                    'statistic': u.statistic, 'p_value': u.pvalue,
                    'effect': 2*u.statistic/(len(a)*len(b))-1, 'effect_name': 'Rank biserial positive means larger label 1'})
    contingency = pd.crosstab(data.contract_type, data.churn).reindex(columns=[0, 1], fill_value=0)
    chi2, p, df, expected = stats.chi2_contingency(contingency, correction=False)
    results.append({'test': 'Contract chi square', 'scope': 'All customers', 'statistic': chi2,
                    'df': df, 'p_value': p, 'effect': np.sqrt(chi2 / (contingency.to_numpy().sum() * min(np.array(contingency.shape)-1))),
                    'effect_name': 'Cramers V', 'minimum_expected': expected.min()})
    return pd.DataFrame(results), contingency, pd.DataFrame(expected, index=contingency.index, columns=contingency.columns)


def metrics(y, p, threshold):
    label = np.asarray(p) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, label, labels=[0, 1]).ravel()
    return {'threshold': float(threshold), 'precision': precision_score(y, label, zero_division=0),
            'recall': recall_score(y, label), 'f1': f1_score(y, label), 'roc_auc': roc_auc_score(y, p),
            'average_precision': average_precision_score(y, p), 'brier': brier_score_loss(y, p),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}


def choose_threshold(y, probabilities):
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    f2 = 5 * precision[:-1] * recall[:-1] / np.maximum(4*precision[:-1]+recall[:-1], 1e-15)
    # Highest threshold wins an exact F2 tie, reducing the review load.
    return float(thresholds[np.flatnonzero(f2 == f2.max())[-1]])


def capacity_table(y, probabilities, scope):
    order = np.argsort(-np.asarray(probabilities), kind='stable')
    y = np.asarray(y)
    result = []
    for share in [.05, .10, .20, .30]:
        count = int(np.ceil(len(y)*share))
        positives = int(y[order[:count]].sum())
        result.append({'scope': scope, 'review_fraction': share, 'reviewed': count,
                       'positive_labels': positives, 'precision': positives/count,
                       'capture': positives/int(y.sum()), 'lift': (positives/count)/y.mean()})
    return pd.DataFrame(result)


def plot_rates(table, name, title, x_label):
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    values = table.rate.to_numpy(dtype=float)
    lower = values-table.ci_low.to_numpy(dtype=float)
    upper = table.ci_high.to_numpy(dtype=float)-values
    ax.bar(range(len(table)), values*100, color=BLUE, width=.63)
    ax.errorbar(range(len(table)), values*100, yerr=np.vstack([lower, upper])*100,
                fmt='none', color='#36454F', capsize=3, linewidth=1)
    for j, row in table.iterrows():
        if row.customers:
            ax.text(j, row.ci_high*100+.5, f'{row.rate:.1%}\nn={row.customers:,}', ha='center', fontsize=8)
    ax.set_xticks(range(len(table)), table.iloc[:, 0].astype(str))
    ax.set_ylabel('Synthetic label 1 (%)')
    ax.set_xlabel(x_label)
    ax.set_title(title, loc='left', fontsize=11, fontweight='bold', pad=12)
    ax.set_ylim(0, max(15, float(table.ci_high.max())*100+7))
    finish_figure(fig, name)


def finish_figure(fig, name):
    fig.tight_layout()
    fig.savefig(OUT/'figures'/f'{name}.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    started = time.time()
    for directory in ['tables', 'figures', 'scores', 'models', 'qa']:
        (OUT/directory).mkdir(parents=True, exist_ok=True)
    plan = {'seed': SEED, 'input': SOURCE.relative_to(ROOT).as_posix(),
            'input_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            'partitions': 'Stratified 60/20/20 customer split',
            'tuning': 'Three fold training cross validation by average precision',
            'probability_selection': 'Original versus training CV sigmoid; validation Brier score',
            'model_selection': 'Highest validation average precision',
            'threshold': 'Maximum validation F2; highest threshold resolves ties',
            'test': 'Evaluate once after model and threshold decisions are saved',
            'capacity_shares': [.05, .10, .20, .30], 'fixed_tiers': [0.30, 0.65],
            'primary_hypotheses': ['Resolution duration mean equality', 'Contract and label independence'],
            'independence': 'No legacy code, fitted model, table, score or report is read'}
    save_json(OUT/'analysis_plan.json', plan)
    raw, data, audit = clean_source(SOURCE)
    data.to_csv(OUT/'processed_data.csv', index=False)
    audit.to_csv(OUT/'tables/data_audit.csv', index=False)
    dictionary = pd.DataFrame([{'source_field': c, 'analysis_field': ALIASES.get(c,c),
                               'meaning': v[0], 'units': v[1], 'type': v[2], 'purpose': v[3]}
                              for c, v in FIELDS.items()] + [
        {'source_field': 'Derived', 'analysis_field': 'support_intensity', 'meaning': 'Tickets divided by tenure',
         'units': 'Count per tenure month with ticket window unspecified', 'type': 'derived', 'purpose': 'Descriptive only'},
        {'source_field': 'Derived', 'analysis_field': 'revenue_per_month', 'meaning': 'Total revenue divided by tenure',
         'units': 'Source monetary units per tenure month', 'type': 'derived', 'purpose': 'Descriptive only redundant'},
        {'source_field': 'Derived', 'analysis_field': 'activity_ratio', 'meaning': 'Monthly logins divided by 30',
         'units': 'Average logins per assumed 30 day month', 'type': 'derived', 'purpose': 'Descriptive only not active day fraction'}])
    dictionary.to_csv(OUT/'tables/data_dictionary.csv', index=False)
    descriptions = []
    for c in data.select_dtypes(include='number').columns.drop('churn'):
        for label in [0, 1]:
            series = data.loc[data.churn.eq(label), c]
            q1, q3 = series.quantile([.25,.75])
            descriptions.append({'feature': c, 'label': label, 'n': series.count(), 'mean': series.mean(),
                                 'median': series.median(), 'sd': series.std(), 'q1': q1, 'q3': q3,
                                 'iqr': q3-q1, 'min': series.min(), 'max': series.max()})
    pd.DataFrame(descriptions).to_csv(OUT/'tables/descriptive_statistics.csv', index=False)
    groups = {
        'login_band': pd.cut(data.monthly_logins, [-np.inf,9,19,29,np.inf], labels=['0-9','10-19','20-29','30+']),
        'tenure_band': pd.cut(data.tenure_months, [0,6,12,24,36,np.inf], labels=['1-6','7-12','13-24','25-36','37+'], include_lowest=True),
        'usage_change': pd.cut(data.usage_growth_rate, [-np.inf,-1e-12,1e-12,np.inf], labels=['Decline','Unchanged','Growth']),
        'support_band': pd.cut(data.support_tickets, [-1,0,1,np.inf], labels=['0','1','2+']),
        'payment_failures_band': pd.cut(data.payment_failures, [-1,0,1,np.inf], labels=['0','1','2+']),
        'csat_band': pd.cut(data.csat_score, [0,2,3,5], labels=['1-2','3','4-5']),
        'monthly_charges': data.monthly_charges,
        'price_increase_last_3m': data.price_increase_last_3m,
        'contract_type': data.contract_type,
        'customer_segment': data.customer_segment,
    }
    rates = {}
    for name, values in groups.items():
        rates[name] = rate_table(data, values, name)
        rates[name].to_csv(OUT/'tables'/f'{name}_rates.csv', index=False)
    early = data.loc[data.tenure_months.le(6)]
    rate_table(early, early.price_increase_last_3m, 'price_increase_last_3m').to_csv(OUT/'tables/early_tenure_price_rates.csv', index=False)
    tests, contingency, expected = statistical_tests(data)
    tests.to_csv(OUT/'tables/hypothesis_tests.csv', index=False)
    contingency.to_csv(OUT/'tables/contract_contingency.csv')
    expected.to_csv(OUT/'tables/contract_expected.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.grid':False,'axes.labelcolor':'#33434D'})
    for key, filename, title, label in [
        ('login_band','01_login','Lower engagement accompanies more positive labels','Monthly login band'),
        ('tenure_band','02_tenure','Short tenure has the highest label proportion','Tenure in months'),
        ('payment_failures_band','03_payment','Payment failures identify a useful review group','Recorded payment failures'),
        ('csat_band','04_csat','Satisfaction groups differ in synthetic label prevalence','CSAT score'),
        ('monthly_charges','05_charges','Price levels alone show limited separation','Monthly charge in source units'),
        ('contract_type','06_contract','Contract differences are small relative to uncertainty','Contract duration'),
    ]: plot_rates(rates[key],filename,title,label)
    fig, ax = plt.subplots(figsize=(7.2,3.7))
    ax.boxplot([data.loc[data.churn.eq(i),'resolution_time'] for i in [0,1]],tick_labels=['Label 0','Label 1'],
               patch_artist=True, boxprops={'facecolor':'#D3DFE7'}, flierprops={'markersize':2})
    ax.set_ylabel('Resolution duration in source time units')
    ax.set_title('Support duration distributions overlap',loc='left',fontweight='bold',pad=12)
    finish_figure(fig,'07_support')
    print('Source audit, descriptive statistics and hypothesis tests rebuilt.',flush=True)

    train, rest = train_test_split(np.arange(len(data)), test_size=.4, stratify=data.churn, random_state=SEED)
    validation, test = train_test_split(rest, test_size=.5, stratify=data.churn.iloc[rest], random_state=SEED+1)
    split_names = np.full(len(data),'',dtype=object)
    for name, indices in [('train',train),('validation',validation),('test',test)]: split_names[indices] = name
    pd.DataFrame({'customer_id':data.customer_id,'label':data.churn,'split':split_names}).to_csv(OUT/'tables/split_assignments.csv',index=False)
    features = [c for c in data.columns if c not in EXCLUDED]
    numeric = data[features].select_dtypes(include='number').columns.tolist()
    categorical = [c for c in features if c not in numeric]
    def make_preprocessor(scale):
        steps = [('impute',SimpleImputer(strategy='median'))]
        if scale: steps.append(('scale',StandardScaler()))
        return ColumnTransformer([
            ('numeric',Pipeline(steps),numeric),
            ('categorical',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),
                                     ('onehot',OneHotEncoder(handle_unknown='ignore'))]),categorical)])
    cv = StratifiedKFold(3,shuffle=True,random_state=SEED+2)
    model_specs = [
        ('Logistic Regression',Pipeline([('prepare',make_preprocessor(True)),('model',LogisticRegression(max_iter=2500,random_state=SEED))]),
         {'model__C':[.1,1,10]}),
        ('Random Forest',Pipeline([('prepare',make_preprocessor(False)),('model',RandomForestClassifier(n_estimators=250,random_state=SEED,n_jobs=1))]),
         {'model__max_depth':[10,None],'model__min_samples_leaf':[2,8]})]
    x, y = data[features],data.churn
    fitted, probability_versions, decisions, validation_results, cv_results = {}, {}, {}, [], []
    for name, pipeline, grid in model_specs:
        search = GridSearchCV(pipeline,grid,scoring='average_precision',cv=cv,n_jobs=1,refit=True)
        search.fit(x.iloc[train],y.iloc[train])
        original = search.best_estimator_
        sigmoid = CalibratedClassifierCV(clone(original),method='sigmoid',cv=cv,n_jobs=1)
        sigmoid.fit(x.iloc[train],y.iloc[train])
        p_raw = original.predict_proba(x.iloc[validation])[:,1]
        p_sigmoid = sigmoid.predict_proba(x.iloc[validation])[:,1]
        use_sigmoid = brier_score_loss(y.iloc[validation],p_sigmoid) < brier_score_loss(y.iloc[validation],p_raw)
        fitted[name] = sigmoid if use_sigmoid else original
        p = p_sigmoid if use_sigmoid else p_raw
        threshold = choose_threshold(y.iloc[validation],p)
        decisions[name] = {'best_params':search.best_params_, 'training_cv_ap':search.best_score_,
                           'probability_version':'sigmoid' if use_sigmoid else 'original',
                           'validation_raw_brier':brier_score_loss(y.iloc[validation],p_raw),
                           'validation_sigmoid_brier':brier_score_loss(y.iloc[validation],p_sigmoid),
                           'threshold':threshold}
        validation_results.append({'model':name,**metrics(y.iloc[validation],p,threshold)})
        probability_versions[name] = p
        for params, mean, sd in zip(search.cv_results_['params'],search.cv_results_['mean_test_score'],search.cv_results_['std_test_score']):
            cv_results.append({'model':name,'parameters':json.dumps(params,sort_keys=True),'mean_ap':mean,'sd_ap':sd})
        joblib.dump(fitted[name],OUT/'models'/f"{name.lower().replace(' ','_')}.joblib")
        print(f'{name} refitted; validation AP {average_precision_score(y.iloc[validation],p):.4f}.',flush=True)
    validation_table = pd.DataFrame(validation_results)
    selected = validation_table.loc[validation_table.average_precision.idxmax(),'model']
    frozen = {'selected_model':selected, 'selection_basis':'Validation average precision', 'models':decisions,
              'features':features,'excluded':EXCLUDED,'seed':SEED,'source_sha256':plan['input_sha256']}
    save_json(OUT/'model_decisions.json',frozen)  # Persist decisions before any test evaluation.
    validation_table.to_csv(OUT/'tables/validation_metrics.csv',index=False)
    pd.DataFrame(cv_results).to_csv(OUT/'tables/cross_validation.csv',index=False)
    artifact = {'model':fitted[selected],'features':features,'threshold':decisions[selected]['threshold'],
                'selected_model':selected,'aliases':ALIASES,'scope':'Synthetic snapshot label scoring; future timing unverified'}
    joblib.dump(artifact,OUT/'models/selected_model.joblib')
    baseline = DummyClassifier(strategy='prior').fit(x.iloc[train],y.iloc[train])
    test_probabilities = {name:model.predict_proba(x.iloc[test])[:,1] for name,model in fitted.items()}
    test_probabilities['Prevalence baseline'] = baseline.predict_proba(x.iloc[test])[:,1]
    test_results = pd.DataFrame([{'model':name,**metrics(y.iloc[test],p,decisions[name]['threshold'] if name in decisions else .5)}
                                 for name,p in test_probabilities.items()])
    test_results.to_csv(OUT/'tables/test_metrics.csv',index=False)
    pd.DataFrame({'customer_id':data.customer_id.iloc[test].to_numpy(),'actual_churn':y.iloc[test].to_numpy(),
                  **test_probabilities}).to_csv(OUT/'scores/test_predictions.csv',index=False)
    selected_p = test_probabilities[selected]
    threshold = decisions[selected]['threshold']
    scored = pd.DataFrame({'customer_id':data.customer_id.iloc[test].to_numpy(),
                           'predicted_probability':selected_p,'risk_tier':risk_tiers(selected_p),
                           'flag_at_validation_threshold':(selected_p>=threshold).astype(int),
                           'actual_churn':y.iloc[test].to_numpy(),'split':'test'})
    scored['review_action'] = np.where(scored.risk_tier.eq('Low'),'Routine monitoring',
                             np.where(scored.risk_tier.eq('Medium'),'Review account context','Priority contextual review'))
    scored.to_csv(OUT/'scores/heldout_customer_scores.csv',index=False)
    tier_rows = []
    for tier in ['Low','Medium','High']:
        subset = scored.loc[scored.risk_tier.eq(tier)]
        tier_rows.append({'tier':tier,'customers':len(subset),'label_1':int(subset.actual_churn.sum()),
                          'label_rate':subset.actual_churn.mean(),'mean_probability':subset.predicted_probability.mean()})
    pd.DataFrame(tier_rows).to_csv(OUT/'tables/risk_tiers.csv',index=False)
    capacities = pd.concat([capacity_table(y.iloc[validation],probability_versions[selected],'validation'),
                            capacity_table(y.iloc[test],selected_p,'test')],ignore_index=True)
    capacities.to_csv(OUT/'tables/capacity_review.csv',index=False)
    boot = []
    rng = np.random.default_rng(SEED+3)
    yt = y.iloc[test].to_numpy()
    for _ in range(1000):
        ix = rng.integers(0,len(test),len(test))
        if np.unique(yt[ix]).size==2: boot.append(metrics(yt[ix],selected_p[ix],threshold))
    selected_metrics = test_results.set_index('model').loc[selected].to_dict()
    intervals = []
    for name in ['precision','recall','f1','roc_auc','average_precision','brier']:
        low,high = np.quantile([row[name] for row in boot],[.025,.975])
        intervals.append({'metric':name,'estimate':selected_metrics[name],'ci_low':low,'ci_high':high})
    pd.DataFrame(intervals).to_csv(OUT/'tables/test_uncertainty.csv',index=False)
    importance = permutation_importance(fitted[selected],x.iloc[validation],y.iloc[validation],
                                        scoring='average_precision',n_repeats=5,random_state=SEED+4,n_jobs=1)
    importance_table = pd.DataFrame({'feature':features,'mean_ap_loss':importance.importances_mean,
                                    'sd_ap_loss':importance.importances_std}).sort_values('mean_ap_loss',ascending=False)
    importance_table.to_csv(OUT/'tables/permutation_importance.csv',index=False)
    infer_fields = ['monthly_logins','usage_growth_rate','monthly_charges','tenure_months',
                    'payment_failures','support_tickets','resolution_time','csat_score']
    design = sm.add_constant(data.iloc[train][infer_fields].astype(float))
    glm = sm.GLM(y.iloc[train],design,family=sm.families.Binomial()).fit(cov_type='HC3')
    ci = glm.conf_int()
    odds = pd.DataFrame({'feature':infer_fields,'odds_ratio':np.exp(glm.params[infer_fields]),
                         'ci_low':np.exp(ci.loc[infer_fields,0]),'ci_high':np.exp(ci.loc[infer_fields,1]),
                         'p_value':glm.pvalues[infer_fields]}).reset_index(drop=True)
    odds.to_csv(OUT/'tables/adjusted_associations.csv',index=False)

    fig, axes = plt.subplots(1,2,figsize=(9,3.8))
    for name,p in test_probabilities.items():
        color = BLUE if name=='Logistic Regression' else ORANGE if name=='Random Forest' else GREY
        if name != 'Prevalence baseline':
            fpr,tpr,_ = roc_curve(yt,p)
            axes[0].plot(fpr,tpr,color=color,label=f'{name} AUC {roc_auc_score(yt,p):.3f}')
            pr,re,_ = precision_recall_curve(yt,p)
            axes[1].plot(re,pr,color=color,label=f'{name} AP {average_precision_score(yt,p):.3f}')
    axes[0].plot([0,1],[0,1],'--',color=GREY,linewidth=1)
    axes[1].axhline(yt.mean(),color=GREY,linestyle='--',label=f'Prevalence {yt.mean():.1%}')
    for ax in axes: ax.set_xlim(0,1); ax.set_ylim(0,1.02); ax.legend(fontsize=7,loc='best')
    axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title='Discrimination on untouched test data')
    axes[1].set(xlabel='Recall',ylabel='Precision',title='Positive label retrieval')
    finish_figure(fig,'08_model_curves')
    fig, ax = plt.subplots(figsize=(5,3.5))
    matrix = confusion_matrix(yt,selected_p>=threshold)
    ax.imshow(matrix,cmap='Blues')
    for (i,j),v in np.ndenumerate(matrix): ax.text(j,i,f'{v:,}',ha='center',va='center',fontsize=14,color='white' if v>matrix.max()/2 else '#203341')
    ax.set_xticks([0,1],['Predict 0','Predict 1']); ax.set_yticks([0,1],['Actual 0','Actual 1'])
    ax.set_title(f'{selected} at validation threshold {threshold:.4f}',fontsize=10,pad=12)
    finish_figure(fig,'09_confusion')
    fig, ax = plt.subplots(figsize=(6.7,3.6))
    calibration_rows = []
    for name in ['Logistic Regression','Random Forest']:
        observed,predicted = calibration_curve(yt,test_probabilities[name],n_bins=8,strategy='quantile')
        ax.plot(predicted,observed,'o-',color=BLUE if name=='Logistic Regression' else ORANGE,label=name,markersize=4)
        calibration_rows.extend({'model':name,'mean_prediction':p,'observed_rate':o} for p,o in zip(predicted,observed))
    ax.plot([0,1],[0,1],'--',color=GREY,linewidth=1)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted probability',ylabel='Observed synthetic label proportion',title='Probability reliability in eight quantile groups')
    ax.legend(fontsize=8)
    finish_figure(fig,'10_calibration')
    pd.DataFrame(calibration_rows).to_csv(OUT/'tables/calibration.csv',index=False)
    fig, ax = plt.subplots(figsize=(7.2,3.8))
    top = importance_table.head(10).iloc[::-1]
    ax.barh(top.feature.str.replace('_',' '),top.mean_ap_loss,color=BLUE)
    ax.axvline(0,color=GREY,linewidth=.8)
    ax.set(xlabel='Validation average precision lost when feature is shuffled',title='Validation permutation importance')
    finish_figure(fig,'11_importance')
    fig, ax = plt.subplots(figsize=(6.8,3.6))
    ct = capacities.loc[capacities.scope.eq('test')]
    ax.plot(np.r_[0,ct.review_fraction,1]*100,np.r_[0,ct.capture,1]*100,'o-',color=BLUE,label='Selected model')
    ax.plot([0,100],[0,100],'--',color=GREY,label='Random review reference')
    ax.set(xlabel='Test accounts reviewed (%)',ylabel='Positive test labels captured (%)',xlim=(0,100),ylim=(0,100),title='Account ranking and review capacity')
    ax.legend(fontsize=8)
    finish_figure(fig,'12_capacity')
    numeric_corr = data.select_dtypes(include='number').corr()['churn'].drop('churn').sort_values()
    numeric_corr.to_csv(OUT/'tables/target_correlations.csv',header=['pearson_r'])
    top_corr = numeric_corr.abs().nlargest(11).index.tolist()+['churn']
    corr = data[top_corr].corr()
    fig,ax = plt.subplots(figsize=(7.2,5.0))
    picture = ax.imshow(corr,cmap='RdBu_r',vmin=-1,vmax=1)
    names = [n.replace('_',' ') for n in top_corr]
    ax.set_xticks(range(len(names)),names,rotation=50,ha='right',fontsize=7)
    ax.set_yticks(range(len(names)),names,fontsize=7)
    fig.colorbar(picture,ax=ax,shrink=.75,label='Pearson correlation')
    ax.set_title('Exploratory correlations among numerical snapshot fields',fontsize=10,pad=12)
    finish_figure(fig,'13_correlations')
    summary = {'run_date':'2026-11-03','seed':SEED,'raw_sha256':plan['input_sha256'],
               'records':len(data),'source_columns':raw.shape[1],'processed_columns':data.shape[1],
               'label_1':int(data.churn.sum()),'label_rate':data.churn.mean(),
               'selected_model':selected,'selected_metrics':selected_metrics,
               'test_records':len(test),'test_positives':int(yt.sum()),
               'train_records':len(train),'validation_records':len(validation),
               'tier_counts':scored.risk_tier.value_counts().reindex(['Low','Medium','High'],fill_value=0).to_dict(),
               'test_capacity':ct.to_dict(orient='records'),
               'versions':{'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,
                           'scipy':scipy.__version__,'sklearn':sklearn.__version__},
               'elapsed_seconds':round(time.time()-started,2)}
    save_json(OUT/'summary.json',summary)
    payload_tables = {}
    for p in (OUT/'tables').glob('*.csv'):
        table = pd.read_csv(p,keep_default_na=False)
        payload_tables[p.stem] = {'columns':table.columns.tolist(),'data':table.values.tolist()}
    # Direct Python values retain small p-values; no pandas JSON precision truncation.
    payload = {'summary':summary,'tables':payload_tables,'data':{'columns':data.columns.tolist(),
               'data':data.astype(object).where(data.notna(),None).values.tolist()},
               'scores':{'columns':scored.columns.tolist(),'data':scored.values.tolist()}}
    save_json(OUT/'workbook_payload.json',payload)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
