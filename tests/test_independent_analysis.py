import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import fbeta_score

from src.independent_analysis import (SOURCE, clean_source, risk_tiers, safe_ratio,
                                      statistical_tests, choose_threshold, capacity_table)


def test_tier_endpoints_are_inclusive_only_where_specified():
    assert risk_tiers([0,.299999,.3,.65,.650001,1]).tolist()==['Low','Low','Medium','Medium','High','High']


@pytest.mark.parametrize('bad',[-.01,1.01,np.nan,np.inf])
def test_invalid_probability_is_rejected(bad):
    with pytest.raises(ValueError): risk_tiers([bad])


def test_zero_tenure_remains_undefined():
    result=safe_ratio(pd.Series([4.,1.,0.]),pd.Series([2.,0.,0.]))
    assert result.iloc[0]==2 and result.iloc[1:].isna().all()


def test_source_categories_aliases_and_derived_values():
    raw,clean,audit=clean_source(SOURCE)
    assert raw.shape==(10000,32) and clean.shape==(10000,35)
    assert clean.complaint_type.eq('None').sum()==raw.complaint_type.eq('None').sum()==2045
    assert clean.complaint_type.isna().sum()==0
    np.testing.assert_array_equal(raw.monthly_fee,clean.monthly_charges)
    np.testing.assert_array_equal(raw.avg_resolution_time,clean.resolution_time)
    np.testing.assert_allclose(clean.activity_ratio,raw.monthly_logins/30)
    assert int(audit.loc[audit.check.eq('Missing source cells after whitespace cleanup'),'value'].iloc[0])==0


def test_distinct_duplicate_observation_is_rejected(monkeypatch):
    raw=pd.read_csv(SOURCE,keep_default_na=False).head(5)
    raw.loc[1,'customer_id']=raw.loc[0,'customer_id']
    monkeypatch.setattr(pd,'read_csv',lambda *args,**kwargs:raw.copy())
    with pytest.raises(ValueError,match='Multiple different observations'): clean_source('unused.csv')


def test_invalid_target_is_rejected(monkeypatch):
    raw=pd.read_csv(SOURCE,keep_default_na=False).head(10)
    raw.loc[0,'churn']=2
    monkeypatch.setattr(pd,'read_csv',lambda *args,**kwargs:raw.copy())
    with pytest.raises(ValueError,match='binary'): clean_source('unused.csv')


def test_primary_statistics_match_direct_scipy_calculation():
    _,clean,_=clean_source(SOURCE)
    results,contingency,_=statistical_tests(clean)
    t=stats.ttest_ind(clean.loc[clean.churn.eq(1),'resolution_time'],clean.loc[clean.churn.eq(0),'resolution_time'],equal_var=False)
    chi=stats.chi2_contingency(contingency,correction=False)
    assert np.isclose(results.iloc[0].statistic,t.statistic)
    assert np.isclose(results.iloc[0].p_value,t.pvalue)
    assert np.isclose(results.iloc[3].p_value,chi.pvalue)


def test_f2_threshold_matches_exhaustive_candidates():
    y=np.array([0,1,0,1,0,1,0,0])
    p=np.array([.1,.1,.3,.4,.2,.5,.6,.01])
    candidates=np.unique(p)
    values=[fbeta_score(y,p>=t,beta=2) for t in candidates]
    expected=candidates[np.flatnonzero(np.isclose(values,np.max(values)))[-1]]
    assert choose_threshold(y,p)==expected


def test_capacity_ranking_uses_stable_ties_and_correct_denominator():
    result=capacity_table(np.array([1,0,1,0,0,0,0,0,0,0]),np.array([.9,.9,.8,.7,.6,.5,.4,.3,.2,.1]),'test')
    top=result.loc[result.review_fraction.eq(.1)].iloc[0]
    assert top.reviewed==1 and top.positive_labels==1 and top.capture==.5 and top.lift==5
