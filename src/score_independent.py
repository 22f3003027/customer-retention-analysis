"""Score a compatible CSV using the independently trained snapshot classifier."""
from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd
from .independent_analysis import ALIASES, FIELDS, OUT, risk_tiers


def score_data(data,artifact):
    data=data.rename(columns=ALIASES).copy()
    if data.columns.duplicated().any(): raise ValueError('Both an original and aliased name were supplied')
    required=set(artifact['features'])|{'customer_id'}
    missing=required-set(data.columns)
    if missing: raise ValueError('Missing required fields: '+', '.join(sorted(missing)))
    for c in data.select_dtypes(include=['object','str']).columns:
        data[c]=data[c].astype(str).str.strip().replace('',np.nan)
    if data.customer_id.isna().any() or data.customer_id.duplicated().any():
        raise ValueError('Customer IDs must be nonblank and unique')
    numeric=[ALIASES.get(c,c) for c,v in FIELDS.items() if v[2]=='numeric']
    for c in set(numeric)&set(artifact['features']):
        data[c]=pd.to_numeric(data[c],errors='raise')
        if np.isinf(data[c].dropna()).any(): raise ValueError(f'Infinite predictor {c}')
    probability=artifact['model'].predict_proba(data[artifact['features']])[:,1]
    return pd.DataFrame({'customer_id':data.customer_id.to_numpy(),'predicted_probability':probability,
                         'risk_tier':risk_tiers(probability),
                         'flag_at_validation_threshold':(probability>=artifact['threshold']).astype(int),
                         'model':artifact['selected_model'],'scope':artifact['scope']})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_csv',type=Path)
    parser.add_argument('output_csv',type=Path)
    parser.add_argument('--model',type=Path,default=OUT/'models/selected_model.joblib')
    args=parser.parse_args()
    artifact=joblib.load(args.model)
    result=score_data(pd.read_csv(args.input_csv,keep_default_na=False),artifact)
    args.output_csv.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(args.output_csv,index=False)
    print(f'Scored {len(result):,} compatible snapshots.')


if __name__=='__main__': main()
