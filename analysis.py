"""Cross-asset regime reconstruction. Run from repository root."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TICKERS = ['SPY','EFA','EEM','TLT','GLD','HYG','DBC']

def features(prices):
    r = prices.sort_index().pct_change(fill_method=None).dropna()
    # 21-day volatility averaged across assets; smoothed cross-sectional dispersion.
    f = pd.DataFrame({'volatility':r.rolling(21).std().mean(axis=1)*np.sqrt(252),
                      'dispersion':r.std(axis=1).rolling(21).mean()*np.sqrt(252)})
    # Independent observable proxy: next 21 sessions' SPY drawdown from today's close.
    wealth = prices['SPY'].sort_index()
    future = pd.concat([wealth.shift(-k)/wealth-1 for k in range(1,22)],axis=1)
    target = future.min(axis=1,skipna=False).le(-.05).where(future.notna().all(axis=1))
    return f.dropna(),target

def filter_states(model, X):
    """Forward recursion only; no smoothed posteriors or Viterbi hindsight."""
    e=np.column_stack([multivariate_normal.logpdf(X,mean=m,cov=c) for m,c in zip(model.means_,model.covars_)])
    trans=np.log(np.maximum(model.transmat_,1e-300))
    a=np.log(np.maximum(model.startprob_,1e-300))+e[0]
    a-=logsumexp(a); out=[np.exp(a)]
    for row in e[1:]:
        a=row+logsumexp(a[:,None]+trans,axis=0); a-=logsumexp(a); out.append(np.exp(a))
    return np.array(out)

def main():
    from hmmlearn.hmm import GaussianHMM
    p=argparse.ArgumentParser(); p.add_argument('--prices',help='Optional CSV with Date and ticker columns'); args=p.parse_args()
    if args.prices:
        prices=pd.read_csv(args.prices,index_col='Date',parse_dates=True)[TICKERS]
    else:
        import yfinance as yf
        prices=yf.download(TICKERS,start='2007-01-01',end='2026-01-01',auto_adjust=True,progress=False)['Close'][TICKERS]
    prices=prices.dropna().sort_index(); assert prices.index.is_unique and (prices>0).all().all()
    f,target=features(prices); train=f.index<'2019-01-01'; test=f.index>='2019-01-01'
    if train.sum()<250 or test.sum()<250: raise ValueError('Insufficient observations')
    scaler=StandardScaler().fit(f.loc[train]); X=scaler.transform(f)
    models=[GaussianHMM(n_components=3,covariance_type='diag',n_iter=300,tol=1e-4,random_state=s,min_covar=1e-4).fit(X[train]) for s in range(5)]
    model=max(models,key=lambda m:m.score(X[train])); order=np.argsort(model.means_[:,0]); prob=filter_states(model,X)[:,order]
    out=f.copy(); out[['low_probability','medium_probability','high_probability']]=prob
    out['regime']=np.array(['low','medium','high'])[prob.argmax(axis=1)]
    out['future_stress']=target.reindex(f.index); out['sample']=np.where(train,'train','test')
    eligible=out.loc[test].dropna(subset=['future_stress']); y=eligible.future_stress.astype(int)
    rows=[]
    for label,score in [('HMM high-volatility probability',eligible.high_probability),('Rolling volatility baseline',eligible.volatility),('Dispersion baseline',eligible.dispersion)]:
        rows.append({'model':label,'roc_auc':roc_auc_score(y,score),'average_precision':average_precision_score(y,score),'test_n':len(y),'event_rate':y.mean()})
    metrics=pd.DataFrame(rows); dest=Path('results'); dest.mkdir(exist_ok=True)
    metrics.to_csv(dest/'metrics.csv',index=False)
    out.groupby(['sample','regime'])[['volatility','dispersion']].agg(['mean','count']).to_csv(dest/'regime_summary.csv')
    pd.DataFrame(model.transmat_[np.ix_(order,order)],index=['low','medium','high'],columns=['low','medium','high']).to_csv(dest/'transition_matrix.csv')
    fig,ax=plt.subplots(figsize=(11,4)); ax.plot(out.loc[test].index,out.loc[test,'high_probability'],lw=.7); ax.set(title='Filtered high-volatility regime probability | held-out period',ylabel='Probability',ylim=(0,1)); fig.tight_layout(); fig.savefig(dest/'regime_probability.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); ax.barh(metrics.model,metrics.roc_auc); ax.axvline(.5,ls='--'); ax.set(xlim=(0,1),xlabel='ROC-AUC',title='Forward stress-event discrimination'); fig.tight_layout(); fig.savefig(dest/'model_comparison.png',dpi=180); plt.close(fig)
    print(metrics.to_string(index=False)); print('Training fit convergence flag:',model.monitor_.converged)

if __name__=='__main__': main()
