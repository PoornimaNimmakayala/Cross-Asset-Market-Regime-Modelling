"""Pre-specified HMM exposure overlay; execute beside analysis.py."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM
from analysis import TICKERS, features, filter_states
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

END='2026-12-01'
COST=.001 # 10 bps per dollar of one-way turnover

def simulate(r, weight, cost=COST):
    # At each close rebalance for the next close-to-close return. Weight for
    # today's return was decided using information through two closes ago.
    w=np.asarray(weight,float); rr=np.asarray(r,float)
    prev=np.r_[0., w[:-1]*(1+rr[:-1])/(1+w[:-1]*rr[:-1])]
    turnover=np.abs(w-prev)
    return pd.Series((1-cost*turnover)*(1+w*rr)-1,index=r.index),turnover

def stats(r,t):
    wealth=np.r_[1.,(1+r).cumprod().to_numpy()]
    dd=wealth/np.maximum.accumulate(wealth)-1
    vol=r.std()*np.sqrt(252)
    return dict(days=len(r),total_return=wealth[-1]-1,annual_return=wealth[-1]**(252/len(r))-1,annual_volatility=vol,sharpe_zero_cash=r.mean()*252/vol if vol else np.nan,max_drawdown=-dd.min(),turnover=t.sum())

def main():
    p=argparse.ArgumentParser(); p.add_argument('--prices'); a=p.parse_args()
    if a.prices: prices=pd.read_csv(a.prices,index_col='Date',parse_dates=True)[TICKERS]
    else:
        import yfinance as yf
        prices=yf.download(TICKERS,start='2007-01-01',end=END,auto_adjust=True,progress=False)['Close'][TICKERS]
    prices=prices.sort_index().dropna(); prices=prices.loc[prices.index<END]
    assert prices.index.is_unique and (prices>0).all().all()
    f,_=features(prices); train=f.index<'2019-01-01'
    if train.sum()<250: raise ValueError('Insufficient training data')
    scaler=StandardScaler().fit(f.loc[train]); X=scaler.transform(f)
    models=[GaussianHMM(n_components=3,covariance_type='diag',n_iter=300,tol=1e-4,random_state=s,min_covar=1e-4).fit(X[train]) for s in range(5)]
    model=max(models,key=lambda m:m.score(X[train])); high=np.argmax(model.means_[:,0]); prob=pd.Series(filter_states(model,X)[:,high],index=f.index)
    # Fixed rule, not optimized to hit any drawdown target.
    exposure=(1-.5*prob).shift(2)
    r=prices.SPY.pct_change(fill_method=None).reindex(f.index)
    data=pd.DataFrame({'return':r,'exposure':exposure}).dropna()
    dev=data.loc['2019':'2025']; final=data.loc['2026':]
    if len(dev)<250: raise ValueError('Insufficient exploratory period')
    matched=dev.exposure.mean()
    out=Path('overlay_results'); out.mkdir(exist_ok=True); rows=[]; comparisons=[]
    for label,d in [('2019-2025 exploratory',dev),('2026 prospective-design holdout',final)]:
        if len(d)<60:
            print(label,': insufficient data; no results reported'); continue
        curves={}; result={}
        for name,w in [('Passive SPY',np.ones(len(d))),('Constant 75% SPY',np.full(len(d),.75)),('Constant matched exposure',np.full(len(d),matched)),('HMM overlay',d.exposure)]:
            ret,t=simulate(d['return'],w); result[name]=stats(ret,t); curves[name]=(1+ret).cumprod(); rows.append(dict(period=label,model=name,mean_exposure=np.mean(w),**result[name]))
        for name in ['Passive SPY','Constant 75% SPY','Constant matched exposure']:
            base=result[name]['max_drawdown']; overlay=result['HMM overlay']['max_drawdown']; comparisons.append(dict(period=label,benchmark=name,relative_drawdown_reduction_pct=100*(1-overlay/base) if base else np.nan))
        fig,ax=plt.subplots(figsize=(10,4)); pd.DataFrame(curves).plot(ax=ax); ax.set(title=label+' | net cumulative wealth',ylabel='Growth of $1'); fig.tight_layout(); fig.savefig(out/('wealth_'+str(d.index[0].year)+'.png'),dpi=160); plt.close(fig)
    metrics=pd.DataFrame(rows); comp=pd.DataFrame(comparisons); metrics.to_csv(out/'overlay_metrics.csv',index=False); comp.to_csv(out/'drawdown_comparison.csv',index=False)
    print(metrics.to_string(index=False)); print(comp.to_string(index=False)); print('Data end:',prices.index[-1].date()); print('Training convergence flag:',model.monitor_.converged)
    print('Cash return assumed zero; no leverage; entry cost included; no terminal liquidation. 2026 is a new evaluation period, not a verified prospective trading record.')

if __name__=='__main__': main()
