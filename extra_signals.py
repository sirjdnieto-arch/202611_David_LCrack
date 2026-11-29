"""Python adaptations: Andean © alexgrover; NW Envelope © LuxAlgo.
CC BY-NC-SA 4.0 https://creativecommons.org/licenses/by-nc-sa/4.0/
Changes: pandas outputs, closed-bar events, non-repainting NW endpoint only.
"""
import numpy as np
import pandas as pd

SIGNAL_LABELS = {
    'DIV_ALCISTA':'🟠 Divergencia', 'CUNA_ROTA':'▲ Cuña',
    'ANDEAN_COMPRA':'🟢 Andean compra', 'ANDEAN_VENTA':'🔴 Andean venta',
    'RSI_COMPRA':'🟢 RSI sale <30', 'RSI_VENTA':'🔴 RSI sale >70',
    'NW_COMPRA':'🟢 NW compra', 'NW_VENTA':'🔴 NW venta', 'PSM_AA':'🟣 AA',
}

def cross_up(a,b):
    return (a>b)&(a.shift(1)<= (b.shift(1) if isinstance(b,pd.Series) else b))

def cross_down(a,b):
    return (a<b)&(a.shift(1)>= (b.shift(1) if isinstance(b,pd.Series) else b))

def andean(df,length=50,signal_length=9):
    c=df.Close.to_numpy(float); o=df.Open.to_numpy(float)
    bull=np.zeros(len(c)); bear=np.zeros(len(c)); alpha=2/(length+1)
    if not len(c): return pd.DataFrame(index=df.index,columns=['bull','bear','signal'])
    up1=dn1=c[0]; up2=dn2=c[0]**2
    for i in range(1,len(c)):
        up1=max(c[i],o[i],up1-(up1-c[i])*alpha)
        up2=max(c[i]**2,o[i]**2,up2-(up2-c[i]**2)*alpha)
        dn1=min(c[i],o[i],dn1+(c[i]-dn1)*alpha)
        dn2=min(c[i]**2,o[i]**2,dn2+(c[i]**2-dn2)*alpha)
        bull[i]=np.sqrt(max(0,dn2-dn1**2)); bear[i]=np.sqrt(max(0,up2-up1**2))
    out=pd.DataFrame({'bull':bull,'bear':bear},index=df.index)
    out['signal']=out[['bull','bear']].max(axis=1).ewm(span=signal_length,adjust=False).mean()
    out['buy']=cross_down(out.bear,out.signal); out['sell']=cross_up(out.bear,out.signal)
    return out

def nadaraya(df,bandwidth=8.,mult=3.):
    # LuxAlgo endpoint: 500 lags, then SMA(abs(error),499).
    # First complete envelope at index 997 (998 input bars).
    c=df.Close.to_numpy(float); out=np.full(len(c),np.nan)
    w=np.exp(-np.arange(500,dtype=float)**2/(2*bandwidth**2)); w/=w.sum()
    if len(c)>=500: out[499:]=np.convolve(c,w,mode='valid')
    mid=pd.Series(out,index=df.index)
    mae=(df.Close-mid).abs().rolling(499,min_periods=499).mean()*mult
    r=pd.DataFrame({'mid':mid,'upper':mid+mae,'lower':mid-mae})
    r['buy']=cross_down(df.Close,r.lower); r['sell']=cross_up(df.Close,r.upper)
    return r

def closed_daily(df,ticker,now=None):
    now=pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    now=now.tz_localize('UTC') if now.tzinfo is None else now.tz_convert('UTC')
    today=now.date(); allow=now.hour>=23 and not ticker.endswith('-USD')
    return df.loc[[x.date()<today or (allow and x.date()==today) for x in df.index]].copy()
