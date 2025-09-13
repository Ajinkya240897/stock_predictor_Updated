
# stock_predictor_ap_final_improved.py
"""Improved app - horizon-aware recommendations, better hold guidance.
This file is additive and does NOT modify the original file.
Deploy this file instead of the original if you want improved logic.
"""
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import requests

st.set_page_config(page_title="Stock Predictor AP (improved)", layout="wide")
st.title("Stock Predictor — AP (improved)")
st.markdown("Use this improved file for horizon-aware recommendations. Original preserved as stock_predictor_ap_final_original.py.")

c1,c2,c3 = st.columns([3,2,1])
with c1:
    ticker = st.text_input("Ticker", value="TCS")
with c2:
    default = ""
    try: default = st.secrets.get("FMP_API_KEY","")
    except: default=""
    fmp = st.text_input("FMP API Key (optional)", value=default, type="password")
with c3:
    go = st.button("Analyze")

def tofloat(x):
    try: return float(x)
    except: return np.nan

def resolve(t):
    variants=[t]
    if not t.upper().endswith(('.NS','.BO')): variants += [t+'.NS', t+'.BO']
    for v in variants:
        try:
            tk = yf.Ticker(v); info = tk.info or {}
            if info.get('regularMarketPrice') or info.get('previousClose'): return tk, info, v
        except: pass
    return None, {}, None

def score_fundamentals(info, tk, fmp_key):
    trailingPE = info.get('trailingPE') or info.get('forwardPE')
    roe = info.get('returnOnEquity'); eps = info.get('epsTrailingTwelveMonths') or info.get('trailingEps')
    try: roe = float(roe)*100 if roe is not None else np.nan
    except: roe = np.nan
    # net cagr simple
    net_cagr = np.nan
    try:
        fin = tk.financials
        if isinstance(fin, pd.DataFrame) and fin.shape[0]>0:
            idx = fin.index[0]; s = fin.loc[idx].dropna(); vals=list(s.values)
            if len(vals)>=2:
                last = float(vals[0]); prev=float(vals[1])
                if prev!=0: net_cagr = ((last/prev)-1.0)*100.0
    except: net_cagr = np.nan
    # simple normalized score
    def norm(v,vmin,vmax): 
        try:
            if v is None or (isinstance(v,float) and np.isnan(v)): return 0.5
            return min(1.0,max(0.0,(v-vmin)/(vmax-vmin)))
        except: return 0.5
    s_roe = norm(roe,-10,50); s_pe = 1.0 - norm(tofloat(trailingPE),5,80); s_cagr = norm(net_cagr,-50,100)
    fund_score = (s_roe*0.4 + s_pe*0.3 + s_cagr*0.3)*100
    return fund_score, trailingPE, roe, eps, net_cagr

def gbm(S0, logret, days):
    if len(logret)<5: mu=0.0
    else: mu=float(logret.median()); return S0*np.exp(mu*days)

def recommend(h_type, implied, fund_score, mom, val, conf, vol_mult):
    if h_type=='short':
        combined = 0.5*mom + 0.1*val + 0.4*(fund_score/100); buy_th=3
    elif h_type=='mid':
        combined = 0.25*mom + 0.35*val + 0.4*(fund_score/100); buy_th=8
    else:
        combined = 0.1*mom + 0.5*val + 0.4*(fund_score/100); buy_th=12
    eff = (implied or 0.0)*conf*vol_mult; score = combined*100
    if score>=75 and eff>buy_th*2: return 'STRONG BUY', 'High fundamentals and momentum', True
    if score>=60 and eff>buy_th: return 'BUY', 'Good fundamentals and expected upside', True
    if score>=50 and eff>buy_th*0.5: return 'CAUTIOUS BUY', 'Moderate fundamentals', True
    if eff>0 and score>=40: return 'HOLD', 'Neutral fundamentals', False
    if eff < -8 or score<35: return 'SELL / AVOID', 'Weak fundamentals or negative return', False
    return 'NO CLEAR SIGNAL','Mixed', False

if go:
    if not ticker: st.error('Enter ticker'); st.stop()
    tk,info,variant = resolve(ticker.strip())
    if not info: st.error('No data found'); st.stop()
    price = info.get('regularMarketPrice') or info.get('previousClose')
    try: price = float(price)
    except: st.error('Price unavailable'); st.stop()
    # history
    try: hist = tk.history(period='5y'); close = hist['Close'].dropna(); logret = np.log(close/close.shift(1)).dropna()
    except: close = pd.Series(dtype=float); logret = pd.Series(dtype=float)
    fund_score, trailingPE, roe, eps, net_cagr = score_fundamentals(info, tk, fmp)
    # simple momentum & valuation
    mom = 0.5
    try:
        if len(logret)>=21: m=float(logret.tail(21).median()); mom = min(1.0,max(0.0,(m+0.02)/0.04))
    except: mom=0.5
    val = 0.5
    try:
        pe = tofloat(trailingPE)
        if pe>0 and eps: val = 0.7 if 5<=pe<=30 else 0.5
    except: val=0.5
    vol_mult = 1.0
    try:
        if len(close)>=21:
            vol = float(np.log(close/close.shift(1)).dropna().rolling(21).std().iloc[-1])
            v = min(0.05,max(0.005,vol)); vol_mult = 1.0 - (v-0.005)/(0.05-0.005)*0.5
    except: vol_mult=1.0
    horizons = [('3 days',3,'short'),('15 days',15,'short'),('3 months',63,'mid'),('6 months',126,'mid'),('1 year',252,'mid'),('3 years',252*3,'long'),('5 years',252*5,'long')]
    rows=[]
    for name,days,ht in horizons:
        gbm_val = gbm(price, logret.tail(252) if len(logret)>=252 else logret, days)
        val_anchor = None
        try: 
            if eps: val_anchor = tofloat(eps)*15
        except: val_anchor=None
        choices=[] 
        if val_anchor: choices.append(val_anchor)
        if gbm_val: choices.append(gbm_val)
        final = None
        if choices: final = sum(choices)/len(choices)
        implied = (final/price -1.0)*100 if final and price>0 else None
        conf = 0.5
        rec, expl, actionable = recommend(ht, implied, fund_score, mom, val, conf, vol_mult)
        hold = {'short':1,'mid':6,'long':36}[ht]
        rows.append({'Horizon':name,'Current':f'₹{price:.2f}','Expected':(f'₹{final:.2f}' if final else 'N/A'),'Implied':(f'{implied:.2f}%' if implied else 'N/A'),'Recommendation':rec,'HoldMonths':hold})
    st.table(pd.DataFrame(rows))
    for r in rows:
        st.write(f"**{r['Horizon']}** — {r['Recommendation']} | Hold months: {r['HoldMonths']}")
