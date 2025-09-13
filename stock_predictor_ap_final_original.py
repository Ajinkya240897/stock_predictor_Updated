
# stock_predictor_ap_final_original.py
# Original compact version (unchanged) - kept for preservation.
import streamlit as st, yfinance as yf, pandas as pd, numpy as np, requests
st.set_page_config(page_title="Stock Predictor AP (original)", layout="wide")
st.title("Stock Predictor — AP (original)")
st.markdown("Original preserved app. Use improved app file if you want horizon-aware recommendations.")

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

own = st.checkbox("I own this stock")
purchase = st.text_input("If owned - purchase price (optional)","")

def safef(x):
    try: return float(x)
    except: return np.nan

def resolve(t):
    variants=[t]
    if not t.upper().endswith((".NS",".BO")):
        variants += [t+".NS", t+".BO"]
    for v in variants:
        try:
            tk = yf.Ticker(v)
            info = tk.info or {}
            if info.get("regularMarketPrice") or info.get("previousClose"):
                return tk, info, v
        except: pass
    return None, {}, None

def gbm(S0, logret, days):
    if len(logret)<5: mu=0.0
    else: mu=float(logret.median())
    return S0 * np.exp(mu*days)

def recommend(horizon_type, implied, fund_score, mom_score, val_score, conf, vol_mult):
    if horizon_type=="short":
        buy_th=3; weight = 0.4*mom_score + 0.2*val_score + 0.4*(fund_score/100)
    elif horizon_type=="mid":
        buy_th=8; weight = 0.25*mom_score + 0.35*val_score + 0.4*(fund_score/100)
    else:
        buy_th=12; weight = 0.1*mom_score + 0.5*val_score + 0.4*(fund_score/100)
    eff = (implied or 0.0)*conf*vol_mult
    score = weight*100
    if score>=75 and eff>buy_th*2: return "STRONG BUY"
    if score>=60 and eff>buy_th: return "BUY"
    if score>=50 and eff>buy_th*0.5: return "CAUTIOUS BUY"
    if eff>0 and score>=40: return "HOLD"
    if eff< -8 or score<35: return "SELL / AVOID"
    return "NO CLEAR SIGNAL"

if go:
    if not ticker: st.error("Enter ticker"); st.stop()
    tk,info,variant = resolve(ticker.strip())
    if not info:
        st.error("No data; try TICKER.NS"); st.stop()
    price = info.get("regularMarketPrice") or info.get("previousClose")
    try: price = float(price)
    except: st.error("Price unavailable"); st.stop()

    trailingPE = info.get("trailingPE") or info.get("forwardPE")
    roe = info.get("returnOnEquity"); 
    try: roe = float(roe)*100 if roe is not None else np.nan
    except: roe = np.nan
    de = info.get("debtToEquity"); eps = info.get("epsTrailingTwelveMonths") or info.get("trailingEps")

    try:
        hist = tk.history(period="5y"); close = hist['Close'].dropna(); logret = np.log(close/close.shift(1)).dropna()
    except:
        close = pd.Series(dtype=float); logret = pd.Series(dtype=float)

    mom = 0.5
    try:
        if len(logret)>=21:
            m = float(logret.tail(21).median()); mom = min(1.0,max(0.0,(m+0.02)/0.04))
    except: mom=0.5
    val = 0.5
    try:
        pe = safef(trailingPE)
        if pe>0 and eps:
            val = 0.7 if 5<=pe<=30 else 0.5
    except: val=0.5
    fund_score = 50.0
    try:
        s_roe = min(1.0,max(0.0,(safef(roe)-(-10))/(50-(-10)))) if not np.isnan(safef(roe)) else 0.5
        s_pe = 1.0 - min(1.0,max(0.0,(safef(trailingPE)-5)/(80-5))) if trailingPE else 0.5
        fund_score = (s_roe*0.35 + s_pe*0.25 + 0.4*0.5)*100
    except: fund_score=50.0

    vol_mult = 1.0
    try:
        if len(close)>=21:
            vol = float(np.log(close/close.shift(1)).dropna().rolling(21).std().iloc[-1])
            v = min(0.05,max(0.005,vol))
            vol_mult = 1.0 - (v-0.005)/(0.05-0.005)*0.5
    except: vol_mult=1.0

    horizons = [("3 days",3,"short"),("15 days",15,"short"),("3 months",63,"mid"),("6 months",126,"mid"),("1 year",252,"mid"),("3 years",252*3,"long"),("5 years",252*5,"long")]
    rows = []
    results = []
    for name,days,htype in horizons:
        gbm_val = gbm(price, logret.tail(252) if len(logret)>=252 else logret, days)
        val_anchor = None
        try:
            if eps: val_anchor = safef(eps)*15
        except: val_anchor=None
        final = None
        weights = []
        if val_anchor: weights.append(val_anchor)
        if gbm_val: weights.append(gbm_val)
        if weights: final = sum(weights)/len(weights)
        implied = (final/price -1.0)*100 if final and price>0 else None
        conf = 0.5
        rec = recommend(htype, implied, fund_score, mom, val, conf, vol_mult)
        rows.append({"Horizon":name,"Current":f"₹{price:.2f}","Expected":(f"₹{final:.2f}" if final else "N/A"),"Implied":(f"{implied:.2f}%" if implied else "N/A"),"Recommendation":rec})
        results.append((name,final,implied,rec))
    st.table(pd.DataFrame(rows))
    for name,final,implied,rec in results:
        st.write(f"**{name}** — {rec}")
        st.write("Current:", f"₹{price:.2f}", " Expected:", (f"₹{final:.2f}" if final else "N/A"), " Implied:", (f"{implied:.2f}%" if implied else "N/A"))
