"""Read-only inventory of this project's trusted local pickle caches."""
import gc
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
MODE = sys.argv[2]
OUT = Path('/tmp/futures_cache_' + MODE + '.json')

def load(name):
    with (ROOT / 'cache' / name).open('rb') as f:
        return pickle.load(f)

def dump(x):
    OUT.write_text(json.dumps(x, ensure_ascii=False, indent=2, default=str))
    print('SAVED', OUT, flush=True)

def bar_check(df):
    a = df[['open', 'high', 'low', 'close']].to_numpy()
    finite = np.isfinite(a).all(axis=1)
    bad = finite & ((a[:, 1] < a[:, 0]) | (a[:, 1] < a[:, 2]) |
                    (a[:, 1] < a[:, 3]) | (a[:, 2] > a[:, 0]) |
                    (a[:, 2] > a[:, 3]))
    return {'rows': len(df), 'missing_ohlc_rows': int((~finite).sum()),
            'invalid_ohlc_rows': int(bad.sum()),
            'nonpositive_close_rows': int((a[:, 3] <= 0).sum()),
            'duplicate_times': int(df.index.duplicated().sum()),
            'sorted': bool(df.index.is_monotonic_increasing)}

if MODE == 'index':
    pack = load('index_1m.pkl')
    print('LOADED index', flush=True)
    p = pack['panels']; c = p['close']; rows = []
    for v in c:
        s = c[v].dropna()
        d = pd.DataFrame({k:p[k][v].reindex(s.index) for k in ['open','high','low','close']})
        rec = {'code':v, 'start':str(s.index.min()), 'end':str(s.index.max()),
               'minute_rows':len(s), 'close_min':float(s.min()), 'close_max':float(s.max()),
               'first_close':float(s.iloc[0]), 'last_close':float(s.iloc[-1]),
               'ohlc_check':bar_check(d)}
        rows.append(rec)
    result = {'meta':pack.get('meta'), 'fields':{k:{'shape':list(x.shape),
              'dtype':str(x.dtypes.iloc[0])} for k,x in p.items()},
              'duplicate_panel_times':int(c.index.duplicated().sum()), 'varieties':rows}
    print('INDEX', c.shape, 'valid minute cells', sum(x['minute_rows'] for x in rows), flush=True)
    print('INDEX range',c.index.min(),c.index.max(),flush=True)
    dump(result)
elif MODE == 'contracts':
    pack = load('con1m_day.pkl')
    print('LOADED contracts',len(pack),flush=True)
    per = {}; samples = {}; checks = {'rows':0,'missing_ohlc_rows':0,'invalid_ohlc_rows':0,
                  'nonpositive_close_rows':0,'duplicate_times':0,'unsorted_contracts':0}
    patterns = []
    for sym,d in pack.items():
        match = re.fullmatch(r'([a-zA-Z]+)(\d{4})',str(sym))
        if not match: patterns.append(str(sym))
        v = match.group(1).lower() if match else re.sub(r'\d+','',str(sym)).lower()
        r = per.setdefault(v,{'contracts':0,'minute_rows':0,'start':None,'end':None,'examples':[]})
        r['contracts'] += 1; r['minute_rows'] += len(d)
        lo,hi = str(d.index.min()),str(d.index.max())
        r['start'] = min(r['start'],lo) if r['start'] else lo
        r['end'] = max(r['end'],hi) if r['end'] else hi
        if len(r['examples'])<3: r['examples'].append(sym)
        q = bar_check(d)
        for k in checks:
            checks[k] += int(not q['sorted']) if k=='unsorted_contracts' else q[k]
        if sym in ['rb2505','cu2505','m2505','ma2505','ad2603','ps2601','bz2601','op2601']:
            samples[sym]={'rows':len(d),'start':lo,'end':hi,'columns':list(d.columns),
                          'head':d.head(2).reset_index().to_dict('records'),
                          'tail':d.tail(2).reset_index().to_dict('records')}
            day = d.loc['2025-04-01':'2025-04-01 15:00:00']
            day = day[(day.index.hour>=9)&(day.index.hour<=15)]
            if len(day): samples[sym]['2025-04-01_day_last']=day.tail(1).reset_index().to_dict('records')
    result={'contract_count':len(pack),'fields':list(next(iter(pack.values())).columns),
             'varieties':per,'checks':checks,'malformed_symbols':patterns,'samples':samples}
    print('CONTRACT checks',checks,flush=True)
    print('CONTRACT varieties',len(per),'codes',','.join(sorted(per)),flush=True)
    dump(result)
elif MODE == 'aux':
    result = {}
    for name in ['con15.pkl','main2_day.pkl','liquidity_mask.pkl','ttm_day.pkl',
                 'limits_day.pkl','margin_rate.pkl','margin_rate_var.pkl']:
        x=load(name)
        result[name]={'type':type(x).__name__}
        xs = x if isinstance(x,dict) else {'data':x}
        for k,d in xs.items():
            if not isinstance(d,pd.DataFrame):
                result[name][k]={'type':type(d).__name__,'len':len(d)}
                continue
            r={'shape':list(d.shape),'columns':list(d.columns)}
            if isinstance(d.index,pd.DatetimeIndex):
                r.update(start=str(d.index.min()),end=str(d.index.max()),duplicate_times=int(d.index.duplicated().sum()))
            if 'trade_date' in d:
                r.update(start=str(d.trade_date.min()),end=str(d.trade_date.max()))
            if 'symbol' in d:
                r['contracts']=int(d.symbol.nunique())
                if 'trade_date' in d: r['duplicate_symbol_day']=int(d.duplicated(['symbol','trade_date']).sum())
            if name=='con15.pkl' and k=='daily':
                r['variety_count']=int(d.variety.nunique())
                r['close_missing']=int(d.close.isna().sum())
                r['examples_20250401']=d[(d.symbol.isin(['rb2505','cu2505','m2505','ma2505'])) &
                           (d.trade_date==pd.Timestamp('2025-04-01'))].to_dict('records')
            if name=='main2_day.pkl':
                last=d.iloc[-1].dropna()
                r['last_nonnull']=last.to_dict()
                ym=d.index[-1].year%100*12+d.index[-1].month
                stale={s:val for s,val in last.items() if re.fullmatch(r'[A-Za-z]+\d{4}',str(val)) and
                       int(str(val)[-4:-2])*12+int(str(val)[-2:])<ym}
                r['last_expired_month_candidates']=stale
            if name=='liquidity_mask.pkl':
                r['last_pass']=d.columns[d.iloc[-1].astype(bool)].tolist()
            result[name][k]=r
        del x,xs
        gc.collect()
    print('AUX',json.dumps(result,ensure_ascii=False,default=str)[:1200],flush=True)
    dump(result)

# Additional symbol-identity check used in the written findings.
# Run with MODE=symbols; does not modify caches.
if MODE == 'symbols':
    x = load('con15.pkl')['daily']
    z = x[x.variety.str.fullmatch('[A-Z]+')].copy()
    yy = z.symbol.str.extract(r'(\d{2})\d{2}$', expand=False).astype(int) + 2000
    mm = z.symbol.str[-2:].astype(int)
    after = z.trade_date.dt.year * 12 + z.trade_date.dt.month > yy * 12 + mm
    result = {'zhengzhou_rows': len(z), 'zhengzhou_varieties': int(z.variety.nunique()),
              'past_delivery_month_rows': int(after.sum()),
              'past_delivery_month_varieties': int(z.loc[after, 'variety'].nunique()),
              'examples': []}
    for sym in ['ma2505', 'cf2505', 'ta2501', 'rb2505', 'cu2505']:
        g = x[x.symbol == sym]
        result['examples'].append({'symbol': sym, 'rows': len(g),
            'start': str(g.trade_date.min()), 'end': str(g.trade_date.max()),
            'last': g.tail(1).to_dict('records')})
    dump(result)
