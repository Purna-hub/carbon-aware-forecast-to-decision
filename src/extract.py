import sys, pandas as pd
src, out = sys.argv[1], sys.argv[2]
keep = {'UTC time':'t','Demand forecast':'dfc','Demand':'dem','Net generation':'ng','Total interchange':'ti',
        'NG: COL':'coal','NG: NG':'gas','NG: NUC':'nuc','NG: OIL':'oil','NG: WAT':'hydro','NG: SUN':'sun','NG: WND':'wind','NG: BAT':'bat','NG: PS':'ps',
        'CO2 Emissions Intensity for Consumed Electricity':'ci','CO2 Emissions Intensity for Generated Electricity':'ci_gen'}
d = pd.read_excel(src, sheet_name='Published Hourly Data', header=0)
cols = [c for c in keep if c in d.columns]
d = d[cols].rename(columns=keep); d['t'] = pd.to_datetime(d['t'])
d.to_pickle(out); print(src, d.shape, d['ci'].notna().sum(), 'bat', d['bat'].notna().sum() if 'bat' in d else 0, flush=True)
