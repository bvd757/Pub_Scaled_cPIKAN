import json,sys,time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(sys.argv[1])
def render():
 d=json.loads((out/'nightly_report.json').read_text());now=d.get('stopped_unix',time.time());elapsed=max(0,int(now-d['started_unix']));remaining=max(0,int(d['deadline_unix']-now))
 fig,axs=plt.subplots(1,2,figsize=(12,5))
 for r in d['runs'].values():
  c=r['config'];label=f"a={c['alpha']:g} L0={c['L0']:.2g} L1={c['L1']:.2g} s={r['seed']}"
  for ax,k in zip(axs,['loss','relative_l2']):ax.semilogy([x['seconds'] for x in r['history']],[x[k] for x in r['history']],alpha=.6,label=label);ax.set(xlabel='Optimization seconds',ylabel=k);ax.grid(alpha=.2)
 fig.tight_layout();fig.savefig(out/'curve.tmp.png',dpi=130);plt.close(fig);(out/'curve.tmp.png').replace(out/'curve.png')
 def clock(n):return f'{n//3600:02}:{n//60%60:02}:{n%60:02}'
 text=f'<html><head><meta http-equiv="refresh" content="10"></head><body><h2>Nightly tuning: {d["status"]}</h2><p>Phase: {d.get("phase", "initializing")} | Elapsed: {clock(elapsed)} | Time left: {clock(remaining)}</p><img width="100%" src="curve.png?t={time.time()}"><table><tr><th>alpha / L0 / L1</th><th>Seed</th><th>Status</th><th>Seconds</th><th>Loss</th><th>L2</th><th>Reused</th></tr>'
 for r in d['runs'].values():
  if not r['history']:continue
  x=r['history'][-1];c=r['config'];text+=f'<tr><td>{c["alpha"]:g} / {c["L0"]:.5g} / {c["L1"]:.5g}</td><td>{r["seed"]}</td><td>{r["status"]}</td><td>{x["seconds"]:.1f}</td><td>{x["loss"]:.5g}</td><td>{x["relative_l2"]:.5g}</td><td>{bool(r.get("reused_from"))}</td></tr>'
 (out/'dashboard.html').write_text(text+'</table></body></html>')
while True:
 render()
 if '--once' in sys.argv:break
 time.sleep(10)
