"""Independent CPU renderer. Open dashboard.html as a local file in Windows."""
import argparse
import html
import json
import math
import os
from pathlib import Path
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(out):
    source=out/'tuning_report.json'
    if not source.exists(): return
    report=json.loads(source.read_text())
    trials=report.get('trials',{})
    available=[(key,t) for key,t in trials.items() if t.get('history')]
    available.sort(key=lambda pair: pair[1]['history'][-1]['train_loss'])
    active=(report.get('active') or {}).get('trial')
    selected=available[:8]
    if active in trials and active not in [key for key,_ in selected] and trials[active].get('history'):
        selected.append((active,trials[active]))
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for key,t in selected:
        rows=t['history']
        style='--' if t['candidate']['kind']=='fixed' else '-'
        axes[0,0].plot([r['step'] for r in rows],[r['train_loss'] for r in rows],style,label=key)
        axes[1,0].plot([r['train_seconds'] for r in rows],[r['train_loss'] for r in rows],style,label=key)
        axes[1,1].plot([r['step'] for r in rows],[r['grad_norm'] for r in rows],style)
        val=[r for r in rows if r.get('relative_l2') is not None]
        axes[0,1].plot([r['step'] for r in val],[r['relative_l2'] for r in val],style)
    adam=report.get('adam_reference',{})
    if adam.get('comparable') and adam.get('history'):
        rows=adam['history']
        axes[1,0].plot([r['elapsed_seconds'] for r in rows],[r['loss'] for r in rows],
                       color='black',linestyle=':',label='Adam (wall time incl. logging)')
    axes[0,1].axhline(.021,color='black',linestyle=':',label='paper: 0.021')
    labels=[('Outer steps','Training loss'),('Outer steps','Relative L2'),
            ('Optimization seconds (Newton)','Training loss'),('Outer steps','Gradient norm')]
    for ax,(x,y) in zip(axes.flat,labels):
        ax.set(xlabel=x,ylabel=y)
        ax.set_yscale('log')
        ax.grid(alpha=.25)
    if selected:
        axes[0,0].legend(fontsize=7)
        axes[1,0].legend(fontsize=7)
    axes[0,1].legend(fontsize=8)
    png=out/'tuning_curves.tmp.png'
    fig.savefig(png,dpi=115)
    plt.close(fig)
    os.replace(png,out/'tuning_curves.png')
    def esc(x): return html.escape(str(x))
    def fmt(x): return f'{x:.4g}' if isinstance(x,(int,float)) else '—'
    table=[]
    for key,t in available:
        c=t['candidate']; row=t['history'][-1]
        last_l2=next((r['relative_l2'] for r in reversed(t['history']) if r.get('relative_l2') is not None),None)
        failure=t.get('failure',{}).get('message','')
        cells=[key,t['status'],row['step'],fmt(row['train_loss']),fmt(last_l2),
               fmt(c['L0']),fmt(c['L1']),fmt(c['alpha']),fmt(row['train_seconds']),failure]
        table.append('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in cells)+'</tr>')
    phase=report.get('phase'); status=report.get('status'); stage=report.get('stage',{})
    current=report.get('active') or {}
    header=(f"Status: {status} · Stage: {phase} · Candidates: {stage.get('done',0)}/{stage.get('candidates','—')}"
            f" · Total elapsed: {report.get('elapsed_seconds',0)/60:.1f} min")
    detail=(f"Current: {current.get('trial','—')} · Step {current.get('step','—')}/{current.get('budget','—')}"
            f" · Estimated remaining for current trial: {fmt(current.get('estimated_remaining_seconds'))} s")
    winner=report.get('winner')
    body=f'''<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="10">
<title>Diffusion: lazy Newton tuning</title><style>
body{{font:15px system-ui;margin:24px;background:#f8fafc;color:#172b4d}}img{{max-width:100%;background:white}}
table{{border-collapse:collapse;background:white;width:100%}}th,td{{padding:7px;border-bottom:1px solid #ddd;text-align:left}}
small{{color:#52647b}}.error{{color:#b42318}}</style></head><body>
<h1>Diffusion M=6 · Lazy Newton tuning</h1><p>{esc(header)}</p><p>{esc(detail)}</p>
<p class="error">{esc(report.get('error',''))}</p><p>{esc(report.get('message',''))}</p>
<p>Winner: {esc(winner)}</p><small>Updated {esc(report.get('updated_utc'))}. Refresh every 10 seconds.
Curves show eight lowest current losses and the active trial; budgets differ during selection.
Use final multi-seed ranking in tuning_report.json for the final comparison.
Newton time excludes validation/checkpoint/plotting; Adam time includes its logging overhead.</small>
<img id="curves" alt="Learning curves"><script>document.getElementById('curves').src='tuning_curves.png?t='+Date.now()</script>
<table><thead><tr><th>Trial</th><th>Status</th><th>Step</th><th>Loss</th><th>L2 (latest eval)</th>
<th>L0</th><th>L1</th><th>Alpha</th><th>Opt. sec</th><th>Failure</th></tr></thead><tbody>{''.join(table)}</tbody></table>
</body></html>'''
    tmp=out/'dashboard.tmp.html'
    tmp.write_text(body)
    os.replace(tmp,out/'dashboard.html')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--watch',action='store_true')
    p.add_argument('--interval',type=float,default=10.)
    args=p.parse_args()
    last=None
    while True:
        source=args.out/'tuning_report.json'
        if source.exists():
            changed=source.stat().st_mtime_ns
            if changed!=last:
                render(args.out)
                last=changed
        if not args.watch: break
        time.sleep(args.interval)


if __name__=='__main__': main()
