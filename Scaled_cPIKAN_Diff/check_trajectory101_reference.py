"""Check the reproduction gate on real reference metrics and a simulated loss spike."""
import copy,json
from pathlib import Path
from trajectory101_every_step import reference_check
reference=json.loads((Path(__file__).parent/'trajectory101_reference.json').read_text())
assert reference_check(reference['history'],reference)['passed']
changed=copy.deepcopy(reference['history']);changed[-1]['loss']*=2
r=reference_check(changed,reference)
assert not r['passed'] and r['worst']['step']==736 and r['worst']['metric']=='loss'
changed=copy.deepcopy(reference['history']);changed[-1]['l2']*=1.1
assert reference_check(changed,reference)['passed']
changed[-1]['l2']=float('nan')
try:reference_check(changed,reference)
except ValueError:pass
else:raise AssertionError('NaN accepted')
print('PASS: unchanged trajectory, small deviation, loss spike, nonfinite value')
