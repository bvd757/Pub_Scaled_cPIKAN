"""Check paired metrics preserve failures and unreached thresholds."""
import copy
from trial011_paired_campaign import summarize

def main():
    def run(mode,l2,status='completed'):
        return {'mode':mode,'seed':101,'status':status,'weights_sha256':'same','data_sha256':'same','history':[{'seconds':0.,'relative_l2':1.},{'seconds':1800.,'relative_l2':l2}]}
    d={'runs':{'comparison_adam_seed101':run('adam',.02),'comparison_newton_seed101':run('newton',.004)}}
    summarize(d,[101]);assert d['pairs'][0]['newton_wins'];assert d['pairs'][0]['newton_over_adam_l2']==.2
    assert d['runs']['comparison_adam_seed101']['time_to_l2']['0.01'] is None
    failed=copy.deepcopy(d);failed['runs']['comparison_newton_seed101']['status']='failed';summarize(failed,[101])
    assert failed['summary']['newton']['median_l2'] is None and not failed['pairs'][0]['eligible']
    unpaired=copy.deepcopy(d);unpaired['runs']['comparison_newton_seed101']['data_sha256']='different'
    try:summarize(unpaired,[101])
    except AssertionError:pass
    else:raise AssertionError('Mismatched data accepted')
    summarize(d,[101,102]);assert d['summary']['adam']['median_l2'] is None
    print('PASS: paired metrics, failed/incomplete cohorts, unreached thresholds, mismatched data rejection')
if __name__=='__main__':main()
