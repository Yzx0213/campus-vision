"""Record only counts from earlier delivered reviews. Does not open private key maps."""
from common101 import *
from collections import Counter
def collect(prior):
    z=load(prior);final=PRE/'course_data/Plaza_review_52_final_reviewed.csv'
    blank=PRE.parent/'evaluation/anonymous_review/b7_review_sheet.csv'
    a,b=table(final),table(blank)
    assert len(a)==len({r['case_id'] for r in a})==52 and len(b)==len({r['case_id'] for r in b})==57
    z1=Counter(r['judgment'] for r in a)
    assert z1=={'same_person':25,'diff_person':27} and z['equalToFinal']
    assert all(z['labeledCases'][k+'_count']==z1[k] for k in z1)
    assert all(not r['judgment'] for r in b)
    out=[]
    for name,r in z['scores'].items():
        n=r['pred_count'];t=r['same_person_count'];total=z1['same_person']
        assert t+r['diff_person_count']==n and round(t/n,4)==r['verified_precision']
        assert round(t/total,4)==r['verified_in_pool_recall'] and round(2*t/(total+n),4)==r['verified_in_pool_f1']
        out.append(dict(method=name,reviewed=len(a),positives=total,selected=n,correct=t,different=n-t,missed=total-t,
            precision=round(t/n,7),pool_recall=round(t/total,7),pool_f1=round(2*t/(total+n),7)))
    emit(R/'previous_review.csv',out)
    save(R/'previous_review.json',dict(context='Earlier plaza candidates reviewed by the team, recorded in the earlier workspace. Count a missed match only within its 52-pair candidate pool. This review does not cover new predictions.',
         source='Plaza_review_52_final_reviewed.csv',source_sha256=sha(final),reproduction='replay_course_geo.py',summary_sha256=sha(prior),
         verified_cases=len(a),verified_positive=z1['same_person'],verified_negative=z1['diff_person'],verified_equal=z['equalToFinal'],
         subsequent_sheet='B7 evaluation/anonymous_review/b7_review_sheet.csv',template_sha256=sha(blank),subsequent_cases=len(b),
         subsequent_pending=len(b),note='Separate 57-edge B7 sheet is still blank in the project. There is no independent human review of B10.1.',csv_sha256=sha(R/'previous_review.csv')))
    print('Verified prior 52-pair summary and separate 57-row template')
if __name__=='__main__':collect(Path(sys.argv[1]))
