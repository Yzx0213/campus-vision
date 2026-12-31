from seal_selfmap101 import *
from transfer_metrics101 import read_prediction,report
from evaluate101 import read_pred
def main():
    verify();stamp=load(MSEAL);must(MCONF,stamp['policy']);must(D/'code/transfer_metrics101.py',stamp['code'])
    master=load(R/'seal.json');assert stamp['completed']<=master['completed']
    index={(q['clip'],q['scene']):q for q in master['banks']}
    def truth(rec,th):
        s,sc=rec['clip'],rec['scene']
        keys,orders,gates,aux=read_prediction(path(s,sc),rec)
        expected,y=labels(s,sc,th);previous,primary,_,_=read_pred(s,sc,index[s,sc])
        assert keys==expected==previous
        for method in ['osnet','auto','appearance']:
            for a,b in zip(orders[method],primary[method]):np.testing.assert_array_equal(a,b)
        orders['reference']=primary['reference'];orders['routed']=primary['proposed']
        return keys,y,orders,gates,aux
    group={k:[k] for k in PAIR};group.update(overall=list(PAIR),known=KNOWN,unseen=[k for k in PAIR if k not in KNOWN])
    contrasts=[('selected','auto'),('selected','osnet'),('selected','appearance'),('selfmap','timed'),('routed','selected')]
    report(R/'automatic',stamp['reports'],group,truth,contrasts)
if __name__=='__main__':main()
