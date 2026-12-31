"""Secondary ablation. Keep the main offline selection fixed and show the two competing extremes from Val."""
from b7_offline import BASE,check_lock,score,rows,load,ROOT,mean,write_csv,sha
def main():
    lock=check_lock()
    cfg=load(BASE/'selection.json')
    for p,h in cfg['sha'].items():assert sha(ROOT/p)==h,p
    val=rows(BASE/'val_summary.csv')
    pairs=[('fewest_val_switches',min(val,key=lambda r:(int(r['IDSW']),-float(r['score'])))['choice']),
           ('highest_val_score',max(val,key=lambda r:float(r['score']))['choice'])]
    model=load(BASE/'calibration.json')
    data=[];total=[]
    for split in ('test','fresh'):
        for label,choice in pairs:
            sub=sum([score(c,split,[choice],model,lock) for c in (12,15,23,24)],[])
            data.extend(sub)
            a={k:mean(sub,k) for k in ('IDF1','MOTA','precision','recall')}
            counts={k:sum(int(x[k]) for x in sub) for k in ('FN','FP','IDSW','FM','links','insertions')}
            total.append(dict(split=split,criterion=label,choice=choice,**a,**counts))
        write_csv(BASE/'ablation_cameras.csv',data)
        write_csv(BASE/'ablation.csv',total)
if __name__=='__main__':main()
