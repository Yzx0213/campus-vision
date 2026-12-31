"""Create a standalone interactive dashboard with anonymous outcomes only."""
from common10 import *
def num(value):
    if value=='':return None
    try:return int(value)
    except ValueError:
        try:return float(value)
        except ValueError:return value
def parse(file):
    return [{k:(v if k in ('case','part','method','version','scene','status','original_gate') else num(v)) for k,v in row.items()} for row in rows(RESULT/file)]
def render(payload,dst):
    template=(CODE/'dashboard10.html').read_text(encoding='utf-8')
    data=json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    html=template.replace('__DATA__',data)
    dst.write_text(html,encoding='utf8')
    print(dst.name,len(html.encode('utf8')))
def build():
    check_lock()
    verified=read(RESULT/'verified.json')
    for p,h in verified['sha'].items():require(RESULT/p,h)
    records=parse('query_outcomes.csv')
    keep=('version','scene','part','case','query_cam','status','original_gate','b10_changed','top1_changed','rank_C0','rank_E1','rank_B10','baseline_diagnostic')
    queries=[{k:r[k] for k in keep} for r in records]
    payload=dict(summary=parse('summary.csv'),coverage=parse('coverage.csv'),pairs=parse('paired_controls.csv'),
       diag=parse('diagnostic_summary.csv'),margins=parse('diagnostic_margins.csv'),
       period=[x for x in parse('by_period.csv') if x['cutoff']==.30 and x['method'] in ('B10','E1')],
       dev=read(OUT/'scales.json'),pooled=read(OUT/'pooled_scales.json'),queries=queries,
       frozen=read(OUT/'frozen.json')['start'],evaluated=verified['at'])
    render(payload,OUT/'00_B10_跨镜步态实验.html')
if __name__=='__main__':build()
