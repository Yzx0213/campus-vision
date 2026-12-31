"""Make local reading copies of the project's five Markdown documents. No third-party dependencies."""
from pathlib import Path
from html import escape
import re
from urllib.parse import urlsplit
D=Path(__file__).resolve().parents[1]
NAMES={'README':'项目说明','实验记录':'实验记录','答辩讲稿与问答':'讲稿与问答','复现说明':'复现说明','隐私与授权':'隐私与授权'}
FILES={k+'.md':k+'.html' for k in NAMES}
PATTERN=re.compile(r'\x60([^\x60]+)\x60|\*\*(.+?)\*\*|\[([^\]]+)\]\(([^)]+)\)')
def inline(src):
    out=[];last=0
    for m in PATTERN.finditer(src):
        out.append(escape(src[last:m.start()]))
        a,b,c,d=m.groups()
        if a is not None:out.append('<code>'+escape(a)+'</code>')
        elif b is not None:out.append('<strong>'+inline(b)+'</strong>')
        else:
            target=FILES.get(d,d)
            assert urlsplit(target).scheme in ('','https','http') and not target.startswith('//')
            out.append('<a href="'+escape(target)+'">'+inline(c)+'</a>')
        last=m.end()
    return ''.join(out)+escape(src[last:])
def page(name):
    f=D/(name+'.md');lines=f.read_text(encoding='utf-8-sig').splitlines()
    toc=[];body=[];out=body.append;listtype=None;i=0;title=None;matches=0
    while i<len(lines):
        line=lines[i].strip();i+=1
        kind='ul' if line.startswith('- ') else 'ol' if re.match(r'\d+\. ',line) else None
        if listtype!=kind:
            if listtype:out('</'+listtype+'>')
            if kind:out('<'+kind+'>')
            listtype=kind
        if not line:continue
        if kind:
            out('<li>'+inline(line.split(' ',1)[1])+'</li>');continue
        head=re.match(r'^(#{1,3}) (.+)',line)
        if head:
            level=len(head[1]);v=head[2]
            if level==1:
                assert title is None
                title=v;out('<h1>'+escape(v)+'</h1>')
            else:
                anchor='part-'+str(len(toc)+1)
                toc.append(f'<a href="#{anchor}" class="h{level}">'+escape(v)+'</a>')
                out(f'<h{level} id="{anchor}">'+inline(v)+f'</h{level}>')
        elif line.startswith('\x60\x60\x60'):
            start=i
            while lines[i].strip()!='\x60\x60\x60':i+=1
            snippet='\n'.join(lines[start:i]);i+=1
            out('<pre tabindex="0"><code>'+escape(snippet)+'</code></pre>')
        elif line.startswith('|'):
            data=[line]
            while i<len(lines) and lines[i].startswith('|'):data.append(lines[i]);i+=1
            assert len(data)>=2 and re.fullmatch(r'[-|: ]+',data[1])
            prose=' class="prose"' if len(data[0].strip('|').split('|'))<=4 else ''
            out('<div class="scroll" tabindex="0" role="region" aria-label="可水平滚动的表格"><table'+prose+'>')
            for index,row in enumerate([data[0],*data[2:]]):
                cells=row.strip('|').split('|')
                if not index:
                    n=len(cells);out('<thead>')
                assert len(cells)==n,(name,index,cells)
                out('<tr>')
                for j,cell in enumerate(cells):
                    pos='th' if not index or not j else 'td'
                    attr=' scope="col"' if not index else ' scope="row"' if j==0 else ''
                    out('<'+pos+attr+'>'+inline(cell.strip())+'</'+pos+'>')
                out('</tr>')
                if not index:out('</thead><tbody>')
            out('</tbody></table></div>')
        elif name=='答辩讲稿与问答' and re.fullmatch(r'\*\*.*？\*\*',line):
            while i<len(lines) and not lines[i].strip():i+=1
            answer=lines[i].strip();i+=1;matches+=1
            assert answer and not answer.startswith(('#','**'))
            out('<details class="answer"><summary>'+inline(line[2:-2])+'</summary><p>'+inline(answer)+'</p></details>')
        else:out('<p>'+inline(line)+'</p>')
    if listtype:out('</'+listtype+'>')
    if matches:
        assert matches==13
        k=next(i for i,t in enumerate(body) if 'class="answer"' in t)
        body.insert(k,'<button id="all" type="button" aria-pressed="false">展开全部回答</button>')
    assert title and toc
    tabs=''.join('<a href="'+k+'.html"'+(' aria-current="page"' if k==name else '')+'>'+label+'</a>' for k,label in NAMES.items())
    shell=Path(__file__).with_name('reading101.html').read_text(encoding='utf-8')
    for key,val in dict(TITLE=escape(NAMES[name]),LABEL=escape(f.name),TABS=tabs,TOC=''.join(toc),BODY='\n'.join(body)).items():
        assert '__'+key+'__' in shell
        shell=shell.replace('__'+key+'__',val)
    (D/(name+'.html')).write_text(shell,encoding='utf-8',newline='\n')
    print(name,len(toc),'headings,',len(body),'elements,',matches,'answers')
if __name__=='__main__':
    import sys
    for k in (sys.argv[1:] or NAMES):
        if k not in NAMES:raise ValueError(k)
        page(k)
