"""File selection UI for the local B10.1 sidecar. No web account or server is required."""
from pathlib import Path
import os,subprocess,sys,queue,threading,argparse,math
import tkinter as tk
from tkinter import filedialog as fd,ttk,messagebox
def initial_options(argv=None):
    p=argparse.ArgumentParser(description='双镜视频分析。选项只设置初始值，可在界面内调整。')
    p.add_argument('--detector',choices=['standard','adaptive','detail'],default='standard')
    p.add_argument('--ranking',choices=['fixed','trained'],default='fixed')
    p.add_argument('--gait',choices=['compare','rerank','off'],default='compare')
    x=p.parse_args(argv)
    return (6 if x.ranking=='trained' else 0,['compare','rerank','off'].index(x.gait),
            ['standard','adaptive','detail'].index(x.detector))
def valid_times(a,b,sec):
    return all(math.isfinite(x) for x in (a,b,sec)) and min(a,b)>=0 and 0<sec<=300
def main():
    defaults=initial_options()
    app=tk.Tk();app.title("校园视迹 B10.1    /    双镜视频分析")
    app.configure(bg='#f5f6f4')
    app.geometry("820x680");app.minsize(740,630)
    style=ttk.Style(app);style.theme_use('clam')
    style.configure('.',font=('Microsoft YaHei UI',10),background='#f5f6f4',foreground='#16323a')
    style.configure('Hero.TLabel',font=('Microsoft YaHei UI',20,'bold'))
    style.configure('Help.TLabel',foreground='#496269',font=('Microsoft YaHei UI',9))
    style.configure('Run.TButton',foreground='white',background='#086a5e',padding=10)
    style.map('Run.TButton',background=[('active','#168b77'),('disabled','#6d8c89')])
    page=ttk.Frame(app,padding=(30,21));page.pack(fill='both',expand=True);page.columnconfigure(1,weight=1)
    ttk.Label(page,text='双镜视频分析',style='Hero.TLabel').grid(row=0,column=0,columnspan=4,sticky='w')
    ttk.Label(page,text='使用授权的两路本地视频或连续图片目录。所有处理在本机完成，不会自动合并行人身份。',style='Help.TLabel').grid(row=1,column=0,columnspan=4,sticky='w',pady=(4,12))
    values=[]
    def choose(i,folder):
        title='选择输入目录' if folder else '选择标定文件' if i>1 else '选择本地视频'
        if folder:src=fd.askdirectory(title=title)
        else:
            patterns=[('相机标定','*.json')] if i>1 else [('视频','*.mp4 *.avi *.mov *.mkv *.m4v *.webm')]
            src=fd.askopenfilename(title=title,filetypes=patterns+[('全部文件','*.*')])
        if src:values[i].set(src)
    for i,label in enumerate(['机位 A','机位 B','标定 A（可选）','标定 B（可选）']):
        v=tk.StringVar();values.append(v)
        ttk.Label(page,text=label,width=15).grid(row=i+2,column=0,sticky='w')
        ttk.Entry(page,textvariable=v).grid(row=i+2,column=1,sticky='ew',padx=(0,6),pady=4)
        ttk.Button(page,text='文件',width=7,command=lambda i=i:choose(i,False)).grid(row=i+2,column=2,padx=2)
        if i<2:ttk.Button(page,text='图片目录',width=9,command=lambda i=i:choose(i,True)).grid(row=i+2,column=3,padx=2)
    hints=ttk.Frame(page);hints.grid(row=6,column=0,columnspan=4,sticky='ew',pady=9)
    times=[]
    for i,title in enumerate(['A 起点（秒）','B 起点（秒）','时长（秒）']):
        v=tk.StringVar(value='60' if i==2 else '0');times.append(v)
        ttk.Label(hints,text=title).pack(side='left');ttk.Entry(hints,width=8,textvariable=v).pack(side='left',padx=(4,17))
    opts=ttk.Frame(page);opts.grid(row=7,column=0,columnspan=4,sticky='ew',pady=(5,10))
    mode=ttk.Combobox(opts,state='readonly',values=['自动判断','同步且视野重叠','依次经过两镜头','未知时差，仅外观','无标定自动对齐','极线约束（同步）','学习权重（自动）','学习权重（通行）'],width=17)
    gait=ttk.Combobox(opts,state='readonly',values=['比较并保留原排序','实验重排','关闭步态'],width=17)
    detector=ttk.Combobox(opts,state='readonly',values=['标准','自动选取','远景增强'],width=10)
    for index,(title,box) in zip(defaults,[('场景',mode),('步态',gait),('检测',detector)]):
        ttk.Label(opts,text=title).pack(side='left');box.current(index);box.pack(side='left',padx=(8,20))
    ttk.Label(page,text='视频使用标称帧率，连续图片默认每秒 10 帧。两份标定应共享同一地面坐标系。建议先分析 30 至 60 秒。',style='Help.TLabel',wraplength=710).grid(row=8,column=0,columnspan=4,sticky='w',pady=(1,10))
    log=tk.Text(page,height=9,wrap='word',bg='#122f38',fg='#d0ebe6',borderwidth=0,padx=15,pady=12,font=('Microsoft YaHei UI',9))
    log.grid(row=10,column=0,columnspan=4,sticky='nsew',pady=(14,0));page.rowconfigure(10,weight=1)
    log.insert('end','准备就绪。需要使用项目 Python 环境和 NVIDIA 显卡。\n')
    if defaults[0]==6:
        log.insert('end','已预选学习权重。同步视频可不填标定。未知时差请改为仅外观，已知依次经过两镜头时请选择通行模式。\n')
    feed=queue.Queue();handle=[]
    def worker(args):
        try:
            env=os.environ.copy();env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
            pr=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',
                    env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            handle.append(pr)
            for line in pr.stdout:feed.put(line)
            rc=pr.wait()
            feed.put('处理完成，已在浏览器打开本地复核页。\n' if not rc else '处理未完成，请检查错误提示以及输入路径。\n')
        except Exception as e:feed.put(str(e)+'\n')
        finally:feed.put(None)
    def start():
        v=[a.get().strip() for a in values]
        if not all(v[:2]) or any(x and not Path(x).exists() for x in v):return messagebox.showerror('输入缺失','请选择两路有效输入并检查标定文件路径。')
        if bool(v[2])!=bool(v[3]):return messagebox.showerror('标定不成对','请提供两路标定或留空。')
        if mode.current()==5 and not v[2]:return messagebox.showerror('需要标定','极线模式需要同步重叠画面和两份标定。')
        if mode.current()==7 and not v[2]:return messagebox.showerror('需要标定','通行学习模式需要两份标定。无标定可选择学习权重（自动）。')
        try:
            a,b,sec=map(lambda t:float(t.get()),times)
            if not valid_times(a,b,sec):raise ValueError('invalid times')
        except (TypeError,ValueError):return messagebox.showerror('检查时长','起点应为非负数，时长应大于 0 且不超过 300 秒。')
        run.configure(state='disabled')
        args=[sys.executable,'-B','-u',str(Path(__file__).with_name('demo101.py')),*v[:2],
            '--mode',['auto','overlap','transit','unspecified','selfmap','epipolar','auto','transit'][mode.current()],
            '--ranking','trained' if mode.current() in (6,7) else 'fixed',
            '--detector',['standard','adaptive','detail'][detector.current()],
            '--gait',['compare','rerank','off'][gait.current()],'--start-a',str(a),'--start-b',str(b),'--seconds',str(sec),'--open']
        if v[2]:args+=['--calib-a',v[2],'--calib-b',v[3]]
        log.delete('1.0','end');log.insert('end','正在加载本地模型…\n')
        threading.Thread(target=worker,args=(args,),daemon=True).start()
    def refresh():
        while not feed.empty():
            line=feed.get_nowait()
            if line is None:run.configure(state='normal')
            else:log.insert('end',line);log.see('end')
        app.after(200,refresh)
    def closing():
        if str(run['state'])=='disabled':
            messagebox.showinfo('分析中','请等待本次分析结束，程序将自动清理临时视频帧。');return
        app.destroy()
    run=ttk.Button(page,style='Run.TButton',text='开始分析并打开本地复核页',command=start)
    run.grid(row=9,column=0,columnspan=4,sticky='ew',pady=4)
    app.protocol('WM_DELETE_WINDOW',closing);refresh();app.mainloop()
if __name__=='__main__':main()
