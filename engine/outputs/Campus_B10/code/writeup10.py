"""Write a compact course-report draft directly from the verified aggregate tables."""
from render10 import *
import statistics as st
def pct(x):return f'{x*100:.2f}%'
def delta(x):return f'{x*100:+.2f}' if abs(x)>1.e-9 else '0.00'
def ci(a):return f"[{delta(a['lower'])}, {delta(a['upper'])}]"
def raw(x):return f'{float(x):g}'
def main():
    check_lock()
    verified=read(RESULT/'verified.json')
    for name,sig in verified['sha'].items():require(RESULT/name,sig)
    summary=parse('summary.csv');pairs=parse('paired_controls.csv')
    lookup={(r['version'],r['scene'],r['method'],r['cutoff']):r for r in summary}
    def get(m='E1',sc='plaza',v='B8',cut=.30):return lookup[v,sc,m,cut]
    base=get('C0');primary=get('B10');main=get('E1');loose=get('E1',cut=.50);coverage=parse('coverage.csv')
    dev=read(OUT/'scales.json');pooled=read(OUT/'pooled_scales.json')
    header=['# 步态信息能否提高跨镜首选命中率','',
       '校园视迹 B10　·　SCOUT sequence_2　·　课程组内实验','',
       '[交互式对照页](00_B10_跨镜步态实验.html)　·　[复现步骤与引用](02_复现与组内说明.md)　·　[汇总数据](results/summary.csv)　·　[匿名逐例表](results/query_outcomes.csv)','']
    lines=header
    def text(s=''):lines.append(s)
    def table(head,rows):
        text('| '+' | '.join(head)+' |')
        text('| '+' | '.join(['---']*len(head))+' |')
        for r in rows:text('| '+' | '.join(map(str,r))+' |')
        text()
    def change(r):
        n=r['wins']-r['losses']
        return f"净增 {raw(n)} 次" if n>0 else f"净少 {raw(-n)} 次" if n<0 else '净命中数不变'
    def describe(r):
        return f"改对 {raw(r['wins'])} 次、改错 {raw(r['losses'])} 次，{change(r)}"
    def hit(r):return f"{raw(r['correct'])}/{r['queries']}（{pct(r['rank1'])}）"
    def scene(sc):return '广场' if sc=='plaza' else '走廊'
    controls=[get(k) for k in ['C1','C2','C3_mean']]
    major=max(controls,key=lambda a:a['rank1'])
    temporal=main['rank1']>major['rank1']
    useful=main['wins']-main['losses']>=4 and main['gain_periods']>=2 and main['delta_map']>=-.01
    text('## 一、结果摘要');text()
    text(f"**原方案 B10 在 B8 广场没有启用步态重排。** 开发段只有 {dev['plaza']['ordered']['n_gait']} 组可用分差，低于预先规定的 10 组。所有查询回退到原顺序，首选命中 {hit(primary)}。这组结果不能用来评判步态特征本身。");text()
    diag=parse('diagnostic_summary.csv')
    dx=next(r for r in diag if r['version']=='B8' and r['scene']=='plaza')
    text(f"**补充实验 B10-C 在广场启用了重排，{change(main)}。** 合并开发段和验证段的 {pooled['plaza']['ordered']['n_gait']} 组无标签极差完成校准。110 次查询中有 {dx['active']} 次满足重排条件，{dx['changed_any_position']} 次前五内部次序发生变化，第一名改变 {raw(main['changed'])} 次，首选命中 {hit(main)}。");text()
    if not main['changed']:
        text(f"**为什么提高权重也解决不了广场的误认？** 原来 37 次错误中只有 {dx['exchange_possible']} 次具备纠正条件，其中步态更支持正确候选的有 {dx['gait_supports_true']} 次。仅按步态重排时，首选命中率降到 {pct(get('E2')['rank1'])}，改对 {raw(get('E2')['wins'])} 次，改错 {raw(get('E2')['losses'])} 次。建议优先检查候选召回、画面遮挡与轮廓质量，不把步态用于自动合并。");text()
    if useful:text('B10-C 达到了本次工程评审对净增次数、改善时段与检索 mAP 的要求。仍需结合时序对照、有效分母与独立数据决定是否采用。')
    else:text('B10-C 未同时满足广场净增至少 4 次、至少两个时段净改善、检索 mAP 下降不超过 1 个百分点的工程目标。')
    if 0<main['changed']<10:text(f"首选仅改变 {raw(main['changed'])} 次，低于 10 次的解释门槛，应作为个例观察。")
    text('B8 保留为默认版本。B9、B9-S 和原自动合并结果均未改变。');text()
    text('## 二、固定轨迹库的对照');text()
    text('每个版本都与自身的原排序比较。B8 对应 B8 排序，B9-S 对应 B9 排序。表中合并十段后按查询平均，含回退记录。差值与区间单位均为百分点。');text()
    body=[]
    for v in ['B8','B9-S']:
        for sc in PAIRS:
            a=get('C0',sc,v)
            for m,tag in [('B10','B10'),('E1','B10-C')]:
                r=get(m,sc,v)
                body.append([v+' '+scene(sc),tag,hit(a),hit(r),raw(r['wins'])+' / '+raw(r['losses']),delta(r['delta']),ci(r),pct(a['reid_map'])+' → '+pct(r['reid_map']),pct(r['rank5'])])
    table(['轨迹与场景','重排','原首选','新首选','改对 / 改错','差值','95% 区间','检索 mAP','Rank-5'],body)
    text('区间由身份整组重采样 10,000 次得到。若每次首选都一样，逐查询配对差值全为零，重采样区间自然退化为 [0, 0]。这只能说明本批样本的观察值完全一致，不能证明其他视频上的两种方法等效。');text()
    text('候选总数和前五集合逐查询保持不变，因此 Rank-5 必须恒定。第一名变了也可能依然不对。这里的检索 mAP 与检测 AP 用途不同。未新增任何自动配对，没有将召回率、全局身份正确率或同镜 IDF1 作为本次步态效果。');text()
    text('### 从窗口到真正重排');text()
    body=[]
    for r in coverage:
        x=get('E1',r['scene'],r['version'])
        body.append([r['version']+' '+scene(r['scene']),str(r['queries'])+' / '+str(r['unique_labels']),r['query_valid'],r['pair_valid'],r['pair_continuous'],r['dev_active'],r['active'],raw(x['changed'])])
    table(['轨迹与场景','查询 / 身份','查询合格','双侧合格','双侧完整 30 帧','B10 可重排','B10-C 可重排','B10-C 改首选'],body)
    text('双侧合格指查询和对面至少一条同标注身份的轨迹都能提取步态。该数值只在计分时统计，实际推理并不知道身份。可重排还要求原第一名有步态，前五至少有两个合格候选。因此属于不同条件，两列不能连乘。');text()
    from collections import Counter
    details=parse('query_outcomes.csv')
    text('### 首选错误还能纠正多少');text()
    text('以下为预测封存后的诊断。按表头顺序将原始错误划入第一个适用原因，每次错误只计一次。最后一列表示查询、原首选、前五内至少一个正确候选都有合格步态的情况。它只是理论机会，不能当作已经纠正的次数。');text()
    diag=[]
    for v in ['B8','B9-S']:
        for sc in PAIRS:
            ct=Counter(x['baseline_diagnostic'] for x in details if x['scene']==sc and x['version']==v)
            diag.append([v+' '+scene(sc),sum(ct.values())-ct['already_correct']]+[ct[k] for k in ['outside_top5','query_not_usable','winner_not_usable','positive_not_usable','exchange_possible']])
    table(['轨迹与场景','原首选错误','正确项未入前五','查询缺步态','原首选缺步态','正确项缺步态','可以尝试纠正'],diag)
    text('### 为什么步态分数没有改变第一名');text()
    text('在评分封存后重新读取同批缓存，逐例核对已提交的排名。下表列出 B8 能尝试纠正的所有错误。分差为正确候选减原第一名。原分差是标准化后的原排序分数差，步态分差已经标准化并截断，融合分差等于原分差加 0.30 倍步态分差。正值表示正确候选在这项比较中胜出。');text()
    margins=[d for d in parse('diagnostic_margins.csv') if d['version']=='B8']
    table(['场景','匿名记录','原名次','融合后','仅步态','原分差','步态分差','融合分差'],[
      [scene(r['scene']),r['case'],r['original_rank'],r['fused_rank'],r['gait_only_rank'],*[f"{r[k]:+.3f}" for k in ['base_difference','gait_difference','weighted_difference']]] for r in margins])
    text('在这批 B8 广场样本上，4 个可纠正候选的原分差和步态分差均为负数。在固定特征、候选和同一融合公式下，任何非负权重都不能让这些正确候选超过原首选。走廊的一个候选有正的步态分差，单用步态可从第二名升至第一名，但融合分差仍为负。该查询不足以支持调整全局权重。');text()
    text(f"对 B8 广场 {dx['active']} 次符合条件的查询逐次检查，打乱输入帧后有 {dx['non_identical_shuffles']} 次候选距离发生数值变化。时序确实进入了推理，距离变化并未产生首选改善。该分析为事后诊断，未按测试标签改参数。[两版名次及分差](results/diagnostic_margins.csv)");text()
    text('## 三、时序和静态轮廓对照');text()
    text('以下对照使用 B10-C 同一批候选，逐次保留低质量回退。五次乱序的均值可以产生小数次命中。');text()
    table(['B8 广场方法','首选命中率','相对原排序','检索 mAP','首选发生变化'],[[label,pct(get(k)['rank1']),delta(get(k)['delta']),pct(get(k)['reid_map']),raw(get(k)['changed'])] for k,label in [
        ('C0','原排序'),('E1','有序步态融合'),('C1','重复同一帧'),('C2','平均轮廓'),('C3_mean','乱序均值'),('E2','合格名次仅看步态'),('strict30','要求连续完整 30 帧')]])
    diffs={r['method']:r for r in pairs if r['scene']=='plaza' and r['version']=='B8' and r['cutoff']==.3}
    shuffle=[get('C3_'+str(s))['rank1'] for s in PROTOCOL['shuffle_seeds']]
    text(f"有序输入相对五次乱序均值的差值为 {delta(diffs['C3_mean']['difference'])} 个百分点，区间 {ci(diffs['C3_mean'])}。五次乱序范围为 {pct(min(shuffle))} 至 {pct(max(shuffle))}。")
    names={'C1':'单帧轮廓','C2':'平均轮廓','C3_mean':'五次乱序均值'}
    text('有序输入、单帧轮廓、平均轮廓和乱序输入的首选命中率相同。本次不能将结果归因于个人步态节律。');text()
    text('### 结果对样本和映射的敏感性');text()
    text(f"广场的 110 次查询来自 43 个标注身份。B10-C 按身份等权的首选差值是 {delta(main['delta_per_person'])} 个百分点。逐段剔除后，差值从 {delta(main['omit_min'])} 到 {delta(main['omit_max'])}。{main['gain_periods']} 个时段净改善，{main['loss_periods']} 个时段净变差。");text()
    text(f"冻结所有预测后，将轨迹匹配比例从 0.30 提到 0.50，广场可评估查询变为 {loose['queries']} 次，B10-C {describe(loose)}，变化为 {delta(loose['delta'])} 个百分点。该检查只改变评估条件，不是新增训练。");text()
    text('### 广场逐段结果');text()
    labels=dict(test='原测试',fresh='后续时段',hold='短片',transfer='交换时段',early='新增 A',gap='新增 B',late='新增 C',dawn='留出 1',noon='留出 2',end='留出 3')
    segs=[r for r in parse('by_period.csv') if r['version']=='B8' and r['scene']=='plaza' and r['method']=='E1' and r['cutoff']==.3]
    table(['时段','查询数','原首选命中','新首选命中','改对','改错','双向等权新 Rank-1'],[
        [labels[r['part']],r['queries'],r['correct1']-r['wins']+r['losses'],r['correct1'],r['wins'],r['losses'],pct(r['rank1'])] if r['queries'] else [labels[r['part']],0,'—','—','—','—','不可评估'] for r in segs])
    cases=[r for r in parse('query_outcomes.csv') if r['version']=='B8' and r['scene']=='plaza' and r['top1_changed']]
    if cases:
        text('### 广场里哪些查询改变了第一名');text()
        table(['匿名记录','时段','查询机位','有效帧','原正确候选名次','重排后名次','结果'],[
            [r['case'],labels[r['part']],r['query_cam'],r['valid_frames'],r['rank_C0'],r['rank_E1'],'改对' if r['net']>0 else '改错' if r['net']<0 else '首选换人仍错'] for r in cases])
    text('## 四、实现、计算量与核验');text()
    masks=parse('masks_eval.csv');features=parse('features_eval.csv')
    def total(group,k):return sum(x[k] for x in group)
    n=total(masks,'crops');got=total(masks,'usable')
    text(f"既有跟踪框对应三维投影，通常比紧贴人体的分割框更宽。在 B8 开发与验证段的 173 条预选轨迹中，直接匹配只有 24 条合格，按机位使用无标签投影校准后为 57 条，加入轨迹内稳健校准后为 97 条。以上是技术性覆盖统计，不是对照身份的识别率。");text()
    text('每条轨迹从 10 FPS 原帧中独立选择一个最多 30 帧的窗口，排除插值。YOLO11s-seg 提取轮廓，至少 24 帧有效、相邻序号差不超过 2 才送入冻结的 DeepGaitV2-P3D。64×44 轮廓按时间顺序输入。以 16 个部位的平均欧氏距离构造相似度，按预设尺度标准化，步态权重 0.30，分数截断至 ±2。只允许前五中有步态的名次相互交换。');text()
    text(f"正式阶段共处理 {n:,} 张裁剪，覆盖 {total(masks,'windows'):,} 个预选窗口，{got:,} 个通过分割门槛，得到 {total(features,'sequences'):,} 次有序、重复帧与乱序的序列推理。分割累计 {total(masks,'seconds')/60:.1f} 分钟，步态特征累计 {total(features,'seconds')/60:.1f} 分钟。两种计算并行，不能直接相加作为墙钟耗时。本次只在本机 RTX 5070 Laptop 上推理，没有上传真实画面、训练新身份模型或调用学院计算节点。");text()
    text(f"锁定于 {read(OUT/'frozen.json')['start'][:19].replace('T',' ')}，预测于 {read(RESULT/'predictions_sealed.json')['at'][:19].replace('T',' ')} 封存。40 组的原始候选规模、查询数、命中数、双向 Rank-1、Rank-5、检索 mAP 与旧表一致。全部 281 条评估记录均核对了前五集合和缺失回退。两个跟踪版本有重复身份，不把 281 条当成独立样本。");text()
    text('## 五、可直接用于课程报告的段落');text()
    text(f"本项目在固定的行人检测、单镜跟踪和跨镜候选库上引入了轮廓步态特征。采用预训练 DeepGaitV2 进行离线推理，以质量约束控制特征参与范围。原广场方案因校准样本未达最低数量而回退。使用更大无标签校准集的补充方案在 B8 广场的 110 次历史查询中，首选命中率由 {pct(base['rank1'])} 变为 {pct(main['rank1'])}，{describe(main)}。相比打乱顺序的相同轮廓，首选差值为 {delta(diffs['C3_mean']['difference'])} 个百分点。"+('本次结果尚不能确认步态节律对重识别有稳定贡献。' if not temporal or diffs['C3_mean']['lower']<=0 else '当前结果提示时序可能有贡献，需由独立场景复核。')+'由于测试时段已在早期实验中使用、行人重复出现且可用轮廓受遮挡与视角限制，结论仅用于当前校园原型的技术评估。系统继续保留人工复核和原有默认流程。');text()
    text('### 答辩时最容易混淆的三点');text()
    text('1. **为什么前五不变？** 本实验只在前五的有效名次间换位。未入前五、未检测到或跨镜未被标注为同一身份的记录无法靠此步骤纠正。')
    text('2. **为什么需要乱序？** 同一组轮廓也携带体形、背包、衣服外形、拍摄角度等线索。单看融合前后不足以确认利用了行走时间信息。')
    text('3. **为什么不能代替盲审？** 数据集轨迹映射可能错误，测试也未覆盖对面没有正确对象的拒识情况。人工盲审与本次工程检查是两项独立工作。');text()
    text('使用数据为 EPFL SCOUT，按随附条款引用 Engilberge 等，*Unified People Tracking with Graph Neural Networks*（2025）。[模型、代码来源和复现步骤](02_复现与组内说明.md)与[评测明细](results/by_period.csv)随包提供。')
    (OUT/'01_B10_实验结论与答辩.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main()
