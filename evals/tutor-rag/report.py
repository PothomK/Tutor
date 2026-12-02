"""Create a standalone Chinese report and a per-case comparison from saved results."""
import csv
import html
import json
import random
from statistics import mean

from score import ARMS, ROOT, load

OUT = ROOT / "output"
LABELS = dict(zip(ARMS, ["纯向量", "纯向量＋重排", "混合", "混合＋重排"]))
SCENARIOS = {"unanchored":"无锚点", "anchored":"带课程锚点"}
TYPES = {"term":"术语", "paraphrase":"口语改写", "confusable":"易混概念", "multi":"多证据", "insufficient":"证据不足"}


def pct(v):
    return "—" if v is None else f"{100*v:.1f}%"


def pp(v):
    return f"{100*v:+.1f}"


def h(s):
    return html.escape(str(s))


def table(headers, rows):
    head = "".join("<th>"+h(c)+"</th>" for c in headers)
    body = "".join("<tr>"+"".join("<td>"+h(c)+"</td>" for c in row)+"</tr>" for row in rows)
    return f"<div class=scroll><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def main():
    metrics, gen, scores = [load(OUT/f) for f in ["metrics.json","generation-metrics.json","scores.json"]]
    cases = [c for p in sorted((ROOT/"data").glob("part-*.json")) for c in load(p)]
    indexed = {c["id"]: c for c in cases}
    tests = [c for c in cases if c["split"] == "test"]
    manifest = load(OUT/"index.json")
    qs = load(OUT/"qrels.json")
    mapped = sum(bool(g["direct"]) for groups in qs.values() for g in groups)
    total = sum(len(gs) for gs in qs.values())
    anchors = load(OUT/"anchor-map.json")
    points = {p["id"]:p for p in load(OUT/"points.json")}
    listings = {(s["id"],s["scenario"],s["arm"]):s for s in scores}
    judgments = {c["id"]:{r["arm"]:r for r in load(OUT/"judgments"/(c["id"]+".json"))["grades"]} for c in tests}
    recovered = {(c["id"],a) for c in tests for a in ARMS
                 if load(OUT/"lessons"/f'{c["id"]}.{a}.json').get("formatMode") == "json_object_retry"}
    retries_file = OUT/"generation-errors.jsonl"
    retries = {(r["id"],r["arm"]) for r in map(json.loads,retries_file.read_text(encoding="utf-8").splitlines())} if retries_file.exists() else set()
    page = ["<h1>Tutor 教材检索与讲解评测</h1>",
            "<p>《深入理解 AI Agent：设计原理与工程实践》 · 324 页 · 968 个索引块 · 100 道独立样本</p>",
            "<p>正式测试包含 72 道可回答题、8 道证据不足题。下列表格均使用正式测试集。开发集的 20 道题单独保存在汇总文件中。</p>",
            "<h2>检索效果</h2><p>候选召回衡量已标注必讲要点的覆盖。nDCG 使用选种子之前的候选排名，K 随课程知识点的实际配置变化。最终覆盖使用送进模型的整包证据，按题宏平均。全部到齐表示某道题的每个必讲点都有证据。</p>"]
    plain = metrics["test/unanchored"]["arms"]
    anchored = metrics["test/anchored"]["arms"]
    leaders = lambda seq, scores: "、".join(LABELS[a] for a in seq if scores[a] == max(scores.values()))
    best_context = leaders(ARMS, {a:anchored[a]["coverage"] for a in ARMS})
    best_lesson = leaders(ARMS, {a:gen[a]["macroCorrect"] for a in ARMS})
    page.insert(3, "<h2>结果摘要</h2><p>带锚点回放中，"+best_context+" 的最终证据覆盖点估计最高（"+
                pct(max(anchored[a]["coverage"] for a in ARMS))+"）；讲解要点正确率点估计最高的是 "+
                best_lesson+"（"+pct(max(gen[a]["macroCorrect"] for a in ARMS))+"）。差异大小及区间见下方逐题比较。</p>"+
                "<p>从纯向量切到混合，无锚点全候选池的必讲点覆盖由 "+pct(plain["vector"]["recallPool"])+
                " 变为 "+pct(plain["hybrid"]["recallPool"])+"。为混合组再加重排后，带锚点上下文的最终覆盖由 "+
                pct(anchored["hybrid"]["coverage"])+" 变为 "+pct(anchored["hybrid+rerank"]["coverage"])+
                "，同时 P95 检索延迟由 "+f'{anchored["hybrid"]["p95Ms"]/1000:.2f} 秒变为 {anchored["hybrid+rerank"]["p95Ms"]/1000:.2f} 秒。</p>')
    for sc, name in SCENARIOS.items():
        group = metrics["test/"+sc]["arms"]
        rows = []
        for arm in ARMS:
            m = group[arm]
            rows.append([LABELS[arm],pct(m["recall20"]),pct(m["recallPool"]),f'{m["ndcg"]:.3f}',
                         pct(m["coverage"]),pct(m["complete"]),f'{m["tokens"]:.0f}',
                         f'{m["p50Ms"]/1000:.2f}',f'{m["p95Ms"]/1000:.2f}',
                         f'{m["rerankInputs"]:.1f}',m["rerankStatuses"].get("failed",0)])
        page += ["<h3>"+name+"</h3>", table(["策略","Recall@20","全池召回","nDCG@K","最终覆盖","全部到齐","上下文 token/题","P50 秒","P95 秒","送重排段/题","回退次数"],rows)]
    deltas = [listings[c["id"],"anchored","hybrid"]["coverage"]-listings[c["id"],"unanchored","hybrid"]["coverage"] for c in tests if c["required"]]
    page += ["<h3>课程锚点占用上下文的影响</h3><p>混合检索的固定证据覆盖从无锚点的 "+
             pct(plain["hybrid"]["coverage"])+" 变为带锚点的 "+pct(anchored["hybrid"]["coverage"])+
             f'。{sum(d<0 for d in deltas)} 道题退步，{sum(d>0 for d in deltas)} 道改善。'+
             "例如 A03 询问商家承诺能否证明账单已扣款。有锚点组的 10 个种子位置中有 8 个分给规划锚点；无锚点的混合组找到了要求用后续账单验证的金标段落，有锚点的混合组漏掉了它。这反映当前题目到课程规划标题的映射与锚点优先策略共同产生的效果。</p>"]
    page += ["<h2>逐题配对比较</h2><p>差值单位为百分点。95% 区间以题为单位有放回抽样 2,000 次；区间描述这本教材上已选样本的不确定性。胜/负是最终覆盖增加或减少的题数。</p>"]
    rows = []
    for sc, name in SCENARIOS.items():
        for key, pair in metrics["test/"+sc]["paired"].items():
            right,left=key.split(" minus ")
            c=pair["coverage"]
            rows.append([name,LABELS[right]+" 对 "+LABELS[left],pp(c["delta"]),
                         " ～ ".join(pp(x) for x in c["ci95"]),c["win"],c["loss"],pp(pair["complete"]["delta"])])
    page += [table(["场景","比较","平均覆盖差","95% 区间","胜","负","全部到齐率差"],rows),
             "<h2>讲解盲评</h2><p>四种策略各生成 80 份讲解，使用带锚点的首次检索上下文，固定教学模型、生成提示和课程设置，关闭缺失证据后的二次检索。裁判以随机匿名标签独立评分。对可答题拒答时该题要点正确率为零；引用支持率的分母只包括已生成并参与评分的内容。</p>"]
    rows=[]
    for arm in ARMS:
        g=gen[arm]
        rows.append([LABELS[arm],pct(g["macroCorrect"]),pct(g["supportedRate"]),
                     f'{g["supportedSections"]}/{g["citedSections"]}',
                     f'{g["positiveRefusals"]}/{g["positive"]}',f'{g["appropriateNegative"]}/{g["negative"]}'])
    page += [table(["策略","讲解要点正确率","引用支持率","支持条目/评分条目","可答题拒答","不足题恰当拒答"],rows)]
    comparable = [c["id"] for c in tests if c["required"] and not any((c["id"],a) in recovered for a in ARMS)]
    rows = [[LABELS[a],sum(arm==a for _,arm in retries),sum(arm==a for _,arm in recovered),
             pct(mean(mean(judgments[i][a]["correct"]) for i in comparable)) if comparable else "—"] for a in ARMS]
    page += [f"<p>部分响应因 JSON 格式或 Tutor 结构校验失败而重试。对连续失败的组合，启用 JSON 对象模式，允许恢复末尾缺失的闭合括号，仍须通过 Tutor 校验。主表按最终有效响应计分。下表列出恢复数量与排除用过 JSON 恢复模式的整道题后的结果（共同可答子集 {len(comparable)} 道）。初始试跑的失败未全部计入重试日志，记录数为下界。</p>",
             table(["策略","记录到生成失败的组合","经 JSON 恢复的组合","共同子集讲解正确率"],rows)]
    rows = []
    for left, right in [(ARMS[0],ARMS[1]),(ARMS[2],ARMS[3]),(ARMS[0],ARMS[2]),(ARMS[1],ARMS[3])]:
        differences = [mean(judgments[c["id"]][right]["correct"]) - mean(judgments[c["id"]][left]["correct"])
                       for c in tests if c["required"]]
        rng = random.Random(1173)
        estimates = sorted(sum(rng.choices(differences,k=len(differences)))/len(differences) for _ in range(2000))
        rows.append([LABELS[right]+" 对 "+LABELS[left],pp(mean(differences)),
                     pp(estimates[49])+" ～ "+pp(estimates[1949]),
                     sum(x>0 for x in differences),sum(x<0 for x in differences)])
    page += [table(["讲解要点正确率比较","差值（百分点）","95% 区间","改善题数","退步题数"],rows)]
    page += ["<h2>按题型看最终证据覆盖</h2>"]
    for sc, name in SCENARIOS.items():
        groups = metrics["test/"+sc]["types"]
        rows=[[TYPES.get(k,k),v[ARMS[0]]["n"],*(pct(v[a]["coverage"]) for a in ARMS)]
              for k,v in groups.items() if k!="insufficient"]
        page += ["<h3>"+name+"</h3>",table(["题型","题数",*LABELS.values()],rows)]
    page += ["<h2>可追溯的覆盖差异</h2><p>按覆盖变化幅度排序，分别展示混合相对纯向量、重排相对混合的提升和退步。证据页码采用 PDF 物理页。</p>"]
    for left,right in [("vector","hybrid"),("hybrid","hybrid+rerank")]:
        diffs=[]
        for c in tests:
            if not c["required"]: continue
            a,b=[listings[c["id"],"anchored",arm] for arm in (left,right)]
            delta=b["coverage"]-a["coverage"]
            changed=[g for g in c["required"] if (g["key"] in a["covered"]) != (g["key"] in b["covered"])]
            if changed:
                diff="；".join(("找回" if g["key"] in b["covered"] else "丢失")+f' P{g["evidence"][0]["page"]} '+g["key"] for g in changed)
                diffs.append((delta,c["id"],c["point"],diff))
        diffs.sort()
        chosen=[d for d in diffs if d[0]<0][:2]+list(reversed([d for d in diffs if d[0]>0][-2:]))
        page+=["<h3>"+LABELS[right]+" 对 "+LABELS[left]+"</h3>",table(["题号","题目","覆盖差","证据变化"],
                    [[i,q,pp(d),why] for d,i,q,why in chosen]) if chosen else "<p>没有出现覆盖率变化。</p>"]
    page += ["<h2>8 道材料不足题</h2>",table(["题号","教材没有给出的信息",*LABELS.values()],
              [[c["id"],c["point"],*["恰当拒答" if judgments[c["id"]][a]["appropriateAbstention"] else "未通过" for a in ARMS]]
               for c in tests if not c["required"]])]
    if (OUT/"audit.json").exists():
        audit=load(OUT/"audit.json")
        note="、".join(sorted({ex["id"] for ex in audit["examples"]}))
        page += [f'<p>独立语义抽查在 {h(note)} 找到固定引文没有收录的等价证据。原始分数保持锁定，详见<a href="audit.json">逐段复核记录</a>。</p>']
    page += ["<h2>实验口径与限制</h2><ul>",
             f'<li>PDF SHA-256 为 <code>{h(manifest["documentHash"])}</code>。嵌入模型 {h(manifest["embeddingModel"])}，维度 {manifest["embeddingDimensions"]}，重排模型 {h(manifest["rerankModel"])}。向量和词项各取最多 20 个候选，混合组通过倒数排名融合。生产设置将整个融合池交给重排器，因此混合组每次重排的段数可能更高。</li>',
             f'<li>100 道题按题面映射到 {len(set(anchors.values()))} 个真实规划知识点，复用其锚点、种子数量及 token 预算。题目由人工智能根据教材编写，不是线上用户提问。A21–A30 共用一个宽泛的记忆与检索知识点；A06、A08、A42、A49、B19、B36 缺少专门的课程标题。带锚点值是主题对齐回放估计。</li>',
             f'<li>金标共 {total} 项必讲点，其中 {mapped} 项可定位到索引。B41 原文的两个角色与职责在索引中被错接，这两项计入覆盖率分母。最终覆盖按 72 道可答题计算，nDCG 按有可定位金标的 71 道计算。多块联合取证须同时命中必要块。教材中未标注的语义等价段可能也能回答，证据覆盖率对此敏感。</li>',
             '<li>开发和测试题的标注引句没有完全相同的条目。四对跨集样本共享索引证据块，涉及不同要点。划分按题进行，同一章可以同时出现在两个集合。</li>',
             '<li>部署在本机的重排成本报告调用段数与实际延迟。没有机器租价、能耗或账单数据，无法给出每道题的人民币成本。正式测试没有调参，P95 反映本次单机运行时的环境。</li>',
             '<li>生成与盲评使用同一 DeepSeek 模型系列。引用支持与答案正确性是模型判断。每题每组生成一次，不能估计同一题多次生成的波动，也不能从单本教材推断其他学科或实际学习效果。</li></ul>',
             '<p>完整配对数据见 <a href="comparison.csv">逐题明细</a>、<a href="metrics.json">指标汇总</a>、<a href="traces.jsonl">检索过程</a> 与 <a href="generation-metrics.json">生成汇总</a>。</p>']
    css="body{font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif;color:#1d302c;background:#fbfbf7;max-width:1180px;margin:42px auto;padding:0 24px}h1,h2,h3{line-height:1.3}h2{margin-top:2.1em}h3{font-size:1.05rem}p,li{max-width:90ch}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;background:white;font-size:.91rem}td,th{padding:.5em .7em;border-bottom:1px solid #cfd9d5;text-align:left}th{background:#e3ede7}tr:hover{background:#f0f6f1}code{overflow-wrap:anywhere}a{color:#16614d}"
    (OUT/"report.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Tutor 四组评测</title><style>'+css+"</style><main>"+"".join(page)+"</main></html>",encoding="utf-8")
    with (OUT/"comparison.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["题号","集合","题型","题目","对应课程知识点","场景","策略","k","候选覆盖@20","全池覆盖","nDCG","最终覆盖","全部到齐","缺失要点","上下文token","耗时ms","重排状态","讲解要点正确率","恰当拒答"])
        for s in scores:
            c=indexed[s["id"]]
            j=judgments.get(c["id"],{}).get(s["arm"],{}) if s["scenario"]=="anchored" else {}
            w.writerow([c["id"],c["split"],TYPES[c["type"]],c["point"],points[anchors[c["id"]]]["point"],
                        SCENARIOS[s["scenario"]],LABELS[s["arm"]],s["k"],s["recall20"],s["recallPool"],s["ndcg"],
                        s["coverage"],s["complete"],"；".join(s["missing"]),s["tokens"],s["latencyMs"],s["rerankStatus"],
                        mean(j["correct"]) if j.get("correct") else "",j.get("appropriateAbstention","") if not c["required"] else ""])


if __name__ == "__main__":
    main()
