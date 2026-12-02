# Tutor 四组 RAG 离线评测

本次使用李博杰《深入理解 AI Agent：设计原理与工程实践》制作 100 道题。正式集有 72 道可回答题和 8 道材料不足题。下表为正式集带课程锚点回放的结果。

| 策略         | 候选证据 Recall@20 | 最终上下文覆盖率 | 讲解要点正确率 | 检索 P95 |
| ------------ | -----------------: | ---------------: | -------------: | -------: |
| 纯向量       |              82.6% |            58.3% |          77.8% |  0.43 秒 |
| 纯向量＋重排 |              82.6% |            63.9% |          79.2% |  1.80 秒 |
| 混合         |              94.4% |            66.7% |          82.6% |  1.09 秒 |
| 混合＋重排   |              94.4% |            68.1% |          82.6% |  3.05 秒 |

四组对 8 道材料不足题均恰当拒答。混合检索加重排后，5 道可答题的讲解改善、5 道退步、62 道持平。本机评测中，混合检索单独使用取得相同的平均讲解正确率和较低的 P95 延迟。完整结果包括无锚点对照、按题型拆分、置信区间与语义复核。[逐题明细](output/comparison.csv) · [HTML 报告](output/report.html) · [证据复核](output/audit.json)

## 数据与实验设置

本评测使用同一本 324 页中文教材的 Tutor 课程索引。语料指纹、模型和版本记录在 `output/index.json`。本次索引有 968 个文本块，嵌入模型为 1024 维 `bge-m3`，重排模型为 `BAAI/bge-reranker-v2-m3`。

| 数据                               | 开发集 | 锁定测试集 |
| ---------------------------------- | -----: | ---------: |
| 可回答                             |     18 |         72 |
| 材料不足                           |      2 |          8 |
| 四策略 × 两场景的检索调用          |    160 |        640 |
| 带锚点场景生成的讲解或证据不足响应 |      0 |        320 |

`data/part-a.json` 和 `data/part-b.json` 分别覆盖教材前后半册。每条的 `chapter + " " + point` 构成评测查询，`split` 标记集合，`type` 标记题型。可回答题的 `required` 列出必讲要点。每个要点下的 `evidence` 给出可以独立支撑它的原文引句和从 1 起算的 PDF 物理页码。材料不足题的 `required` 为空，`missing` 说明教材缺少的信息。

每道题运行向量、向量加重排、混合、混合加重排四组。向量和词项检索各取最多 20 段。混合组用倒数排名融合（RRF）去重，完整融合池最多 40 段。重排读取当前池里的全部候选。每组分别运行无锚点检索和带锚点回放，保留同一题的种子段数与 token 预算。默认课程规则按知识点配置 4 或 10 个种子，并在预算内补入邻段。

`output/anchor-map.json` 将手写题映射到已有的真实课程规划知识点，用对应点的锚点与预算回放。映射只参考题面与 `output/points.json` 中的 42 个规划点标题，100 题共使用其中 33 个。部分主题在课程中仅有宽泛的对应项。这个场景衡量手写题套用真实课程锚点的效果。

## 在已有日志上复算

从 `morphic` 仓库根目录运行。已有检索轨迹和盲评分时，下面的命令只需本地 Python 3.9+。

```powershell
python evals/tutor-rag/score.py --frozen-qrels
python evals/tutor-rag/blind.py --summary-only
python evals/tutor-rag/report.py
python evals/tutor-rag/verify.py
```

`output/qrels.json` 给出要点与索引块的对应关系。`scores.json` 和 `metrics.json` 分别给出逐题分数与汇总，`generation-metrics.json` 给出讲解盲评汇总。打开 `output/report.html` 看报告，打开 `output/comparison.csv` 可筛选题目、场景和策略。

仓库提供带物理页码的标注短引文、块 ID、逐次检索轨迹、讲解及匿名评分。教材原件和完整索引正文保存在本地。重新校验原文与块的对应关系，或重新向模型生成讲解、评判引用时，需要先从持有该教材的课程导出 `output/chunks.json`。

实测时的本地 Tutor 使用逐知识点生成。发布时的主分支 `001a400` 将章节生成逻辑放在服务内部。为复现实测，`runtime/` 保留本次用到的章节检索参数、讲解提示、响应结构和校验流程，检索仍调用 Tutor 的检索入口。评估脚本显式设置四组的 `rerank`，独立于部署的默认开关。

## 重新运行检索、生成与裁判

1. 检索使用本地 Docker Compose 服务和既有课程数据库。现有部署须具备 Tutor PostgreSQL、嵌入和重排服务，以及包含 `tsx` 的 `morphic:tutor-local` 镜像。仓库根目录的 `.env.local` 提供连接配置。课程必须只有该文件，并已完成索引和知识点规划。默认读取本次课程；另一个部署可在容器中设置 `EVAL_COURSE_ID`、`EVAL_USER_ID`。另建课程时，先运行 `--snapshot` 取得新规划点，按题面与标题重新建立 `anchor-map.json`，再用新切块校验金标。
2. 以下 PowerShell 命令使用当前部署的容器名。首次在已有索引上操作可在最后追加 `--snapshot` 只导出索引，或用 `--probe` 对一个真实规划点试跑四组。修改模型、索引或预算后需使用新的输出目录。要保留原实验全部结果，可在独立的工作副本中运行，仅将适用于该课程的 `anchor-map.json` 放入新副本的 `evals/tutor-rag/output`。

```powershell
docker start morphic-stack-postgres-1 morphic-stack-tutor-embedding-1 morphic-stack-tutor-reranker-1
docker compose run --no-deps --rm --pull never --entrypoint node -v './lib:/app/lib:ro' -v './evals/tutor-rag:/app/evals/tutor-rag' morphic --import tsx evals/tutor-rag/run.ts
python evals/tutor-rag/score.py
```

容器以 `/app` 为工作目录，`output/traces.jsonl` 通过挂载直接保存到宿主机。运行器检查 PDF 哈希和索引版本，逐题轮换四组的执行顺序，按输入指纹跳过已完成记录。

3. 生成与盲评使用配置好的 DeepSeek 接口，会向该服务发送教材摘录并消耗 API 额度。宿主机需要带 `--env-file` 支持的 Node.js、项目依赖（含 `tsx`），以及 Python。生成使用 Tutor 的模型配置。盲评从 `OPENAI_COMPATIBLE_MODELS` 取首项，并读取 `OPENAI_COMPATIBLE_API_BASE_URL`、`OPENAI_COMPATIBLE_API_KEY`。环境未注入密钥时，盲评脚本使用 Python 的 `python-dotenv` 读取仓库根目录的 `.env.local`。在仓库根目录运行：

```powershell
node --import tsx --env-file=.env.local evals/tutor-rag/lessons.ts --follow
python -X utf8 evals/tutor-rag/blind.py --watch --workers 6
python evals/tutor-rag/report.py
```

`lessons.ts` 使用带锚点的正式测试轨迹，固定第一次检索的最终证据，关闭缺证时的二次检索。每题每组生成一次，成功记录保存在 `output/lessons`。`blind.py` 等待每题四组齐备，对组名作逐题随机置换，要求裁判按相同判据独立评分，可打平；结果写入 `output/judgments`。两步均可对同一批输入续跑。

## 计分与限制

如有组合连续四次未通过生成校验，使用 `node --import tsx --env-file=.env.local evals/tutor-rag/lessons.ts --json-recovery --follow` 单独恢复这些组合。该入口使用相同讲解、证据与模型，要求供应商输出 JSON 对象，并可修复末尾的闭合符。Tutor 继续校验完整内容；受影响的组合在讲解文件里记录 `formatMode`。生成评分反映最终取得的合格输出。完成盲评后运行 `python evals/tutor-rag/report.py` 和 `python evals/tutor-rag/verify.py`，生成 HTML、逐题 CSV 和完整性清单。

- **证据覆盖**按题计算“已覆盖必讲点数 / 必讲点总数”，再对可答题取平均。候选指标分别看重排前排名的前 20 段和全池；最终覆盖和全部到齐率使用装入上下文的实际块 ID。多个等价引句命中任一即可。跨块引句需要全部必要块到齐。
- **nDCG@K** 使用重排后的排名及该题实际种子数 K。能单独支撑某要点的块得 2，标为部分支持或组成跨块证据的单块得 1，其余按 0 计。四个策略差值在同一道题上配对，并用 2,000 次按题有放回重采样报告 95% 区间。
- **解析缺失**。143 个必讲点中有 141 个可定位。遇到 PDF 文本次序与索引不同的引句，`indexQuotes` 保存复核过的索引定位片段。B41 的“分神”和“分身”在索引里被错接到对方的职责，两项证据记作 `indexLoss`。正式测试的覆盖率含全部 72 道可答题，nDCG 的有效样本为 71 道。其他未标注的同义段落仍可能正确支撑回答。
- **讲解质量**。可答题以每题必讲点的正确比例取宏平均。引用支持率以实际生成、带引用的讲解段落为分母，同时报告可答题拒答数；材料不足的 8 题单列恰当拒答数。生成与裁判采用同系列模型，属于模型盲评。
- **适用范围**。本次按题划分同一本教材，开发与测试有 4 对题共用证据块、原文标注引句无完全重合。结果适用于该教材和当前课程索引。P50/P95 与每次重排输入段数反映本次运行环境和工作量；要计算货币成本，还需机器单价或实际账单。
