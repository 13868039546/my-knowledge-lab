# 实验报告：基于贝叶斯网络与决策树的疾病诊断系统

| 项目 | 内容 |
|---|---|
| 实验名称 | 知识表达与推理 · 疾病诊断系统 |
| 日期 | 2026-12-01 |
| 姓名 / 学号 | （请填写） |
| 教程 | <https://relumeow.top/AIIntroduceCourse/ch4-kr/tutorial.html> |
| Playground | <https://relumeow.top/AIIntroduceCourse/ch4-kr/playground.html> |
| **GitHub 仓库** | **<https://github.com/13868039546/my-knowledge-lab>** |
| 本地项目 | `my-knowledge-lab/`，已推送到 GitHub `main` 分支（提交 `1c4fb11`） |

> 本系统仅用于教学，不构成医疗建议或临床决策依据。类别后验以本教学子集与模型假设为条件；叶节点比例是训练集频率，不是临床确诊概率。

---

## 1. 实验目标

1. 阅读教程，理解两种知识表达方式：贝叶斯网络用图与条件概率表保存依赖，再通过变量消元回答后验查询；决策树用信息增益从病例中学出可解释的判断路径。
2. 动手玩 playground：同一病例切换“贝叶斯网络 / 决策树 / 实验对照”，修改证据与参数，观察后验排序、判定路径和留出集评估的变化。
3. 只使用课程数据 `data/ddxplus.js`，从空目录实现两个模型，搭建一个可交互的疾病诊断系统，并在测试集上评估。
4. 生成可视化报告、截图，整理代码与文档，准备上传 GitHub。

## 2. 教程阅读与 Playground 操作记录

### 2.1 教程核心机制

- **数据表示**：每条训练记录为 `[年龄, 性别编码, 疾病索引, 证据位掩码]`，第 `bit` 个症状由 `(mask >> bit) & 1` 解码。年龄被分到 4 个离散段以便 ID3 开分支。想表达“不知道”时，直接从证据字典中省略该键，而不是填 0。
- **贝叶斯网络**：结构预先设为星形 `Disease → 16 个二值证据`，给定疾病后假设证据条件独立。用训练计数加拉普拉斯平滑估计 CPT：
  - `P(D) = (count(D) + α) / (N + α·类别数)`
  - `P(e=1 | D) = (count(e=1, D) + α) / (count(D) + 2α)`
- **变量消元**：因子用 `(scope, table)` 表示；`restrict` 固定已观测证据，`multiply` 按共享变量对齐相乘，`sum_out` 对隐藏变量求和。最后只剩疾病变量，归一化得到后验。未观测变量被求和，因此“不知道”与“否”是两种不同输入。
- **ID3 决策树**：用熵 `H = -Σp·log₂p` 衡量标签混杂，用信息增益 `H(父) - Σ(子集占比·H(子集))` 选分裂特征；逐层递归，并用 `max_depth` 与 `min_leaf` 做预剪枝。缺失取值走不到对应分支时，停在当前节点并回退到多数类。
- **推理策略对照**：教程还比较了枚举法、变量消元和似然加权；本实现采用精确变量消元，评估时用与之等价的星形网络快速公式。

教程核心代码段截图（本地副本，锚点 `#inference`）：

![教程变量消元代码](screenshots/tutorial-core.png)

教程首页截图：

![教程首页](screenshots/tutorial.png)

### 2.2 Playground 交互观察

1. 打开工作台，选择测试病例 `test-156`，在“01 贝叶斯网络”模式中用“下一步”逐步查看证据如何进入 CPT、如何限制因子、如何归一化后验。该病例完整证据下，上呼吸道感染后验接近 100%。
2. 点击某个证据的“不知道”，观察症状节点由“是/否”变为未观测；贝叶斯网络仍给出后验，而决策树在对应特征处出现回退。
3. 切到“02 决策树”，沿树查看依次检查的特征、叶节点类别与覆盖样本数；把 `max_depth` 从 4 调到 2，树规模变小，预测路径变短。
4. 切到“03 实验对照”，点击“运行 1,000 例评估”，得到：贝叶斯网络 **97.8%**、预剪枝决策树 **85.8%**、未限制决策树 **96.5%**。

![Playground 贝叶斯模式](screenshots/playground-bn.png)

![Playground 对照模式与评估](screenshots/playground-compare.png)

### 2.3 网络异常的处理

截图时原站 HTTPS 偶发 `ERR_QUIC_PROTOCOL_ERROR` / 连接重置。按教程允许的方式，把 `playground.html`、`tutorial.html` 及 `data/ddxplus.js`、`project/core.js`、`studio.js` 复制到项目的 `web/course/` 目录，通过本地 HTTP 服务继续操作与截图；原网页链接仍然保留在 README 与本报告中。

## 3. 数据集

| 项目 | 数值 |
|---|---|
| 文件 | `data/ddxplus.js`（`window.DDXPLUS = {...}`） |
| 训练 / 测试 | 4,000 / 1,000 |
| 疾病类别 | urti 上呼吸道感染、bron 支气管炎、pneu 肺炎、flu 流感、sinu 过敏性鼻窦炎（各 800/200） |
| 证据 | 16 个二值症状/风险因素（鼻塞流涕、咽痛、咳嗽、咳痰、呼吸困难、寒战、多汗、肌肉酸痛、食欲下降、乏力、夜间加重、喘鸣、吸烟、COPD 史、二手烟、接触史） |
| 附加字段 | 年龄（分箱）、性别（0 女 / 1 男） |

注意：类别经过等量抽样，训练集中的类别比例不能代表真实发病率；数据没有原始患者 ID、抽样脚本或随机种子。

## 4. 系统实现

### 4.1 项目结构

```
my-knowledge-lab/
├── data/ddxplus.js
├── python-lab/{data.py,bayes.py,tree.py,engine.py,run.py,server.py}
├── web/{index.html,style.css,app.js,course/}
├── outputs/{report.html,missing.html,evaluation.html,report.json}
├── screenshots/
└── REPORT.md
```

各模块职责：

- `data.py`：解析包装 JSON，位掩码解码，年龄分箱，返回 `train/test/features/labels`。
- `bayes.py`：`estimate_network` 估计 CPT；`restrict/multiply/sum_out/infer` 完成变量消元；`infer_fast` 是星形网络等价快速公式。
- `tree.py`：`entropy`、`score_split`、`build_tree`、`predict`、`rules`、`tree_size`。
- `engine.py`：`DiagnosisLab` 统一训练/推理/评估，缓存树与评估结果。
- `run.py`：命令行生成单病例 HTML/JSON 报告。
- `server.py`：`ThreadingHTTPServer` 提供静态页面与 `/api/*` 接口。

### 4.2 运行方式

```bash
py -3 python-lab/run.py --case 156 --html outputs/report.html
py -3 python-lab/run.py --case 156 --hide E_123 --html outputs/missing.html
py -3 python-lab/run.py --case 156 --evaluate --html outputs/evaluation.html
py -3 python-lab/server.py   # 然后访问 http://127.0.0.1:8765/
```

### 4.3 交互设计

左侧选择测试病例并逐个切换证据的“是 / 否 / 不知道”，可编辑年龄、性别和树参数；中间并排显示五类疾病的后验概率条与决策树判定路径（可展开变量消元的中间因子）；右侧汇总两种模型的结论，并可一键运行留出集评估、切换混淆矩阵。

## 5. 项目运行截图

### 5.1 主界面：test-156 的完整证据

后验最高的类别是上呼吸道感染；决策树沿 `COPD 史=否 → 乏力=否 → 咽痛=是 → 咳嗽=否` 得到同一结论，叶节点覆盖 729 条训练样本，多数类比例 84.9%。

![自建系统主界面](screenshots/system-main.png)

### 5.2 缺失证据：把 COPD 史改为“不知道”

贝叶斯网络对未观测变量求和，后验排序基本不变；决策树在根节点找不到对应分支，回退到根节点多数类（支气管炎，20.0%）。这直观展示了两种知识表达对“未知”的不同处理。

![缺失证据下的模型行为](screenshots/system-missing.png)

### 5.3 留出集评估

1000 例测试集结果与原版工作台一致：贝叶斯网络 97.8%，预剪枝树 85.8%，未限制树 96.5%。默认预剪枝树有 17 个节点、9 个叶子、深度 4。

![自建系统评估结果](screenshots/system-evaluation.png)

命令行生成的报告示例（HTML，可离线打开）：

- `outputs/report.html` · `outputs/missing.html` · `outputs/evaluation.html`

## 6. 结果与分析

| 模型 | 准确率 | 规模 / 说明 |
|---|---:|---|
| 贝叶斯网络（星形，α=1） | 97.8% | 17 个节点；精确变量消元；完整证据下后验非常集中 |
| ID3 决策树（max_depth=4, min_leaf=8） | 85.8% | 17 节点 / 9 叶 / 深度 4；规则可读、抗缺失能力依赖回退 |
| ID3 决策树（不设深度与最小叶限制） | 96.5% | 拟合更细，规则更长，泛化略有提升但可解释性下降 |

分析：

1. 本教学子集在给定疾病后症状近似条件独立，星形朴素贝叶斯后验非常尖锐，因此准确率最高；但这是模型假设与数据生成方式共同作用的结果，不代表真实临床场景。
2. 预剪枝限制了树的复杂度，牺牲了约 12 个百分点准确率，换来更少的节点和更稳定的规则；把 `min_leaf` 从 8 降到 1、深度放开后，测试准确率升到 96.5%，说明该数据集中存在需要较深路径才能区分的病例。
3. 缺失值实验显示：概率模型天然通过“求和”处理未知变量；树模型只能停在中间节点用多数类回退。前者输出连续置信度，后者输出硬分类，二者适合不同解释需求。
4. 变量消元轨迹表明：14 个未观测证据被逐个消去，每个隐藏因子的乘积行数较小；若换成一般网络，中间因子可能随变量数指数增长，需要选择好的消元顺序或改用近似推理。

## 7. 遇到的问题与解决

| 问题 | 解决 |
|---|---|
| `web_fetch` 与原站 HTTPS 偶发连接重置 | 改用 `curl` 下载 HTML/JS/数据；浏览器截图失败时复制页面到本地服务复现 |
| 课程 CSS 文件被站点拒绝直接下载 | 为本地教程副本补充内联样式，保证代码段落可读；不影响数据与逻辑 |
| 评估脚本最初把标签字符串误当成元组索引，准确率算出 0 | 修正 `infer_fast(...)[0][0]` 的取值层级，重新运行得到 97.8% |
| 浏览器 CDP 截图偶发网络错误页 | 写截图脚本时按文件大小重试，直到获得完整渲染页面 |
| PowerShell 中文显示乱码 | 下载文件按 UTF-8 显式解码，报告与源码统一 UTF-8 |

## 8. 总结与心得

这次实验把“知识表达”从抽象概念变成了可运行、可追问的系统。贝叶斯网络部分让我理解了图结构、CPT 与推理的区别：训练只是数数和平滑，推理才是把证据代入联合分布并重新归一化。亲手实现 `restrict → multiply → sum_out` 后，变量消元不再是一句术语，而是能看到每一步输入范围、乘积行数和中间表的具体过程；它也解释了为什么“不知道”要对所有可能取值求和，而不是当作 0。

决策树部分则提供了另一种解释风格：信息增益回答“下一个问题该问什么”，路径回答“为什么这样判”。预剪枝让我体会到模型容量与可解释性之间的取舍——更深的树准确率高，但规则变长、更容易贴合训练样本。缺失值回退也提醒我：树的叶子比例只是训练频率，不能直接当作置信度或临床概率。

把两个模型放进同一个交互界面后，同一个病例可以并排比较：概率模型给出排序与置信度，树模型给出一条清晰的判断链。AI 工具在本次实验中主要用于解释教程概念、排查评估索引错误和生成截图脚本，但核心算法、数据解码与页面结构都按教程从零实现并逐项验证。最后把代码、截图和报告整理成可上传的仓库，也让我熟悉了从实验到可复现交付的完整流程。

## 9. GitHub 仓库与推送记录

项目已推送至 <https://github.com/13868039546/my-knowledge-lab>，分支 `main`，提交 `1c4fb11`（`feat: bayesian network and ID3 disease diagnosis lab`），共 29 个文件。仓库可直接查看源码、截图与本报告。

如需在另一台机器重新上传，可执行：

```bash
cd my-knowledge-lab
git init
git add .
git commit -m "feat: bayesian network and ID3 disease diagnosis lab"
git branch -M main
git remote add origin https://github.com/13868039546/my-knowledge-lab.git
git push -u origin main
```

若已配置过 `origin`，把 `git remote add origin` 改成 `git remote set-url origin ...`。若仓库名不同，请同步修改命令地址与第 1 节表格中的仓库链接。
