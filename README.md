# DxLab · 疾病诊断知识表达系统

基于课程 DDXPlus 教学子集，从零实现的**贝叶斯网络 + ID3 决策树**疾病诊断系统。只用 Python 标准库完成数据解码、CPT 估计、变量消元、信息增益建树、预剪枝、留出集评估与可视化交互界面。

> 仅用于教学，不构成医疗建议或临床决策依据。

## 一、环境

- Python 3.9+（已在 Python 3.13 验证）
- 无第三方依赖；浏览器需支持 ES6 + Fetch

## 二、运行

在项目根目录执行：

```bash
# 1. 命令行生成单病例报告（贝叶斯后验 + 决策树路径）
py -3 python-lab/run.py --case 156 --html outputs/report.html

# 2. 模拟缺失证据：把 COPD 史 E_123 设为未观测
py -3 python-lab/run.py --case 156 --hide E_123 --html outputs/missing.html

# 3. 在 1000 例留出测试集上评估并生成报告
py -3 python-lab/run.py --case 156 --evaluate --html outputs/evaluation.html

# 4. 启动交互式诊断系统
py -3 python-lab/server.py
# 浏览器打开 http://127.0.0.1:8765/
```

Windows 若 `py -3` 不可用，可改用 `python3` 或 `python`。

## 三、项目结构

```
my-knowledge-lab/
├── data/ddxplus.js          # 课程数据：4000 训练 / 1000 测试，5 类疾病，16 位症状掩码
├── python-lab/
│   ├── data.py              # 解析 window.DDXPLUS，位掩码解码，年龄分箱
│   ├── bayes.py             # 星形 BN 的 CPT 估计 + restrict/multiply/sum_out 变量消元
│   ├── tree.py              # 熵、信息增益、ID3 建树、预测回退、规则提取
│   ├── engine.py            # 组装模型、推理、评估（含贝叶斯等价快速公式）
│   ├── run.py               # CLI：病例推理 + HTML/JSON 报告
│   └── server.py            # 本地 HTTP 服务：静态页面 + JSON API
├── web/
│   ├── index.html           # 交互式诊断界面
│   ├── style.css
│   ├── app.js
│   └── course/              # 教程与 playground 的本地副本（便于离线复现/截图）
├── outputs/                 # 命令行生成的 HTML 报告与 JSON 结果
├── screenshots/             # 实验截图
└── REPORT.md                # 实验报告
```

## 四、HTTP 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/meta` | 特征/疾病名称映射与样本数 |
| GET | `/api/cases` | 测试集病例列表 |
| GET | `/api/case/<index>` | 单条病例的原始证据 |
| POST | `/api/predict` | `{"evidence": {...}, "depth": 4, "min_leaf": 8, "case_index": 156}` |
| POST | `/api/evaluate` | 返回三种模型的准确率与混淆矩阵 |

证据取值：`1` = 已观测存在，`0` = 已观测不存在，`null` = 未观测（贝叶斯网络对该变量求和，决策树走不到分支时回退到当前节点多数类）。

## 五、模型要点

- 结构预先给定：`Disease -> E_181 ... E_41`（16 个二值证据节点），给定疾病后各证据条件独立。
- CPT 平滑：先验 `P(D) = (count(D)+α)/(N+α·|D|)`；似然 `P(e|D) = (count(e,D)+α)/(count(D)+2α)`。
- 推理：单病例使用 `restrict → multiply → sum_out` 的变量消元，返回完整中间因子轨迹；1000 例评估使用等价快速公式 `P(D|e) ∝ P(D)·∏P(e_i|D)`。
- 决策树：ID3 信息增益选特征，`max_depth` 与 `min_leaf` 做预剪枝；未知特征/未见取值回退到节点多数类。
- 类别比例来自等量抽样，先验不代表真实发病率；箭头只表示模型依赖，不表示医学因果。

## 六、数据来源

- 原版 [DDXPlus](https://github.com/mila-iqia/ddxplus)（Tchango et al.）
- 课程网页：<https://relumeow.top/AIIntroduceCourse/ch4-kr/tutorial.html>
- 交互工作台：<https://relumeow.top/AIIntroduceCourse/ch4-kr/playground.html>
