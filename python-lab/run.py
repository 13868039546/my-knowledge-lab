"""命令行实验：对一条测试病例生成贝叶斯后验 + 决策树路径的 HTML 报告。"""

import argparse
import json
from html import escape
from pathlib import Path

from engine import DiagnosisLab

NOTICE = "本系统仅用于教学，不构成医疗建议或临床决策依据。"


def label_value(value):
    return {1: "是", 0: "否", None: "不知道"}.get(value, str(value))


def render_report(result, features, labels):
    def name(key):
        return escape(features.get(key, key))

    bars = "".join(
        f'<div class="bar-row"><span>{escape(labels[code])}</span>'
        f'<div class="track"><i style="width:{prob * 100:.2f}%"></i></div>'
        f'<b>{prob:.2%}</b></div>'
        for code, prob in result["posterior"]
    )
    path = "".join(
        f'<li>{name(step["feature"])} = {escape(label_value(step["value"]))}'
        + ('　<span class="tag">缺失回退</span>' if step["fallback"] else "")
        + "</li>"
        for step in result["prediction"]["path"]
    ) or "<li>根节点直接给出分类</li>"
    evidence = "、".join(
        f"{name(key)} = {escape(label_value(value))}"
        for key, value in result["evidence"].items()
    ) or "无"
    rule_list = "".join(
        "<li>IF "
        + " AND ".join(f"{name(key)} = {label_value(value)}" for key, value in rule["conditions"])
        + f' THEN {escape(labels[rule["label"]])}（覆盖 {rule["n"]} 条，置信度 {rule["confidence"]:.1%}）</li>'
        for rule in result["rules"]
    )
    evaluation = ""
    if "evaluation" in result:
        blocks = []
        for title, metrics in result["evaluation"].items():
            head = "".join(f"<th>{escape(labels[code])}</th>" for code in labels)
            rows = "".join(
                "<tr><th>" + escape(labels[code]) + "</th>"
                + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
                for code, row in zip(labels, metrics["matrix"])
            )
            blocks.append(
                f'<h3>{escape(title)} · 准确率 {metrics["accuracy"]:.2%}</h3>'
                f'<table><thead><tr><th>真实 / 预测</th>{head}</tr></thead><tbody>{rows}</tbody></table>'
            )
        evaluation = "<section><h2>留出集评估（1000 例）</h2>" + "".join(blocks) + "</section>"

    size = result["tree_size"]
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>疾病诊断实验报告 · {escape(result.get("case", "自定义病例"))}</title>
<style>
body{{font:15px/1.7 system-ui,"Microsoft YaHei";max-width:900px;margin:32px auto;padding:0 20px;color:#162033;background:#f7f8fc}}
h1{{color:#4c35d8}} section{{background:#fff;border:1px solid #e1e5f0;border-radius:14px;padding:18px 22px;margin:18px 0}}
.bar-row{{display:grid;grid-template-columns:130px 1fr 64px;gap:12px;align-items:center;margin:8px 0}}
.track{{height:14px;background:#e8ebf5;border-radius:9px;overflow:hidden}} .track i{{display:block;height:100%;background:linear-gradient(90deg,#6c5ce7,#3f9dff)}}
.tag{{background:#fff0d6;color:#8a5300;border-radius:6px;padding:1px 6px;font-size:12px}}
table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid #dde3ef;padding:6px 9px;text-align:left}}
details{{margin-top:12px}} code{{background:#f0f2fa;padding:1px 5px;border-radius:4px}}
</style><h1>疾病诊断实验报告</h1><p>{NOTICE}</p>
<section><h2>病例与输入</h2><p>{escape(result.get("case", "自定义病例"))} · 测试标签 {escape(labels.get(result.get("gold"), "未指定"))}</p>
<p>输入证据：{evidence}</p><p>证据联合概率 Z = {result["normalizer"]:.6g}；树规模：{size["nodes"]} 节点 / {size["leaves"]} 叶 / 深度 {size["depth"]}</p></section>
<section><h2>贝叶斯网络后验分布</h2>{bars}
<details><summary>展开变量消元轨迹（{len(result["elimination"])} 步）</summary><pre>{escape(json.dumps(result["elimination"], ensure_ascii=False, indent=2))}</pre></details></section>
<section><h2>决策树判定路径</h2><ol>{path}</ol>
<p>预测：<b>{escape(labels[result["prediction"]["label"]])}</b>，叶内多数类比例 {result["prediction"]["confidence"]:.1%}，节点样本 {result["prediction"]["n"]} 条。</p>
<details><summary>展开全部 IF–THEN 规则</summary><ul>{rule_list}</ul></details></section>
{evaluation}</html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, default=156, help="测试集本地行号")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--min-leaf", type=int, default=8)
    parser.add_argument("--hide", nargs="*", default=[], help="把这些特征设为未观测，例如 E_123")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--html", type=Path, help="输出 HTML 报告路径")
    parser.add_argument("--json", type=Path, help="输出 JSON 结果路径")
    args = parser.parse_args()

    lab = DiagnosisLab()
    row = lab.case(args.case)
    evidence = {key: value for key, value in row["x"].items() if key not in args.hide}
    result = lab.predict(evidence, args.depth, args.min_leaf, args.case)
    if args.evaluate:
        result["evaluation"] = lab.evaluate(args.depth, args.min_leaf)
    if args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(render_report(result, lab.all_features, lab.labels), encoding="utf-8")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "case": result["case"],
        "gold": lab.labels[result["gold"]],
        "top": [(lab.labels[code], round(prob, 4)) for code, prob in result["posterior"][:3]],
        "tree_prediction": lab.labels[result["prediction"]["label"]],
        "tree_size": result["tree_size"],
        "evaluation": None if "evaluation" not in result else {
            key: round(value["accuracy"], 4) for key, value in result["evaluation"].items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
