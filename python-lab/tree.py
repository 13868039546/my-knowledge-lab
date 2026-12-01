"""ID3 分类树：信息增益选分裂，深度与最小叶样本数预剪枝。"""

from collections import Counter, defaultdict
from math import log2


def entropy(rows):
    """标签熵 H = -sum(p * log2(p))，纯节点熵为 0。"""
    counts = Counter(row["label"] for row in rows)
    return -sum(
        (count / len(rows)) * log2(count / len(rows))
        for count in counts.values()
    )


def score_split(rows, feature):
    """返回 (信息增益, {取值: 子集})。"""
    groups = defaultdict(list)
    for row in rows:
        groups[row["x"][feature]].append(row)
    remaining = sum(
        len(group) / len(rows) * entropy(group)
        for group in groups.values()
    )
    return entropy(rows) - remaining, dict(groups)


def majority(counts):
    """同票时按疾病代码排序，保证结果稳定。"""
    return min(counts, key=lambda key: (-counts[key], key))


def build_tree(rows, features, max_depth=4, min_leaf=8):
    """递归建树。每个内部节点也保存多数类，用于缺失值回退。"""
    if not rows or min_leaf < 1 or (max_depth is not None and max_depth < 0):
        raise ValueError("检查训练集、深度或最小叶样本数")

    def grow(subset, available, depth):
        counts = Counter(row["label"] for row in subset)
        label = majority(counts)
        node = {"label": label, "counts": dict(counts), "n": len(subset)}
        if len(counts) == 1 or (max_depth is not None and depth >= max_depth):
            return node

        best_gain = 1e-9
        best = None
        for feature in available:
            gain, groups = score_split(subset, feature)
            if (len(groups) > 1
                    and min(len(group) for group in groups.values()) >= min_leaf
                    and gain > best_gain):
                best_gain, best = gain, (feature, groups)
        if best is None:
            return node

        feature, groups = best
        remaining = [key for key in available if key != feature]
        node.update({
            "feature": feature,
            "gain": best_gain,
            "children": {
                value: grow(group, remaining, depth + 1)
                for value, group in groups.items()
            },
        })
        return node

    return grow(rows, list(features), 0)


def predict(node, evidence):
    """沿树走一条路径；未知取值或缺失特征停在当前节点并回退多数类。"""
    path = []
    while "children" in node:
        feature = node["feature"]
        value = evidence.get(feature)
        child = node["children"].get(value)
        path.append({"feature": feature, "value": value, "fallback": child is None})
        if child is None:
            break
        node = child
    label = node["label"]
    return {
        "label": label,
        "path": path,
        "counts": node["counts"],
        "n": node["n"],
        "confidence": node["counts"][label] / node["n"],
        "fallback": bool(path and path[-1]["fallback"]),
    }


def rules(node, conditions=()):
    """遍历全部叶子，输出 IF-THEN 规则及训练覆盖率。"""
    if "children" not in node:
        return [{
            "conditions": list(conditions),
            "label": node["label"],
            "n": node["n"],
            "confidence": node["counts"][node["label"]] / node["n"],
        }]
    return [
        rule
        for value, child in node["children"].items()
        for rule in rules(child, conditions + ((node["feature"], value),))
    ]


def tree_size(node):
    if "children" not in node:
        return {"nodes": 1, "leaves": 1, "depth": 0}
    children = [tree_size(child) for child in node["children"].values()]
    return {
        "nodes": 1 + sum(child["nodes"] for child in children),
        "leaves": sum(child["leaves"] for child in children),
        "depth": 1 + max(child["depth"] for child in children),
    }
