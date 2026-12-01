"""朴素星形贝叶斯网络：Disease -> 16 个二值证据，含变量消元精确推理。"""

from collections import Counter, defaultdict
from functools import reduce


def estimate_network(rows, features, labels, alpha=1.0):
    """只用训练集估计先验和条件概率表（CPT），使用拉普拉斯平滑。"""
    if not rows or alpha <= 0:
        raise ValueError("训练集不能为空，平滑系数必须为正")

    totals = Counter(row["label"] for row in rows)
    positive = Counter(
        (row["label"], name)
        for row in rows
        for name in features
        if row["x"][name] == 1
    )

    # Disease 无父节点：P(D) = (count(D) + alpha) / (N + alpha * 类别数)
    prior = {
        (label,): (totals[label] + alpha) / (len(rows) + alpha * len(labels))
        for label in labels
    }
    network = {"Disease": {
        "parents": (),
        "domain": tuple(labels),
        "cpt": prior,
    }}

    # 每个证据节点只有一个父节点 Disease；给定类别后各证据条件独立。
    for name in features:
        cpt = {}
        for label in labels:
            p = (positive[label, name] + alpha) / (totals[label] + 2 * alpha)
            cpt[(label, 0)] = 1.0 - p
            cpt[(label, 1)] = p
        network[name] = {
            "parents": ("Disease",),
            "domain": (0, 1),
            "cpt": cpt,
        }
    return network


def restrict(scope, table, evidence):
    """按证据固定因子中的列，并移除该列。"""
    fixed = [(i, evidence[key]) for i, key in enumerate(scope) if key in evidence]
    kept = [i for i, key in enumerate(scope) if key not in evidence]
    return tuple(scope[i] for i in kept), {
        tuple(values[i] for i in kept): weight
        for values, weight in table.items()
        if all(values[i] == value for i, value in fixed)
    }


def multiply(left, right):
    """合并两个因子：共享变量取值相同才相乘。"""
    scope_a, table_a = left
    scope_b, table_b = right
    common = [(i, scope_b.index(key)) for i, key in enumerate(scope_a) if key in scope_b]
    extra = [i for i, key in enumerate(scope_b) if key not in scope_a]
    scope = scope_a + tuple(scope_b[i] for i in extra)
    table = {}
    for a, pa in table_a.items():
        for b, pb in table_b.items():
            if all(a[i] == b[j] for i, j in common):
                table[a + tuple(b[i] for i in extra)] = pa * pb
    return scope, table


def sum_out(factor, variable):
    """对隐藏变量求和（边缘化），从因子中消去该变量。"""
    scope, table = factor
    index = scope.index(variable)
    result = defaultdict(float)
    for values, weight in table.items():
        result[values[:index] + values[index + 1:]] += weight
    return scope[:index] + scope[index + 1:], dict(result)


def infer(network, query, evidence, order=None):
    """变量消元：返回 (按概率降序的后验, 归一化分母 Z, 消元记录)。"""
    if query not in network or query in evidence:
        raise ValueError("查询变量必须存在且未被观测")
    for key, value in evidence.items():
        if key not in network or value not in network[key]["domain"]:
            raise ValueError(f"非法证据 {key}={value}")

    hidden = [key for key in network if key != query and key not in evidence]
    order = hidden if order is None else list(order)
    if len(order) != len(hidden) or set(order) != set(hidden):
        raise ValueError("消元顺序必须恰好包含每个隐藏变量一次")

    factors = [
        restrict(node["parents"] + (key,), node["cpt"], evidence)
        for key, node in network.items()
    ]
    trace = []
    for variable in order:
        bucket = [factor for factor in factors if variable in factor[0]]
        product = reduce(multiply, bucket)
        scope, table = sum_out(product, variable)
        trace.append({
            "variable": variable,
            "input_scopes": [list(factor[0]) for factor in bucket],
            "product_rows": len(product[1]),
            "result_scope": list(scope),
            "result": [list(values) for values in table],
        })
        factors = [factor for factor in factors if variable not in factor[0]]
        factors.append((scope, table))

    _, final = reduce(multiply, factors)
    normalizer = sum(final.values())
    if normalizer <= 0:
        raise ValueError("证据联合概率为零，后验无定义")
    posterior = [
        (value, final.get((value,), 0.0) / normalizer)
        for value in network[query]["domain"]
    ]
    return sorted(posterior, key=lambda item: -item[1]), normalizer, trace


def infer_fast(network, evidence):
    """星形网络的等价快速公式：P(D|e) ∝ P(D) * ∏ P(e_i|D)。

    用于 1000 例留出集评估；单病例演示仍调用 infer 展示变量消元轨迹。
    """
    domain = network["Disease"]["domain"]
    weights = {label: network["Disease"]["cpt"][(label,)] for label in domain}
    for name, node in network.items():
        if name == "Disease" or name not in evidence:
            continue
        for label in domain:
            weights[label] *= node["cpt"][(label, evidence[name])]
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("证据联合概率为零")
    return sorted(
        ((label, weight / total) for label, weight in weights.items()),
        key=lambda item: -item[1],
    )
