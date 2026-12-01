"""把数据读取、两个模型和评估流程组装成一个诊断实验对象。"""

from collections import Counter

from bayes import estimate_network, infer, infer_fast
from data import load_dataset
from tree import build_tree, predict, rules, tree_size


class DiagnosisLab:
    def __init__(self, alpha=1.0):
        self.train, self.test, self.features, self.labels = load_dataset()
        self.binary_features = self.features
        self.all_features = dict(self.features, age="年龄段", sex="性别")
        self.network = estimate_network(self.train, self.binary_features, self.labels, alpha)
        self._trees = {}
        self._evaluations = {}

    def tree(self, depth=4, min_leaf=8):
        key = (depth, min_leaf)
        if key not in self._trees:
            self._trees[key] = build_tree(
                self.train, self.all_features, max_depth=depth, min_leaf=min_leaf
            )
        return self._trees[key]

    def case(self, index):
        if not 0 <= index < len(self.test):
            raise IndexError(f"病例行号须在 0–{len(self.test) - 1} 之间")
        return self.test[index]

    def case_list(self):
        return [
            {
                "index": i,
                "id": row["id"],
                "age": row["age"],
                "sex": row["sex"],
                "positive": sum(value == 1 for key, value in row["x"].items()
                                if key in self.binary_features),
            }
            for i, row in enumerate(self.test)
        ]

    def predict(self, evidence, depth=4, min_leaf=8, case_index=None):
        """接收已知证据；值为 None 的特征视为未观测。"""
        clean = {
            key: value for key, value in evidence.items()
            if key in self.all_features and value is not None
        }
        binary_evidence = {
            key: int(value) for key, value in clean.items()
            if key in self.binary_features and value in (0, 1, False, True)
        }
        posterior, normalizer, trace = infer(
            self.network, "Disease", binary_evidence
        )
        tree = self.tree(depth, min_leaf)
        prediction = predict(tree, clean)
        result = {
            "evidence": clean,
            "binary_evidence": binary_evidence,
            "posterior": posterior,
            "normalizer": normalizer,
            "elimination": trace,
            "prediction": prediction,
            "rules": rules(tree),
            "tree_size": tree_size(tree),
            "depth": depth,
            "min_leaf": min_leaf,
        }
        if case_index is not None:
            result["case"] = self.case(case_index)["id"]
            result["gold"] = self.case(case_index)["label"]
        return result

    def evaluate(self, depth=4, min_leaf=8):
        """在留出测试集上比较贝叶斯网络、预剪枝树与不剪枝树。"""
        key = (depth, min_leaf)
        if key in self._evaluations:
            return self._evaluations[key]

        def matrix_for(classifier):
            pairs = Counter(
                (row["label"], classifier(row)) for row in self.test
            )
            matrix = [
                [pairs[actual, predicted] for predicted in self.labels]
                for actual in self.labels
            ]
            correct = sum(matrix[i][i] for i in range(len(self.labels)))
            return {"accuracy": correct / len(self.test), "matrix": matrix}

        def bayes_classifier(row):
            observed = {
                key: row["x"][key] for key in self.binary_features
                if key in row["x"]
            }
            return infer_fast(self.network, observed)[0][0]

        pruned = self.tree(depth, min_leaf)
        baseline = build_tree(self.train, self.all_features, None, 1)
        result = {
            "贝叶斯网络（变量消元公式）": matrix_for(bayes_classifier),
            "预剪枝决策树": dict(
                matrix_for(lambda row: predict(pruned, row["x"])["label"]),
                size=tree_size(pruned),
            ),
            "未限制的决策树": dict(
                matrix_for(lambda row: predict(baseline, row["x"])["label"]),
                size=tree_size(baseline),
            ),
        }
        self._evaluations[key] = result
        return result
