"""读取课程 DDXPlus 子集，把位掩码病例解码成模型输入 x 与标签 label。"""

import json
from pathlib import Path

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "ddxplus.js"


def age_group(age):
    """ID3 需要离散取值，把连续年龄分成四段。"""
    if age < 18:
        return "未成年"
    if age < 40:
        return "18–39"
    if age < 65:
        return "40–64"
    return "65+"


def load_dataset(path=DATA_FILE):
    """解析 window.DDXPLUS = {...}; 返回 train, test, features, labels。

    每行原始记录为 [年龄, 性别编码, 疾病索引, 证据位掩码]。
    位掩码第 bit 位对应 features 中第 bit 个证据名称。
    """
    source = Path(path).read_text(encoding="utf-8")
    marker = "window.DDXPLUS ="
    if marker not in source:
        raise ValueError("数据文件中未找到 window.DDXPLUS = 标记")
    raw = json.loads(source.split(marker, 1)[1].strip().rstrip(";"))

    features = {item["k"]: item["n"] for item in raw["features"]}
    labels = {item["k"]: item["n"] for item in raw["diseases"]}
    label_keys = list(labels)

    def decode(split):
        rows = []
        for index, (age, sex, label_index, mask) in enumerate(raw[split]):
            x = {name: (mask >> bit) & 1 for bit, name in enumerate(features)}
            x["age"] = age_group(age)
            x["sex"] = "男" if sex else "女"
            rows.append({
                "id": f"{split}-{index}",
                "x": x,
                "age": age,
                "sex": x["sex"],
                "label": label_keys[label_index],
            })
        return rows

    return decode("train"), decode("test"), features, labels
