"""Lily 1.05 expressions for the Nightreign face event vocabulary.

Clip order matches the fifteen entries shared by the two Daniya variants.
All deformations come from Lily's PMX vertex morphs, including the lashes,
eyeballs, lips, teeth and tongue. Values are deltas in native PMX space.
"""
import numpy as np


# Keep the neutral clip at index 0. The wink is a gesture; the closed lids
# at index 13 also supply the end pose of an ordinary two-eyed blink.
EXPRESSIONS = {
    "基础": {},
    "笑": {"にこり2": .8, "笑い": 1, "にやり": 1},
    "大笑": {"にこり2": .85, "笑い": 1, "いい": .7, "あ２": .35, "にやり": .16},
    "微笑": {"にこりB": 1},
    "怒": {"怒り": 1, "下": .15, "ｷﾘｯ": 1, "あ２": .93, "∧": .35},
    "悲": {"困る": 1, "垂れ目": 1, "down": .16, "口角下げ": 1},
    "惊": {"上": .8, "びっくり": .82, "瞳小": .26, "お2": .8},
    "慌张": {"怪訝左": .7, "右困る": 1, "びっくり": .65, "瞳小": .4,
           "い2": .95, "right": .3},
    "害怕": {"困る": 1, "上": .38, "びっくり": .42, "瞳小": .6, "д": .88},
    "得意": {"右にこり2": .95, "左上": .7, "じと目": .65,
           "右口角上げ": 1.25, "左口角上げ": .2, "口横広げ": .22},
    "认真": {"怒り": .65, "じと目2": 1, "∧": .3, "口横広げ": .24},
    "无聊": {"平行": .9, "じと目": 1, "left": .48, "もぐもぐ": .7, "∧": .4},
    "眨眼": {"ウィンク右": 1, "右にこり2": .86, "左上": .42, "にやり": .78, "い3": .27},
    "闭眼": {"まばたき": 1},
    "张嘴": {"上": .26, "びっくり": .18, "あ3": 1},
}


def clips(extra) -> dict[str, np.ndarray]:
    """Return independent (147115, 3) float32 deltas in the event clip order."""
    if extra.vertex_count != 147115:
        raise ValueError("Expected Lily 1.05 vertex order")
    return {name: extra.vertex_delta(weights) for name, weights in EXPRESSIONS.items()}
