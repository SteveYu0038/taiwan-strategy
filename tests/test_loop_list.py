"""迴路清單工具：白話描述與百分比格式。"""
from tools.loop_list import percent, sentence, slowest


def test_sentence_follows_signs():
    loop = {"nodes": ["甲國的國防支出", "乙國的國防支出"], "signs": [1, 1], "delays": ["years", "quarters"]}
    assert sentence(loop) == "甲國的國防支出上升，使乙國的國防支出上升，最後回頭使甲國的國防支出再上升"
    loop = {"nodes": ["價格", "供給"], "signs": [1, -1], "delays": ["quarters", "same_quarter"]}
    assert sentence(loop).endswith("最後回頭使價格轉為下降")
    assert slowest(loop) == "數季"


def test_sentence_without_direction():
    assert "方向依對象而定" in sentence({"nodes": ["甲", "乙"], "signs": [None, 1], "delays": []})


def test_percent():
    assert percent(0.00001) == "不到 0.01%"
    assert percent(0.0048) == "0.48%"
    assert percent(0.134) == "13.4%"
