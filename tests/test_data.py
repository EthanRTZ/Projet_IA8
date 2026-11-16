import pandas as pd

from phishing_detector.data import clean


def test_clean_dedup_drop_na_and_target():
    raw = pd.DataFrame({"Email Text": ["a", "a", None, "b"],
                        "Email Type": ["Safe Email", "Safe Email", "Safe Email", "Phishing Email"]})
    df = clean(raw)
    assert list(df["text"]) == ["a", "b"] and list(df["y"]) == [0, 1]
