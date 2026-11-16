import pytest

from phishing_detector.tools.sender import analyze_sender


def test_leet_brand_and_tld():
    r = analyze_sender("Support PayPal <security@paypa1-verify.xyz>")
    text = " ".join(r["flags"])
    assert "paypal" in text and ".xyz" in text


def test_legit_domain_clean():
    assert analyze_sender("newsletter@github.com")["flags"] == []


def test_invalid_address():
    with pytest.raises(ValueError):
        analyze_sender("pas d'adresse")
