from phishing_detector.tools.links import extract_links


def test_ip_link_flagged():
    r = extract_links("go to http://192.168.4.7/login now")
    assert r["count"] == 1
    assert any("IP" in f for f in r["links"][0]["flags"])


def test_clean_https_link_has_no_flag():
    assert extract_links("see https://github.com/x")["links"][0]["flags"] == []


def test_shortener_and_dedup():
    r = extract_links("http://bit.ly/a http://bit.ly/a")
    assert r["count"] == 1 and any("raccourcisseur" in f for f in r["links"][0]["flags"])


def test_no_link():
    assert extract_links("hello") == {"count": 0, "links": []}
