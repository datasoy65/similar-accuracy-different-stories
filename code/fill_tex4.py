"""Fills the «path|format» placeholders of a LaTeX template from results4/results.json.
Formats: 0..3 = decimal places, p = p value, pct1 = percentage (1 decimal), int,
tex = text (with _ escaped). A missing key raises an error, so no number is typed by hand.
Usage: python code/fill_tex4.py template.tex filled.tex"""
import json, re, sys

R = json.load(open("results4/results.json"))


def get(path):
    v = R
    for k in path.split("."):
        if isinstance(v, list):
            v = v[int(k)]
        else:
            if k not in v:
                k = k.replace("~", ".")  # a dot inside a key is written as ~
            v = v[k]
    return v


def fmt(v, f):
    if f == "tex":
        return str(v).replace("_", "\\_").replace("&", "\\&")
    if f == "int":
        return f"{int(round(v))}"
    if f == "pm":
        if v < 0.001:
            m, e = f"{v:.1e}".split("e")
            return f"{m}\\times10^{{{int(e)}}}"
        return f"{v:.3f}"
    if f == "p":
        if v < 0.001:
            m, e = f"{v:.1e}".split("e")
            return f"${m}\\times10^{{{int(e)}}}$"
        return f"{v:.3f}"
    if f == "pct1":
        s = f"{100 * v:.1f}"
    else:
        s = f"{v:.{int(f)}f}"
    if s.startswith("-"):
        s = "$-$" + s[1:]
    if s in ("$-$0.00", "$-$0.0", "$-$0.000", "$-$0"):
        s = s[3:]
    return s


def fill(text):
    def sub(m):
        path, f = m.group(1).rsplit("|", 1)
        return fmt(get(path), f)
    out = re.sub(r"«([^»]+)»", sub, text)
    assert "«" not in out and "%%" not in re.sub(r"(?m)^%.*$", "", out).replace("\\%", ""), "unfilled placeholder"
    return out


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    open(dst, "w").write(fill(open(src).read()))
    print("ok", dst)
