"""Write the standard-benchmark results into README.md and MODEL_CARD.md, between the standard-benchmarks markers.

    python benchmarks/standard_docs.py            (reads benchmarks/results/standard/standard_metrics.json)

Only what was measured is written: a model or a benchmark that did not finish shows as "not run".
"""
import json
import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STD = os.path.join(REPO, "benchmarks", "results", "standard")
NAMES = {"original": "Jeveration (original), this harness", "small": "Teveration 1 small", "balanced": "**Teveration 1 balanced**", "high": "Teveration 1 high"}
T2I = [("geneval", "GenEval ↑", "{:.3f}"), ("dpg", "DPG-Bench ↑", "{:.2f}"), ("hps", "HPSv2.1 ↑", "{:.2f}")]
DENSE = [("miou", "Segmentation mIoU ↑", "{:.1f}"), ("depth_abs", "Depth abs. error (m) ↓", "{:.3f}"), ("delta1", "Depth δ1 ↑", "{:.3f}"),
         ("normal_mean", "Normals mean error (°) ↓", "{:.1f}")]
I2I = [("i2i_hed", "Edges to image, HED F1 ↑", "{:.3f}"), ("i2i_depth", "Depth to image, δ1 ↑", "{:.3f}"), ("i2i_colorize", "Colorize, Canny F1 ↑", "{:.3f}")]


def table(m, cols, paper=True):
    rows = ["| | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    if paper:
        rows.append("| Jeveration, as published | " + " | ".join(c[2].format(m["paper"][c[0]]) for c in cols) + " |")
    for who, name in NAMES.items():
        if who in m and any(c[0] in m[who] for c in cols):
            rows.append(f"| {name} | " + " | ".join(c[2].format(m[who][c[0]]) if c[0] in m[who] else "not run" for c in cols) + " |")
    return rows


def block(m, image_prefix, link):
    done = [w for w in NAMES if w in m]
    out = ["Measured on one RTX 4070 with [`benchmarks/standard.py`](" + link + "benchmarks/standard.py). Teveration and the original",
           "answer every request with the same random state and sampling draw and are scored by the same harness; the paper's",
           "own numbers are shown as a check of the harness.", "",
           "**Text-to-image** (GenEval: 553 prompts, 4 pictures each; DPG-Bench: 1,065 prompts, 4 pictures each; HPSv2.1: 3,200 prompts)", ""]
    out += table(m, T2I) + ["", "**Dense prediction**, the 654 NYUv2 test pictures against ground truth", ""] + table(m, DENSE)
    out += ["", "**Image-to-image**, structure kept from the input, 341 COCO val2017 photos. The paper's own test set is not published, so",
            "its numbers (0.880, 0.802, 0.937) are from other pictures and are not comparable; compare the rows with each other.", ""] + table(m, I2I, paper=False)
    out += ["", "What differs from the papers' protocols: the GenEval detector is the Mask2Former Swin-S COCO checkpoint of its authors",
            "(run through transformers) instead of mmdet's retraining of the same network, and the image-to-image set is described above.",
            f"Full protocol, per-task scores and request-by-request differences: [STANDARD.md]({link}benchmarks/results/standard/STANDARD.md)."]
    missing = [w for w in NAMES if w not in done]
    if missing:
        out += ["", "Not finished when this was written: " + ", ".join(missing) + "."]
    sheets = [s for s in ("geneval", "hps", "dpg", "i2i") if os.path.exists(os.path.join(STD, f"standard_{s}.jpg"))]
    for s in sheets[:2]:
        out += ["", f"![{s} benchmark pictures, one row per model]({image_prefix}standard_{s}.jpg)"]
    if sheets:
        out += ["", "Rows from the top: " + ", ".join(w for w in ("original", "small", "balanced", "high") if w in done) + ". Columns are requests spread evenly over the benchmark, not chosen."]
    return "\n".join(out)


def main():
    m = json.load(open(os.path.join(STD, "standard_metrics.json"), encoding="utf-8"))
    for f, prefix, link in (("README.md", "benchmarks/results/standard/", ""), ("MODEL_CARD.md", "images/", "https://github.com/DmitrofNETDev/Teveration-1/blob/main/")):
        p = os.path.join(REPO, f)
        s = open(p, encoding="utf-8").read()
        new, n = re.subn(r"(<!-- standard-benchmarks:begin -->\n).*?(<!-- standard-benchmarks:end -->)", lambda k: k.group(1) + block(m, prefix, link) + "\n" + k.group(2), s, flags=re.S)
        assert n == 1, f"{f}: markers not found"
        open(p, "w", encoding="utf-8", newline="\n").write(new)
        print(f, "updated")


if __name__ == "__main__":
    main()
