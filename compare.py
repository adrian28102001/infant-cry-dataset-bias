"""Compare a fresh run (results/) with the outputs behind the published article (results_original/).
Every number in every JSON file is compared; the headline numbers are printed as a table.
Output: results/comparison.md"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = ["main/eval.json", "main/extra.json", "main/prevalence.json", "bandlimited/eval.json", "icsd/icsd.json"]
HEADLINE = [  # (label, file, key path)
    *[(f"PR-AUC pooled, {m}", "main/eval.json", f"models.{m}.pr_auc") for m in ("svm", "rf", "cnn", "yamnet_lr", "yamnet_zero")],
    *[(f"PR-AUC ESC-50 subset, {m}", "main/eval.json", f"models.{m}.esc_only.pr_auc") for m in ("svm", "rf", "cnn", "yamnet_lr", "yamnet_zero")],
    *[(f"PR-AUC Donate-a-cry at 2%, {m}", "main/prevalence.json", f"models.{m}.pr_auc_dac_at_2pct") for m in ("svm", "rf", "cnn", "yamnet_lr", "yamnet_zero")],
    ("Source probe ROC-AUC, MFCC", "main/extra.json", "source_auc.MFCC statistics"),
    ("Source probe ROC-AUC, YAMNet", "main/extra.json", "source_auc.YAMNet embedding"),
    *[(f"Equal bandwidth, PR-AUC ESC-50 subset, {m}", "bandlimited/eval.json", f"models.{m}.esc_only.pr_auc") for m in ("svm", "rf", "cnn", "yamnet_lr")],
    *[(f"ICSD real, PR-AUC, {m}", "icsd/icsd.json", f"models.{m}.real.pr_auc") for m in ("svm", "rf", "cnn", "yamnet_lr", "yamnet_zero")],
    *[(f"ICSD real, missed episodes % (0.9), {m}", "icsd/icsd.json", f"models.{m}.real.events.t0.9.missed_pct") for m in ("svm", "rf", "cnn", "yamnet_lr")],
]


def flat(d, pre=""):
    out = {}
    for k, v in (d.items() if isinstance(d, dict) else enumerate(d)):
        key = f"{pre}{k}"
        if isinstance(v, (dict, list)):
            out.update(flat(v, key + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = v
    return out


def get(d, path):
    for k in path.replace("t0.9", "t0_9").split("."):
        d = d[k.replace("t0_9", "t0.9")]
    return d


lines = ["# Fresh run vs. published results", "", "| Quantity | Published | Fresh run | Difference |", "|---|---|---|---|"]
for label, f, path in HEADLINE:
    try:
        a = get(json.load(open(ROOT / "results_original" / f)), path)
        b = get(json.load(open(ROOT / "results" / f)), path)
        lines.append(f"| {label} | {a} | {b} | {b - a:+.3f} |")
    except (FileNotFoundError, KeyError) as e:
        lines.append(f"| {label} | — | — | missing: {e} |")
lines += ["", "## All numbers, per file", "", "| File | Numbers compared | Identical | Largest absolute difference (key) |", "|---|---|---|---|"]
for f in FILES:
    try:
        a, b = flat(json.load(open(ROOT / "results_original" / f))), flat(json.load(open(ROOT / "results" / f)))
    except FileNotFoundError as e:
        lines.append(f"| {f} | — | — | missing: {e.filename} |"); continue
    common = sorted(set(a) & set(b))
    diff = {k: abs(a[k] - b[k]) for k in common}
    worst = max(diff, key=diff.get) if diff else None
    lines.append(f"| {f} | {len(common)} | {sum(v == 0 for v in diff.values())} | "
                 + (f"{diff[worst]:.3g} ({worst})" if worst else "—") + " |")
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
