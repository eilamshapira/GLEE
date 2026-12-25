"""Rows of the market table (efficiency and fairness by market) in the paper's LaTeX format.

Estimates in percentage points with 95% CI half-widths; per column, bold marks the
largest and underline the smallest rounded value (first occurrence on ties).

Run first: python analyze/market_table_pooled.py
Usage:     python analyze/market_table_tex.py
Outputs:   output/market_table_pooled/{bargaining,negotiation,persuasion}.tex
"""
import pandas as pd

OUT = "output/market_table_pooled"
MARKETS = [("True", "False"), ("True", "True"), ("False", "False"), ("False", "True")]
THIRD = {"bargaining": [("inf", "$\\infty$"), ("12.0", "12")],
         "negotiation": [("1.0", "1"), ("10.0", "10"), ("inf", "$\\infty$")],
         "persuasion": [("False", "--"), ("True", "\\checkmark")]}  # myopic buyer


def key(family, ci, ma, third):
    if family == "persuasion":
        return f"CI={ci}_MA={'text' if ma == 'True' else 'binary'}_MYOPIC={third}"
    return f"CI={ci}_MA={ma}_MR={third}"


def column(cells, family, metric, rows):
    x = cells[(cells.family == family) & (cells.metric == metric)].set_index("market")
    x = [x.loc[key(family, ci, ma, third)] for ci, ma, third, _ in rows]
    shown = [0.0 if r.ref else round(float(r.coef), 1) for r in x]
    text = ["0 (ref.)" if r.ref else f"{r.coef:.1f} {{\\scriptsize $\\pm$ {1.96 * r.se:.1f}}}" for r in x]
    lo, hi = shown.index(min(shown)), shown.index(max(shown))
    text[lo] = f"\\underline{{{text[lo]}}}"
    text[hi] = f"\\textbf{{{text[hi]}}}"
    return text


def main():
    cells = pd.read_csv(f"{OUT}/market_cells.csv")
    mark = {"True": "\\checkmark", "False": "--"}
    for family, thirds in THIRD.items():
        rows = [(ci, ma, value, label) for value, label in thirds for ci, ma in MARKETS]
        eff, fair = (column(cells, family, m, rows) for m in ("efficiency", "fairness"))
        lines = [f"{mark[ci]} & {mark[ma]} & {label} & {e} & {f} \\\\"
                 for (ci, ma, _, label), e, f in zip(rows, eff, fair)]
        with open(f"{OUT}/{family}.tex", "w") as out:
            out.write("\n".join(lines) + "\n")
        print(f"{family}\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
