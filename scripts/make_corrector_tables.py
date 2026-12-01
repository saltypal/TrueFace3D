"""Extra corrector tables for the paper: per damage type, per strength, per face region.

    OMP_NUM_THREADS=1 .venv-linux/bin/python scripts/make_corrector_tables.py   -> report/tables/tab_corr_*.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
BASE = Path("/mnt/DataBunker/TrueFace3D")
sys.path[:0] = [str(BASE), str(BASE / "prepared_for_demo")]
import results_tools as rt

OUT = Path(__file__).resolve().parents[1] / "report" / "tables"
CD = Path("/mnt/DataBunker/corrector_data/deca_codes")


def paired(model, dk=False):
    S = rt.load_scores(); o = S[(S.model == model) & (S.protocol == "posed") & (S.score_status == "success")]
    c = rt.load_corrected(model, dk)
    J = o.merge(c[["image_id", "condition", "mean_mm"]], on=["image_id", "condition"], suffixes=("_o", "_c"))
    cl = J[J.condition == "clean"].set_index("image_id").mean_mm_o
    J["clean"] = J.image_id.map(cl); J = J.dropna(subset=["clean"]); J = J[J.condition != "clean"].copy()
    J["inc_o"] = J.mean_mm_o - J.clean; J["inc_c"] = J.mean_mm_c - J.clean
    J["profile"] = J.condition.str.split("_").str[0]; J["sev"] = J.condition.str[-1].astype(int)
    return J


b, k, d = paired("smirk"), paired("smirk", True), paired("deca")
rows = []
for p in sorted(b.profile.unique(), key=lambda x: (x[0] != "C", int(x[1:]))):
    B, K, Dd = b[b.profile == p], k[k.profile == p], d[d.profile == p]
    rows.append(dict(damage=p, smirk_before=B.inc_o.mean(), smirk_blind=B.inc_c.mean(), smirk_known=K.inc_c.mean(),
                     removed_blind=100 * (1 - B.inc_c.mean() / B.inc_o.mean()), removed_known=100 * (1 - K.inc_c.mean() / K.inc_o.mean()),
                     deca_before=Dd.inc_o.mean(), deca_after=Dd.inc_c.mean(), removed_deca=100 * (1 - Dd.inc_c.mean() / Dd.inc_o.mean())))
T = pd.DataFrame(rows); T.to_csv(OUT / "tab_corr_per_damage.csv", index=False)
S = pd.DataFrame([dict(strength=s, before=b[b.sev == s].inc_o.mean(), blind=b[b.sev == s].inc_c.mean(), known=k[k.sev == s].inc_c.mean(),
                       improved=100 * (b[b.sev == s].inc_c < b[b.sev == s].inc_o).mean()) for s in (1, 2, 3)])
S.to_csv(OUT / "tab_corr_per_strength.csv", index=False)
R = []
for tag, f in (("blind", "smirk_test_selfcompare_cw4.csv"), ("known", "smirk_test_selfcompare_cw4_dk.csv")):
    X = pd.read_csv(CD / f); X = X[X.condition != "clean"]
    g = X.groupby("when")[["s_forehead", "s_nose", "s_mouth", "s_cheeks", "s_eyes", "s_face"]].mean()
    for r in g.columns:
        R.append(dict(corrector=tag, region=r[2:], before=g.loc["before", r], after=g.loc["after", r]))
R = pd.DataFrame(R); R["change"] = 100 * (R.after / R.before - 1); R.to_csv(OUT / "tab_corr_regions.csv", index=False)
pd.set_option("display.width", 200)
print(T.round(3)); print(S.round(3)); print(R.round(3))
