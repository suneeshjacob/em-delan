"""Aggregate the SO-101 identification runs (mean +- sd over seeds).  Usage: python so101_summary.py OUT_DIR [iters]"""
import glob, json, sys
import numpy as np

OUT = sys.argv[1]
IT = sys.argv[2] if len(sys.argv) > 2 else "3000"
runs = {}
for f in sorted(glob.glob(f"{OUT}/so101_ident_s*_it{IT}_*.json")):
    for k, v in json.load(open(f)).items():
        if k != "config":
            runs.setdefault(k, []).append(v)
order = [k for k in ("EM", "QS", "EMd", "QSd", "EMk", "QSk", "BB") if k in runs]
label = dict(EM="EM-DeLaN, Ke learned", QS="QS-DeLaN, Ke learned", EMd="EM-DeLaN, Ke datasheet",
             QSd="QS-DeLaN, Ke datasheet", EMk="EM-DeLaN, Ke calibrated", QSk="QS-DeLaN, Ke calibrated",
             BB="Black box")
ms = lambda a: f"{np.mean(a):5.1f} ± {np.std(a):3.1f}"
jm = lambda R, f: np.array([f(r) for r in R])          # (seeds, joints)
summ = {}
print(f"{'model':26s} n  | xd 0.2 s    | xd 1 s      | x 1 s       | Isup nRMSE  | Isup corr | pred/meas mean Isup")
for k in order:
    R = runs[k]
    row = {"seeds": len(R)}
    for key, f in (("xd02", lambda r: r["nrmse_xd"]), ("xd1", lambda r: r["long"]["nrmse_xd"]),
                   ("x02", lambda r: r["nrmse_x"]), ("x1", lambda r: r["long"]["nrmse_x"]),
                   ("hold02", lambda r: r["nrmse_xd_hold"]), ("hold1", lambda r: r["long"]["nrmse_xd_hold"])):
        A = jm(R, f)
        row[key] = dict(joint=A.mean(0).round(2).tolist(), avg=float(A.mean()), sd=float(A.mean(1).std()))
    extra = ""
    if k != "BB":
        for key in ("nrmse_isup", "corr_isup", "Ke", "L", "gam", "bv", "Ke_plus_bv", "Dv_out", "Cc_out",
                    "isup_mean_pred_mA", "isup_mean_meas_mA"):
            if key in R[0]:
                A = jm(R, lambda r: r[key])
                row[key] = dict(joint=A.mean(0).round(4).tolist(), sd=A.std(0).round(4).tolist(), avg=float(A.mean()))
        row["ratio"] = (np.array(row["isup_mean_pred_mA"]["joint"]) / np.array(row["isup_mean_meas_mA"]["joint"])).round(2).tolist()
        extra = (f"{ms(jm(R, lambda r: r['nrmse_isup']).mean(1))} | {row['corr_isup']['avg']:.2f}      | "
                 f"{min(row['ratio']):.2f}-{max(row['ratio']):.2f}")
    summ[k] = row
    print(f"{label[k]:26s} {len(R)}  | {ms(jm(R, lambda r: r['nrmse_xd']).mean(1))} | "
          f"{ms(jm(R, lambda r: r['long']['nrmse_xd']).mean(1))} | {ms(jm(R, lambda r: r['long']['nrmse_x']).mean(1))} | {extra}")
h = summ[order[0]]
print(f"{'Hold current velocity':26s}    | {h['hold02']['avg']:5.1f}       | {h['hold1']['avg']:5.1f}")
print("\nper joint (1-5):")
for k in order:
    print(f"{k:4s} xd 0.2 s {h and summ[k]['xd02']['joint']}  1 s {summ[k]['xd1']['joint']}")
    if k != "BB":
        print(f"     Ke {summ[k]['Ke']['joint']}  b_v {summ[k]['bv']['joint']}  Ke+b_v {summ[k]['Ke_plus_bv']['joint']}")
        print(f"     L(mH) {(1e3 * np.array(summ[k]['L']['joint'])).round(1).tolist()}  gam {summ[k]['gam']['joint']}")
        print(f"     Isup nRMSE {summ[k]['nrmse_isup']['joint']}  corr {summ[k]['corr_isup']['joint']}  ratio {summ[k]['ratio']}")
print(f"hold xd 0.2 s {h['hold02']['joint']}  1 s {h['hold1']['joint']}")
json.dump(summ, open(f"{OUT}/so101_summary_it{IT}.json", "w"), indent=1)
