"""Regression, decision tree and clustering on the deduplicated wine data.

Reads wine.db (build it with build_db.py) and writes results/ for the Streamlit app.
"""
import argparse, json, sqlite3
from pathlib import Path

import numpy as np, pandas as pd
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).parent
FEATURES = [
    "fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar", "chlorides",
    "free_sulfur_dioxide", "total_sulfur_dioxide", "density", "pH", "sulphates", "alcohol",
]
# density is dropped from the regression: see the VIF table it prints
REGRESSION_FEATURES = [f for f in FEATURES if f != "density"]
SEED = 42


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    Xc = sm.add_constant(X)
    rows = [(c, variance_inflation_factor(Xc.values, i))
            for i, c in enumerate(Xc.columns) if c != "const"]
    return pd.DataFrame(rows, columns=["feature", "VIF"]).sort_values("VIF", ascending=False)


def run_regression(df: pd.DataFrame):
    """OLS on standardised predictors, so coefficients compare directly as 'per 1 SD'."""
    X = df[REGRESSION_FEATURES].copy()
    X["is_white"] = (df["wine_type"] == "white").astype(int)
    y = df["quality"].astype(float)

    Xs = X.copy()
    Xs[REGRESSION_FEATURES] = StandardScaler().fit_transform(X[REGRESSION_FEATURES])
    model = sm.OLS(y, sm.add_constant(Xs)).fit()

    coefs = pd.DataFrame({
        "coef_per_1SD": model.params.round(3),
        "p_value": model.pvalues.round(3),
    })
    return model, coefs


def run_tree(df: pd.DataFrame):
    """Shallow tree predicting 'high quality' (7+), kept at depth 3 so it stays readable.

    Only 19% of wines are high quality, so class_weight='balanced' stops the tree
    predicting 'not high' for everything. Metrics are reported on a held-out 20%.
    """
    X, y = df[FEATURES], (df["quality"] >= 7).astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=SEED)
    clf = DecisionTreeClassifier(max_depth=3, random_state=SEED,
                                 class_weight="balanced").fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    report = classification_report(y_te, pred, target_names=["not high", "high (7+)"],
                                   output_dict=True, zero_division=0)
    return clf, report, confusion_matrix(y_te, pred)


def run_clustering(df: pd.DataFrame, k: int = 3):
    """K-means on the chemistry alone — wine_type and quality are deliberately excluded,
    so whether the clusters recover them is a real result rather than an input."""
    Xs = StandardScaler().fit_transform(df[FEATURES])
    labels = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(Xs)
    d = df.assign(cluster=labels)
    summary = d.groupby("cluster").apply(lambda g: pd.Series({
        "n": len(g),
        "pct_white": 100 * (g["wine_type"] == "white").mean(),
        "avg_quality": g["quality"].mean(),
        "pct_high": 100 * (g["quality"] >= 7).mean(),
        **{c: g[c].mean() for c in
           ["alcohol", "volatile_acidity", "residual_sugar", "total_sulfur_dioxide",
            "chlorides", "sulphates"]},
    }), include_groups=False).round(3)
    return labels, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "wine.db"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(exist_ok=True)
    con = sqlite3.connect(args.db)
    df = pd.read_sql_query("SELECT * FROM v_wine_clean", con)
    con.close()
    print(f"Loaded {len(df)} deduplicated wines\n")

    print("=== Multicollinearity (VIF on all 11 features) ===")
    vif_all = vif_table(df[FEATURES])
    print(vif_all.to_string(index=False), "\n")
    print("density has by far the highest VIF — it is close to a linear function of")
    print("alcohol and residual sugar, so it is dropped from the regression.\n")
    vif_kept = vif_table(df[REGRESSION_FEATURES])
    print("=== VIF after dropping density ===")
    print(vif_kept.to_string(index=False), "\n")

    model, coefs = run_regression(df)
    print("=== Linear regression on quality (standardised predictors) ===")
    print(f"R-squared: {model.rsquared:.3f}   adj: {model.rsquared_adj:.3f}   n = {int(model.nobs)}")
    print(coefs.to_string(), "\n")
    top = coefs.drop("const").reindex(coefs.drop("const")["coef_per_1SD"].abs()
                                     .sort_values(ascending=False).index)
    print("Strongest drivers:", ", ".join(f"{i} ({v:+.3f})"
          for i, v in top["coef_per_1SD"].head(3).items()), "\n")

    clf, report, cm = run_tree(df)
    hi = report["high (7+)"]
    print("=== Decision tree (depth 3), target = quality >= 7, held-out 20% ===")
    print(f"recall {hi['recall']:.2f}   precision {hi['precision']:.2f}   "
          f"f1 {hi['f1-score']:.2f}   support {int(hi['support'])}")
    print(f"confusion matrix [[TN FP] [FN TP]]:\n{cm}")
    imp = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print("top splits by importance:", ", ".join(f"{i} ({v:.2f})"
          for i, v in imp[imp > 0].head(4).items()))
    print(export_text(clf, feature_names=FEATURES, max_depth=2), "")

    labels, clusters = run_clustering(df)
    print("=== K-means (k=3) on chemistry only ===")
    print(clusters.to_string())
    white_clusters = clusters[clusters["pct_white"] > 50].sort_values("pct_high")
    if len(white_clusters) >= 2:
        lo, hi_c = white_clusters.iloc[0], white_clusters.iloc[-1]
        print(f"\nBoth majority-white clusters, but high-quality rate differs "
              f"{hi_c['pct_high'] / lo['pct_high']:.1f}x ({lo['pct_high']:.1f}% vs {hi_c['pct_high']:.1f}%)")

    # ---- save for the app ----
    df.assign(cluster=labels).to_csv(out / "clean_data.csv", index=False)
    coefs.to_csv(out / "regression.csv")
    clusters.to_csv(out / "clusters.csv")
    vif_all.to_csv(out / "vif_all.csv", index=False)
    json.dump({
        "n_loaded": 6497, "n_clean": len(df),
        "duplicates_removed": 6497 - len(df),
        "r2": round(model.rsquared, 3), "r2_adj": round(model.rsquared_adj, 3),
        "tree_recall_high": round(hi["recall"], 2),
        "tree_precision_high": round(hi["precision"], 2),
        "tree_rules": export_text(clf, feature_names=FEATURES),
        "top_drivers": [[i, float(v)] for i, v in top["coef_per_1SD"].head(3).items()],
    }, open(out / "metrics.json", "w"), indent=2)
    print(f"\nSaved results to {out}/")


if __name__ == "__main__":
    main()
