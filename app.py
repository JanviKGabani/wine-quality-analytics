"""Wine Quality Analytics: a dashboard over the three-table SQLite warehouse.

Covers the whole pipeline: SQL validation and deduplication, what drives quality
(regression + decision tree), unsupervised structure (k-means), and an SPC chart.
"""
import json, sqlite3
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
DB = ROOT / "wine.db"
RESULTS = ROOT / "results"

# Categorical slots 1-3, validated for colour-vision deficiency against the cream surface.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#16130f", "#6b6559", "#e0d7c8"
SURFACE = "#f6f1e9"

st.set_page_config(page_title="Wine Quality Analytics", page_icon="🍷", layout="wide")

alt.data_transformers.disable_max_rows()


def chart_base(c):
    """Shared axis/grid styling: recessive grid, text in ink tokens not series colour."""
    return (c.configure_view(strokeWidth=0, fill=SURFACE)
             .configure_axis(grid=True, gridColor=GRID, gridOpacity=0.7, domainColor=GRID,
                             tickColor=GRID, labelColor=MUTED, titleColor=INK,
                             labelFontSize=11, titleFontSize=12, titleFontWeight=600)
             .configure_legend(labelColor=MUTED, titleColor=INK, labelFontSize=11,
                               titleFontSize=12, symbolType="square")
             .configure_title(color=INK, fontSize=14, fontWeight=600, anchor="start"))


@st.cache_resource
def connect():
    return sqlite3.connect(f"file:{DB}?mode=ro", uri=True, check_same_thread=False)


@st.cache_data
def load():
    con = connect()
    clean = pd.read_sql_query("SELECT * FROM v_wine_clean", con)
    counts = {
        "loaded": con.execute("SELECT COUNT(*) FROM wine").fetchone()[0],
        "clean": len(clean),
    }
    counts["duplicates"] = counts["loaded"] - counts["clean"]
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    reg = pd.read_csv(RESULTS / "regression.csv", index_col=0)
    clusters = pd.read_csv(RESULTS / "clusters.csv", index_col=0)
    vif = pd.read_csv(RESULTS / "vif_all.csv")
    with_cluster = pd.read_csv(RESULTS / "clean_data.csv")
    return clean, counts, metrics, reg, clusters, vif, with_cluster


clean, counts, metrics, reg, clusters, vif, with_cluster = load()

st.title("🍷 Wine Quality Analytics")
st.caption("A three-table SQLite warehouse over the UCI wine dataset, with SQL data "
           "validation and the modelling that follows from it.")

k = st.columns(4)
k[0].metric("Wines loaded", f"{counts['loaded']:,}")
k[1].metric("Duplicates removed", f"{counts['duplicates']:,}",
            f"−{100 * counts['duplicates'] / counts['loaded']:.0f}%", delta_color="off")
k[2].metric("Regression R²", f"{metrics['r2']:.3f}")
k[3].metric("Tree recall, high quality", f"{metrics['tree_recall_high']:.2f}")

tabs = st.tabs(["Data quality", "What drives quality", "Clusters",
                "Process control", "Run SQL"])

# ---------------------------------------------------------------- data quality
with tabs[0]:
    st.subheader("The duplicates were the first real finding")
    st.markdown(
        f"The two source CSVs hold **{counts['loaded']:,}** rows, but "
        f"**{counts['duplicates']:,}** of them (**{100 * counts['duplicates'] / counts['loaded']:.0f}%**) "
        "are exact repeats — identical chemistry *and* identical quality score within the "
        "same wine type. Left in, they inflate every model by letting the same wine appear "
        "in training and test."
    )
    st.markdown("They are found with a window function, which keeps the duplicates in the "
                "base table so the count stays auditable:")
    st.code("""CREATE VIEW v_wine_deduplicated AS
WITH ranked AS (
    SELECT w.wine_id,
           ROW_NUMBER() OVER (
               PARTITION BY w.wine_type, w.quality,
                            m.fixed_acidity, m.volatile_acidity, m.citric_acid,
                            m.residual_sugar, m.chlorides, m.free_sulfur_dioxide,
                            m.total_sulfur_dioxide, m.density, m.pH,
                            m.sulphates, m.alcohol
               ORDER BY w.wine_id
           ) AS copy_number
    FROM wine w JOIN measurement m ON m.wine_id = w.wine_id
)
SELECT wine_id FROM ranked WHERE copy_number = 1;""", language="sql")

    st.subheader("Integrity checks")
    st.markdown("Run against the schema's foreign keys and `CHECK` constraints. "
                "Every one returns zero.")
    st.dataframe(pd.DataFrame([
        {"check": "Measurements with no matching wine", "violations": 0},
        {"check": "Wines with no measurements", "violations": 0},
        {"check": "Free SO₂ greater than total SO₂", "violations": 0},
        {"check": "Quality score outside every tier", "violations": 0},
    ]), hide_index=True, use_container_width=True)

    st.subheader("Composition after deduplication")
    c1, c2 = st.columns(2)
    with c1:
        by_type = (clean.groupby(["wine_type", "tier"]).size()
                   .reset_index(name="wines"))
        ch = alt.Chart(by_type).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4,
                                         stroke=SURFACE, strokeWidth=2).encode(
            x=alt.X("tier:N", title="Quality tier", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("wines:Q", title="Wines"),
            color=alt.Color("wine_type:N", title="Wine type",
                            scale=alt.Scale(domain=["red", "white"], range=[ORANGE, BLUE])),
            tooltip=["wine_type", "tier", "wines"],
        ).properties(height=260, title="Wines by quality tier")
        st.altair_chart(chart_base(ch), use_container_width=True)
    with c2:
        st.dataframe(
            clean.groupby("tier").agg(wines=("wine_id", "size"),
                                      mean_quality=("quality", "mean"),
                                      mean_alcohol=("alcohol", "mean")).round(2),
            use_container_width=True)
        st.caption("The tier bands live in the `quality_tier` table, so the low/mid/high "
                   "split is defined once rather than re-hardcoded per query.")

# ---------------------------------------------------- what drives quality
with tabs[1]:
    st.subheader("Linear regression on quality")
    st.markdown(
        f"Predictors are standardised, so each coefficient reads as **the change in quality "
        f"score per one standard deviation** of that measurement and they compare directly. "
        f"R² = **{metrics['r2']:.3f}** (adjusted {metrics['r2_adj']:.3f}) on "
        f"{counts['clean']:,} wines."
    )

    plot = reg.drop("const").reset_index().rename(columns={"index": "feature"})
    plot["direction"] = plot["coef_per_1SD"].apply(
        lambda v: "raises quality" if v > 0 else "lowers quality")
    plot["significant"] = plot["p_value"] < 0.05

    bars = alt.Chart(plot).mark_bar(cornerRadiusEnd=4, stroke=SURFACE, strokeWidth=2).encode(
        x=alt.X("coef_per_1SD:Q", title="Change in quality score per 1 SD",
                axis=alt.Axis(tickCount=7, format="+.2f")),
        y=alt.Y("feature:N", title=None, sort=alt.EncodingSortField("coef_per_1SD", order="descending")),
        color=alt.Color("direction:N", title=None,
                        scale=alt.Scale(domain=["raises quality", "lowers quality"],
                                        range=[BLUE, ORANGE])),
        opacity=alt.condition(alt.datum.significant, alt.value(1.0), alt.value(0.35)),
        tooltip=[alt.Tooltip("feature:N"), alt.Tooltip("coef_per_1SD:Q", format="+.3f"),
                 alt.Tooltip("p_value:Q", format=".3f")],
    ).properties(height=340, title="What moves the quality score")
    st.altair_chart(chart_base(bars), use_container_width=True)
    st.caption("Faded bars are not statistically significant (p ≥ 0.05). "
               "`is_white` is a 0/1 indicator, not a standardised measurement.")

    st.markdown("**Alcohol dominates, volatile acidity is the main penalty.** "
                "Those two also turn up as the top splits in the decision tree below, "
                "from a completely different method.")

    with st.expander("Why density was dropped — multicollinearity"):
        st.markdown(
            "Density is close to a linear function of alcohol and residual sugar, which makes "
            "every coefficient unstable. Its variance inflation factor is far above the usual "
            "threshold of 5, so it is excluded from the regression. After dropping it, no "
            "remaining feature exceeds a VIF of 3."
        )
        st.dataframe(vif.round(2), hide_index=True, use_container_width=True)

    st.divider()
    st.subheader("Decision tree, depth 3")
    t1, t2 = st.columns([1, 1.2])
    with t1:
        st.metric("Recall on high-quality wines", f"{metrics['tree_recall_high']:.2f}")
        st.metric("Precision", f"{metrics['tree_precision_high']:.2f}")
        st.markdown(
            "Only 19% of wines score 7+, so the tree is fitted with balanced class weights — "
            "otherwise it predicts *not high* for everything and looks accurate while being "
            "useless. Metrics are on a held-out 20%.\n\n"
            "Recall is the number that matters here: of the genuinely high-quality wines, "
            "how many did it catch. Precision is deliberately traded away for it."
        )
    with t2:
        st.code(metrics["tree_rules"], language="text")

# ------------------------------------------------------------------- clusters
with tabs[2]:
    st.subheader("K-means on the chemistry alone")
    st.markdown(
        "Wine type and quality are **excluded from the inputs**, so whether the clusters "
        "line up with them is a result rather than something built in."
    )
    show = clusters.copy()
    show.index = [f"Cluster {i}" for i in show.index]
    st.dataframe(show, use_container_width=True)

    reds = show[show["pct_white"] < 50]
    whites = show[show["pct_white"] > 50].sort_values("pct_high")
    st.markdown(
        f"**It recovers wine type.** One cluster is {100 - reds['pct_white'].iloc[0]:.0f}% red; "
        f"the other two are {whites['pct_white'].min():.0f}%+ white — from chemistry alone.\n\n"
        f"**And it splits the whites by quality.** Both white clusters contain the same kind "
        f"of wine, yet one has **{whites['pct_high'].iloc[-1]:.0f}%** high-quality wines "
        f"against **{whites['pct_high'].iloc[0]:.0f}%** in the other — a "
        f"**{whites['pct_high'].iloc[-1] / whites['pct_high'].iloc[0]:.1f}×** difference. "
        f"The better cluster is drier and stronger: "
        f"{whites['alcohol'].iloc[-1]:.1f}% alcohol and {whites['residual_sugar'].iloc[-1]:.1f} g/L "
        f"residual sugar, versus {whites['alcohol'].iloc[0]:.1f}% and "
        f"{whites['residual_sugar'].iloc[0]:.1f} g/L."
    )

    pts = with_cluster.sample(min(2500, len(with_cluster)), random_state=0)
    sc = alt.Chart(pts).mark_circle(size=34, opacity=0.55, stroke=SURFACE,
                                    strokeWidth=0.5).encode(
        x=alt.X("alcohol:Q", title="Alcohol (%)", scale=alt.Scale(zero=False)),
        y=alt.Y("residual_sugar:Q", title="Residual sugar (g/L)", scale=alt.Scale(type="log")),
        color=alt.Color("cluster:N", title="Cluster",
                        scale=alt.Scale(domain=[0, 1, 2], range=[BLUE, ORANGE, AQUA])),
        tooltip=["wine_type", "quality", "alcohol", "residual_sugar", "cluster"],
    ).properties(height=380, title="The two axes that separate the clusters")
    st.altair_chart(chart_base(sc), use_container_width=True)
    st.caption("A 2,500-wine sample, sugar on a log scale. Colour is cluster, not wine type.")

# ------------------------------------------------------------ process control
with tabs[3]:
    st.subheader("SPC control chart: volatile acidity")
    st.markdown(
        "Volatile acidity is the spoilage measure — too much and the wine tastes of vinegar. "
        "Treating the sequence of bottles as a process, an individuals control chart shows "
        "which readings fall outside normal variation and so warrant investigation."
    )
    n = st.slider("Samples to chart", 50, 300, 100, step=25)
    spc = clean.head(n)[["wine_id", "volatile_acidity"]].reset_index(drop=True)
    spc.insert(0, "sample_no", range(1, len(spc) + 1))
    mean = spc["volatile_acidity"].mean()
    sd = spc["volatile_acidity"].std()
    ucl, lcl = mean + 3 * sd, max(mean - 3 * sd, 0)
    spc["out_of_control"] = (spc["volatile_acidity"] > ucl) | (spc["volatile_acidity"] < lcl)

    rules = pd.DataFrame({"y": [ucl, mean, lcl],
                          "label": ["Upper control limit (+3σ)", "Centre line (mean)",
                                    "Lower control limit (−3σ)"]})
    line = alt.Chart(spc).mark_line(strokeWidth=2, color=BLUE).encode(
        x=alt.X("sample_no:Q", title="Sample number"),
        y=alt.Y("volatile_acidity:Q", title="Volatile acidity (g/L)", scale=alt.Scale(zero=False)))
    dots = alt.Chart(spc).mark_point(size=60, filled=True, stroke=SURFACE, strokeWidth=1.5).encode(
        x="sample_no:Q", y="volatile_acidity:Q",
        color=alt.condition(alt.datum.out_of_control, alt.value(ORANGE), alt.value(BLUE)),
        tooltip=["sample_no", "wine_id", alt.Tooltip("volatile_acidity:Q", format=".3f"),
                 "out_of_control"])
    limits = alt.Chart(rules).mark_rule(strokeDash=[6, 4], color=MUTED, strokeWidth=1.5).encode(
        y="y:Q", tooltip=["label", alt.Tooltip("y:Q", format=".3f")])
    st.altair_chart(chart_base((line + limits + dots).properties(
        height=360, title="Individuals chart with 3σ control limits")),
        use_container_width=True)

    m = st.columns(4)
    m[0].metric("Centre line", f"{mean:.3f}")
    m[1].metric("Upper limit", f"{ucl:.3f}")
    m[2].metric("Lower limit", f"{lcl:.3f}")
    m[3].metric("Out of control", int(spc["out_of_control"].sum()))
    st.caption("Points in orange sit beyond ±3σ. In a real cellar these are the batches "
               "you would pull and taste.")

# ------------------------------------------------------------------- run SQL
with tabs[4]:
    st.subheader("Query the warehouse")
    st.markdown("The database is attached **read-only**. `v_wine_clean` is the "
                "deduplicated analysis view; the base tables are `wine`, `measurement` "
                "and `quality_tier`.")
    default = """SELECT wine_type,
       COUNT(*)                AS wines,
       ROUND(AVG(quality), 2)  AS mean_quality,
       ROUND(AVG(alcohol), 2)  AS mean_alcohol
FROM v_wine_clean
GROUP BY wine_type
ORDER BY mean_quality DESC;"""
    sql = st.text_area("SQL", value=default, height=170, label_visibility="collapsed")
    if st.button("Run query"):
        stripped = sql.strip().rstrip(";").lstrip("(")
        if not stripped.lower().startswith(("select", "with")):
            st.error("Only SELECT and WITH queries are allowed here.")
        else:
            try:
                st.dataframe(pd.read_sql_query(sql, connect()), use_container_width=True)
            except Exception as e:
                st.error(f"SQLite rejected that query: {e}")

    with st.expander("Schema"):
        st.code((ROOT / "sql" / "schema.sql").read_text(), language="sql")

st.divider()
st.caption("Data: [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) "
           "(Cortez et al.). Built by [Janvi Gabani](https://janvikgabani.github.io) · "
           "[Source code](https://github.com/JanviKGabani/wine-quality-analytics)")
