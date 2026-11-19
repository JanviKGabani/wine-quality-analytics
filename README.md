# Wine Quality Analytics

A three-table SQLite warehouse over the UCI wine quality dataset, with SQL data validation, regression, a decision tree, k-means clustering and an SPC control chart.

**Live demo:** coming soon · **Portfolio:** [janvikgabani.github.io](https://janvikgabani.github.io)

## The finding that shaped everything else

The two source CSVs hold **6,497 rows**, but **1,177 of them (18%) are exact duplicates** — identical chemistry *and* identical quality score within the same wine type. Left in, they let the same wine appear in both training and test data and quietly inflate every model.

They are removed with a window-function view, which keeps the duplicates in the base table so the count stays auditable:

```sql
CREATE VIEW v_wine_deduplicated AS
WITH ranked AS (
    SELECT w.wine_id,
           ROW_NUMBER() OVER (
               PARTITION BY w.wine_type, w.quality, m.fixed_acidity, /* …all 11 measurements… */
               ORDER BY w.wine_id
           ) AS copy_number
    FROM wine w JOIN measurement m ON m.wine_id = w.wine_id
)
SELECT wine_id FROM ranked WHERE copy_number = 1;
```

Everything downstream runs on the remaining **5,320** wines.

## Schema

| Table | Holds |
|---|---|
| `wine` | wine_id, wine_type, quality |
| `measurement` | the 11 physicochemical readings, one row per wine |
| `quality_tier` | the low / mid / high bands, defined once instead of hardcoded per query |

Plus `v_wine_deduplicated` (the window-function filter) and `v_wine_clean` (the analysis-ready join). Foreign keys and `CHECK` constraints enforce ranges, and that free SO₂ never exceeds total SO₂.

## Results

### Regression — R² 0.306

Predictors are standardised, so each coefficient is the change in quality score per one standard deviation and they compare directly.

| Feature | Coefficient per 1 SD | p |
|---|---|---|
| alcohol | **+0.402** | <0.001 |
| volatile acidity | **−0.237** | <0.001 |
| free SO₂ | +0.115 | <0.001 |
| is_white | −0.114 | 0.027 |
| total SO₂ | −0.106 | <0.001 |
| sulphates | +0.092 | <0.001 |
| residual sugar | +0.073 | <0.001 |
| chlorides | −0.042 | 0.001 |
| pH | +0.037 | 0.004 |
| citric acid | +0.013 | 0.303 |
| fixed acidity | −0.008 | 0.614 |

**Density was dropped for multicollinearity.** Its variance inflation factor is 14.9 — it is close to a linear function of alcohol and residual sugar, which makes every coefficient unstable. After dropping it, nothing exceeds a VIF of 3.

### Decision tree — 0.73 recall on high-quality wines

Depth 3, predicting `quality >= 7`, measured on a held-out 20%. Only 19% of wines are high quality, so the tree uses balanced class weights; without them it predicts *not high* for everything and looks accurate while being useless. Precision is 0.37 — deliberately traded away for recall.

Its top splits are **alcohol**, then **volatile acidity** — the same two drivers the regression found, from a completely different method.

### K-means — recovers wine type, then splits the whites

Clustering uses the chemistry only; wine type and quality are excluded from the inputs, so their alignment with the clusters is a result rather than something built in.

| Cluster | n | % white | mean quality | % high quality | alcohol | residual sugar |
|---|---|---|---|---|---|---|
| 0 | 1,424 | 99.7% | 5.56 | 7.6% | 9.6% | 10.7 g/L |
| 1 | 2,542 | 98.0% | 6.05 | 28.9% | 11.2% | 3.2 g/L |
| 2 | 1,354 | 3.7% | 5.57 | 12.3% | 10.3% | 2.5 g/L |

One cluster is 96% red; the other two are 98%+ white. And the two white clusters, which hold the same kind of wine, differ **3.8×** in their high-quality rate — the better one is drier and stronger.

### SPC control chart

An individuals chart on volatile acidity, the spoilage measure, with ±3σ control limits. Treats the bottle sequence as a process and flags readings outside normal variation.

## Reproduce it

```bash
pip install -r requirements-analysis.txt

# the CSVs are committed; to re-download them:
#   curl -L https://archive.ics.uci.edu/static/public/186/wine+quality.zip -o data/wq.zip && unzip data/wq.zip -d data/

python build_db.py      # build wine.db, run the integrity checks
python analysis.py      # regression, tree, clustering -> results/
```

Then the dashboard:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files

| Path | What it is |
|---|---|
| `sql/schema.sql` | The three-table schema, constraints and both views |
| `build_db.py` | Loads the CSVs, builds the database, runs integrity checks |
| `analysis.py` | VIF, regression, decision tree, k-means |
| `app.py` | Streamlit dashboard, including a read-only SQL console |
| `data/` | The UCI CSVs |
| `results/` | Analysis outputs the dashboard reads |

Data: [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) (Cortez et al., 2009).
