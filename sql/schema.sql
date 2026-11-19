-- Three-table relational schema for the UCI wine quality data.
--
-- The source arrives as two flat CSVs (red, white) with physicochemical columns and a
-- quality score mixed together. Splitting it separates identity from measurement from
-- the reporting bands, so each fact is stored once.

DROP VIEW  IF EXISTS v_wine_deduplicated;
DROP VIEW  IF EXISTS v_wine_clean;
DROP TABLE IF EXISTS measurement;
DROP TABLE IF EXISTS wine;
DROP TABLE IF EXISTS quality_tier;

-- 1. The wine itself: what it is and how it scored.
CREATE TABLE wine (
    wine_id   INTEGER PRIMARY KEY,
    wine_type TEXT    NOT NULL CHECK (wine_type IN ('red', 'white')),
    quality   INTEGER NOT NULL CHECK (quality BETWEEN 0 AND 10)
);

-- 2. The laboratory measurements, one row per wine.
CREATE TABLE measurement (
    wine_id              INTEGER PRIMARY KEY REFERENCES wine(wine_id),
    fixed_acidity        REAL NOT NULL CHECK (fixed_acidity        > 0),
    volatile_acidity     REAL NOT NULL CHECK (volatile_acidity     >= 0),
    citric_acid          REAL NOT NULL CHECK (citric_acid          >= 0),
    residual_sugar       REAL NOT NULL CHECK (residual_sugar       >= 0),
    chlorides            REAL NOT NULL CHECK (chlorides            >= 0),
    free_sulfur_dioxide  REAL NOT NULL CHECK (free_sulfur_dioxide  >= 0),
    total_sulfur_dioxide REAL NOT NULL CHECK (total_sulfur_dioxide >= 0),
    density              REAL NOT NULL CHECK (density              > 0),
    pH                   REAL NOT NULL CHECK (pH BETWEEN 0 AND 14),
    sulphates            REAL NOT NULL CHECK (sulphates            >= 0),
    alcohol              REAL NOT NULL CHECK (alcohol              > 0),
    -- free SO2 is a subset of total SO2; a row violating this is a data error
    CHECK (free_sulfur_dioxide <= total_sulfur_dioxide)
);

-- 3. Reporting bands, so the low/mid/high split lives in one place rather than
--    being re-hardcoded in every query and chart.
CREATE TABLE quality_tier (
    tier_id     INTEGER PRIMARY KEY,
    label       TEXT    NOT NULL,
    min_quality INTEGER NOT NULL,
    max_quality INTEGER NOT NULL
);

INSERT INTO quality_tier (tier_id, label, min_quality, max_quality) VALUES
    (1, '1_low (3-5)',  0, 5),
    (2, '2_mid (6)',    6, 6),
    (3, '3_high (7+)',  7, 10);

CREATE INDEX idx_wine_type    ON wine(wine_type);
CREATE INDEX idx_wine_quality ON wine(quality);

-- Deduplication. The CSVs contain exact repeat rows: identical chemistry AND identical
-- quality within the same wine type. A window function numbers each identical group and
-- keeps only the first, which is both reproducible and auditable — the duplicates stay
-- in the base table so the count can be checked.
CREATE VIEW v_wine_deduplicated AS
WITH ranked AS (
    SELECT
        w.wine_id,
        ROW_NUMBER() OVER (
            PARTITION BY
                w.wine_type, w.quality,
                m.fixed_acidity, m.volatile_acidity, m.citric_acid, m.residual_sugar,
                m.chlorides, m.free_sulfur_dioxide, m.total_sulfur_dioxide,
                m.density, m.pH, m.sulphates, m.alcohol
            ORDER BY w.wine_id
        ) AS copy_number
    FROM wine w
    JOIN measurement m ON m.wine_id = w.wine_id
)
SELECT wine_id FROM ranked WHERE copy_number = 1;

-- The analysis-ready view: deduplicated wines, joined to their measurements and tier.
CREATE VIEW v_wine_clean AS
SELECT
    w.wine_id, w.wine_type, w.quality,
    t.label AS tier,
    m.fixed_acidity, m.volatile_acidity, m.citric_acid, m.residual_sugar,
    m.chlorides, m.free_sulfur_dioxide, m.total_sulfur_dioxide,
    m.density, m.pH, m.sulphates, m.alcohol
FROM wine w
JOIN measurement m ON m.wine_id = w.wine_id
JOIN quality_tier t ON w.quality BETWEEN t.min_quality AND t.max_quality
WHERE w.wine_id IN (SELECT wine_id FROM v_wine_deduplicated);
