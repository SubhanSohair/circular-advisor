"""Circular Advisor – prototype of an AI-supported assistance system for end-of-life decisions.

Pipeline
  1. Clean and structure raw product data (pandas)
  2. Store products, materials and their composition in a relational database (SQLite) and compute CE KPIs with SQL
  3. Build an ontology-based knowledge graph (RDF/OWL with rdflib) linking products, materials, KPIs and R-strategies; query it with SPARQL
  4. Score R-strategies (Reuse, Repair, Remanufacture, Recycle) with a transparent, explainable scoring logic
  5. Train an ML model on historical decisions and explain it (permutation importance); compare with the rule-based result
  6. Human-in-the-loop: expert overrides from feedback.csv are applied and logged
  7. Optional: LLM-written explanation for each recommendation (OPENAI_API_KEY or ANTHROPIC_API_KEY)

    python circular_advisor.py            # runs everything, writes output/
    python circular_advisor.py --llm      # adds LLM explanations
"""
from __future__ import annotations

import argparse
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from rdflib import Graph, Literal, Namespace, RDF, RDFS, XSD
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

DATA, OUT = Path("data"), Path("output")
STRATEGIES = ["R3 Reuse", "R4 Repair", "R6 Remanufacture", "R8 Recycle"]
CE = Namespace("http://example.org/circular#")


# 1. Cleaning -----------------------------------------------------------------
def clean_products(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = raw.drop_duplicates("product_id").copy()
    for col in ("name", "category", "condition", "modular", "hazardous", "demand_secondary_market"):
        df[col] = df[col].astype(str).str.strip()
    df["category"] = df["category"].str.capitalize()
    df["condition"] = df["condition"].str.lower()
    df["modular"] = df["modular"].str.lower().isin(["yes", "y", "true", "1"])
    df["hazardous"] = df["hazardous"].str.lower().isin(["yes", "y", "true", "1"])
    # fill missing repairability with the category median, flag it as imputed
    df["repairability_imputed"] = df["repairability_score"].isna()
    df["repairability_score"] = df["repairability_score"].fillna(df.groupby("category")["repairability_score"].transform("median"))
    df["repairability_score"] = df["repairability_score"].fillna(df["repairability_score"].median())

    comp = []
    for pid, text in zip(df["product_id"], df["material_composition"]):
        for part in str(text).split(";"):
            mat, share = part.split(":")
            comp.append({"product_id": pid, "material": mat.strip(), "share_pct": float(share)})
    comp = pd.DataFrame(comp)
    totals = comp.groupby("product_id")["share_pct"].sum()
    assert (totals.round() == 100).all(), f"composition does not add up to 100%: {totals[totals.round() != 100]}"
    return df.drop(columns="material_composition"), comp


# 2. Relational database + KPIs -------------------------------------------------
def build_database(products, comp, materials, db: Path) -> pd.DataFrame:
    db.unlink(missing_ok=True)
    con = sqlite3.connect(db)
    products.to_sql("products", con, index=False)
    materials.to_sql("materials", con, index=False)
    comp.to_sql("product_materials", con, index=False)
    kpis = pd.read_sql("""
        SELECT p.product_id,
               ROUND(SUM(pm.share_pct * m.recyclability_rate) / 100, 3)                        AS recyclable_share,
               ROUND(SUM(CASE WHEN m.critical_raw_material = 'yes' THEN pm.share_pct END) / 100, 3) AS crm_share,
               ROUND(SUM(pm.share_pct / 100 * p.weight_kg * m.embodied_co2_kg_per_kg), 1)      AS embodied_co2_kg
        FROM products p
        JOIN product_materials pm ON pm.product_id = p.product_id
        JOIN materials m          ON m.material    = pm.material
        GROUP BY p.product_id
        ORDER BY p.product_id""", con)
    con.close()
    kpis["crm_share"] = kpis["crm_share"].fillna(0.0)
    return kpis


# 3. Ontology / knowledge graph ---------------------------------------------------
def build_ontology(products, comp, materials, kpis) -> Graph:
    g = Graph()
    g.bind("ce", CE)
    for cls in ("Product", "Material", "RStrategy"):
        g.add((CE[cls], RDF.type, RDFS.Class))
    for prop in ("hasMaterial", "suitableFor", "recommendedStrategy"):
        g.add((CE[prop], RDF.type, RDF.Property))
    suitable = {True: ["R8 Recycle", "R6 Remanufacture"], False: ["R8 Recycle"]}
    for _, m in materials.iterrows():
        mat = CE[m["material"]]
        g.add((mat, RDF.type, CE.Material))
        g.add((mat, CE.recyclabilityRate, Literal(m["recyclability_rate"], datatype=XSD.decimal)))
        g.add((mat, CE.criticalRawMaterial, Literal(m["critical_raw_material"] == "yes")))
        for s in suitable[m["recyclability_rate"] >= 0.5]:
            g.add((mat, CE.suitableFor, CE[s.replace(" ", "_")]))
    for s in STRATEGIES:
        g.add((CE[s.replace(" ", "_")], RDF.type, CE.RStrategy))
        g.add((CE[s.replace(" ", "_")], RDFS.label, Literal(s)))
    for _, p in products.merge(kpis, on="product_id").iterrows():
        node = CE[p["product_id"]]
        g.add((node, RDF.type, CE.Product))
        g.add((node, RDFS.label, Literal(p["name"])))
        g.add((node, CE.recyclableShare, Literal(p["recyclable_share"], datatype=XSD.decimal)))
        g.add((node, CE.crmShare, Literal(p["crm_share"], datatype=XSD.decimal)))
    for _, c in comp.iterrows():
        g.add((CE[c["product_id"]], CE.hasMaterial, CE[c["material"]]))
    return g


SPARQL_CRM = """
PREFIX ce: <http://example.org/circular#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?name (GROUP_CONCAT(STRAFTER(STR(?m), "#"); separator=", ") AS ?critical_materials)
WHERE { ?p a ce:Product ; rdfs:label ?name ; ce:hasMaterial ?m .
        ?m ce:criticalRawMaterial true . }
GROUP BY ?name ORDER BY ?name
"""


# 4. Explainable scoring ------------------------------------------------------
COND = {"good": 1.0, "fair": 0.6, "poor": 0.2}
DEMAND = {"high": 1.0, "medium": 0.6, "low": 0.2}
WEIGHTS = {  # feature -> weight per strategy (transparent, editable by domain experts)
    "R3 Reuse":         {"condition": 0.5, "demand": 0.4, "age_young": 0.3, "hazardous": -0.2},
    "R4 Repair":        {"repairability": 0.6, "modular": 0.3, "condition": 0.2, "demand": 0.2},
    "R6 Remanufacture": {"modular": 0.4, "crm_share": 0.4, "value_density": 0.3, "repairability": 0.2},
    "R8 Recycle":       {"recyclable_share": 0.7, "condition_poor": 0.4, "age_old": 0.2},
}


def features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    f["condition"] = df["condition"].map(COND)
    f["condition_poor"] = 1 - f["condition"]
    f["demand"] = df["demand_secondary_market"].str.lower().map(DEMAND)
    f["age_young"] = (1 - df["age_years"] / 15).clip(0, 1)
    f["age_old"] = 1 - f["age_young"]
    f["repairability"] = df["repairability_score"] / 10
    f["modular"] = df["modular"].astype(float)
    f["hazardous"] = df["hazardous"].astype(float)
    f["crm_share"] = df["crm_share"]
    f["recyclable_share"] = df["recyclable_share"]
    f["value_density"] = (df["embodied_co2_kg"] / df["weight_kg"] / 10).clip(0, 1)
    return f


def score(f: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    scores, contrib = {}, {}
    for s, w in WEIGHTS.items():
        parts = pd.DataFrame({k: f[k] * v for k, v in w.items()})
        contrib[s] = parts
        scores[s] = parts.sum(axis=1)
    return pd.DataFrame(scores), contrib


def explain(row_idx, best, contrib) -> str:
    parts = contrib[best].loc[row_idx].sort_values(ascending=False)
    top = [f"{k} ({v:+.2f})" for k, v in parts.items() if abs(v) > 0.01][:3]
    return ", ".join(top)


# 5. ML model + explainability ------------------------------------------------
def synthetic_history(n=400, seed=0) -> tuple[pd.DataFrame, pd.Series]:
    """Historical expert decisions (synthetic, for demonstration): noisy version of the expert logic."""
    rng = np.random.default_rng(seed)
    f = pd.DataFrame({
        "condition": rng.choice([1.0, 0.6, 0.2], n), "demand": rng.choice([1.0, 0.6, 0.2], n),
        "age_young": rng.uniform(0, 1, n), "repairability": rng.uniform(0.2, 1, n),
        "modular": rng.integers(0, 2, n).astype(float), "hazardous": rng.integers(0, 2, n).astype(float),
        "crm_share": rng.uniform(0, 0.7, n), "recyclable_share": rng.uniform(0.2, 0.9, n), "value_density": rng.uniform(0, 1, n),
    })
    f["condition_poor"], f["age_old"] = 1 - f["condition"], 1 - f["age_young"]
    s, _ = score(f)
    y = (s + rng.normal(0, 0.08, s.shape)).idxmax(axis=1)
    return f, y


def train_and_explain(seed=0):
    X, y = synthetic_history(seed=seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    model = DecisionTreeClassifier(max_depth=5, random_state=seed).fit(Xtr, ytr)
    acc = model.score(Xte, yte)
    imp = permutation_importance(model, Xte, yte, n_repeats=20, random_state=seed)
    importance = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)
    return model, acc, importance


# 7. Optional LLM explanation ---------------------------------------------------
def llm_explanation(name, strategy, reasons) -> str | None:
    prompt = (f"In two sentences, explain to a product designer why '{strategy}' is recommended for a {name}. "
              f"Main factors from the scoring model: {reasons}. Be concrete and do not invent data.")
    if os.getenv("ANTHROPIC_API_KEY"):
        import anthropic
        r = anthropic.Anthropic().messages.create(model="claude-sonnet-4-5", max_tokens=200, messages=[{"role": "user", "content": prompt}])
        return r.content[0].text.strip()
    if os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI
        r = OpenAI().chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content.strip()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    raw = pd.read_csv(DATA / "products_raw.csv")
    materials = pd.read_csv(DATA / "materials.csv")
    products, comp = clean_products(raw)
    print(f"[1] Cleaned {len(raw)} raw rows -> {len(products)} products, {len(comp)} material links, "
          f"{int(products['repairability_imputed'].sum())} imputed repairability scores")

    kpis = build_database(products, comp, materials, OUT / "circular.db")
    print("[2] SQLite database built, CE KPIs computed with SQL")

    g = build_ontology(products, comp, materials, kpis)
    g.serialize(OUT / "knowledge_graph.ttl", format="turtle")
    crm = [(str(r.name), str(r.critical_materials)) for r in g.query(SPARQL_CRM)]
    print(f"[3] Knowledge graph: {len(g)} triples; SPARQL found {len(crm)} products with critical raw materials")

    df = products.merge(kpis, on="product_id").reset_index(drop=True)
    f = features(df)
    scores, contrib = score(f)
    df["recommended"] = scores.idxmax(axis=1)
    df["confidence_margin"] = (scores.max(axis=1) - scores.apply(lambda r: r.nlargest(2).iloc[-1], axis=1)).round(2)
    df["why"] = [explain(i, b, contrib) for i, b in zip(df.index, df["recommended"])]

    model, acc, importance = train_and_explain()
    df["ml_prediction"] = model.predict(f[model.feature_names_in_])
    agree = (df["ml_prediction"] == df["recommended"]).mean()
    print(f"[4-5] Scoring done; ML model test accuracy {acc:.0%}, agreement with rule-based logic {agree:.0%}")

    fb_path = DATA / "feedback.csv"
    df["final"], df["source"] = df["recommended"], "model"
    if fb_path.exists():
        fb = pd.read_csv(fb_path)
        for _, r in fb.iterrows():
            m = df["product_id"] == r["product_id"]
            df.loc[m, ["final", "source"]] = [r["override"], f"expert: {r['reason']}"]
    df["needs_review"] = df["confidence_margin"] < 0.1
    print(f"[6] Human-in-the-loop: {int((df['source'] != 'model').sum())} expert overrides applied, "
          f"{int(df['needs_review'].sum())} low-confidence cases flagged for review")

    if a.llm:
        df["llm_explanation"] = [llm_explanation(n, s, w) for n, s, w in zip(df["name"], df["final"], df["why"])]

    cols = ["product_id", "name", "recyclable_share", "crm_share", "embodied_co2_kg", "recommended", "why",
            "ml_prediction", "final", "source", "needs_review"] + (["llm_explanation"] if a.llm else [])
    df[cols].to_csv(OUT / "recommendations.csv", index=False)
    report = ["# Circular Advisor – recommendation report", "",
              f"Products analysed: {len(df)} · ML accuracy (test): {acc:.0%} · agreement rule vs. ML: {agree:.0%}", "",
              "## Recommendations", "", df[cols].to_markdown(index=False), "",
              "## What drives the ML model (permutation importance)", "", importance.round(3).to_frame("importance").to_markdown(), "",
              "## Products containing critical raw materials (SPARQL on the knowledge graph)", "",
              *[f"- {n}: {m}" for n, m in crm]]
    (OUT / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Done -> {OUT}/report.md, recommendations.csv, circular.db, knowledge_graph.ttl")


if __name__ == "__main__":
    main()
