# Circular Advisor

Prototype of an **AI-supported assistance system for circular-economy decisions**: it recommends an end-of-life strategy (R3 Reuse, R4 Repair, R6 Remanufacture, R8 Recycle) for each product and explains why.

## Pipeline

| Step | What it does | Tech |
|---|---|---|
| 1. Data preparation | Cleans raw product data (duplicates, inconsistent labels, yes/Y/no flags), parses material compositions, imputes missing repairability scores by category and flags them | pandas |
| 2. Relational database | Stores products, materials and product–material links; computes CE KPIs (recyclable share, critical-raw-material share, embodied CO₂) with SQL | SQLite, SQL |
| 3. Knowledge graph | Ontology linking products, materials, KPIs and R-strategies; exported as Turtle and queried with SPARQL (e.g. "which products contain critical raw materials?") | rdflib (RDF/RDFS) |
| 4. Explainable scoring | Transparent weighted scoring per R-strategy; every recommendation lists the top contributing factors | Python |
| 5. ML + XAI | Decision tree trained on (synthetic) historical expert decisions, explained with permutation importance and compared with the rule-based logic | scikit-learn |
| 6. Human-in-the-loop | Expert overrides from `data/feedback.csv` are applied and logged; low-confidence cases are flagged for review | pandas |
| 7. LLM explanation (optional) | Turns the top factors into a short plain-language explanation for designers | OpenAI / Anthropic API |

## Run

```bash
pip install pandas scikit-learn rdflib tabulate
python circular_advisor.py          # writes output/report.md, recommendations.csv, circular.db, knowledge_graph.ttl
python circular_advisor.py --llm    # with OPENAI_API_KEY or ANTHROPIC_API_KEY set
```

## Notes and limitations
- The 12 products, material factors and the historical decisions are **sample data** for demonstration; scores and weights would need to be calibrated with domain experts and real PLM/ERP data.
- Weights live in one dictionary (`WEIGHTS`) so domain experts can adjust them without touching the logic.
