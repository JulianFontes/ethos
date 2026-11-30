"""Ask an LLM (default gpt-6-luna) to select the --top (default 3) VISPA values most relevant to moderating each unique
comment from each of the 5 VISPA categories, most relevant first.

Categories come from prompts/profiles/vispa-moral-profile/*.yaml. Writes one JSON line per comment:
  {"id", "comment", "selected": {category: [values, most relevant first]}, "values": [all selected values]}
Comments already in the output are skipped.

Usage:
    python scripts/experiments/select_values.py                # 1 comment (quick check)
    python scripts/experiments/select_values.py --limit 0      # all unique comments, 16 calls at a time
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm

from ethos.llm import connect

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "data/processed/civil-comments/consensus_n2000_train/sample.csv"
CATEGORIES = ROOT / "prompts/profiles/vispa-moral-profile"
PROMPT = ROOT / "prompts/value_selection/select_by_category.txt"
OUT = ROOT / "data/processed/civil-comments/consensus_n2000_train/value_ranking/{model}_top{top}.jsonl"


def load_categories():
    """{category name: [values]}, the name taken from each yaml's header comment, e.g. '# Moral Theories (7)'."""
    cats = {}
    for f in sorted(CATEGORIES.glob("*.yaml")):
        name = f.read_text().splitlines()[0].lstrip("# ").rsplit(" (", 1)[0]
        cats[name] = list(yaml.safe_load(f.read_text())["values"])
    return cats


def selection_schema(cats, top):
    return {"type": "object", "additionalProperties": False, "required": list(cats),
            "properties": {c: {"type": "array", "items": {"type": "string", "enum": v}, "minItems": top,
                               "maxItems": top} for c, v in cats.items()}}


def clean_selection(selection, cats, top):
    """Drop repeated values (keeping the first, higher-ranked one) and warn when a category has the wrong count."""
    out = {}
    for c in cats:
        chosen = list(dict.fromkeys(selection[c]))[:top]
        if len(chosen) != top:
            print(f"warning: {c} got {len(chosen)} values: {chosen}")
        out[c] = chosen
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--limit", type=int, default=1, help="number of comments (0 = all)")
    p.add_argument("--top", type=int, default=3, help="values selected per category")
    p.add_argument("--workers", type=int, default=16, help="parallel API calls")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    out = args.out or Path(str(OUT).format(model=args.model.replace(":", "_").replace("/", "_"), top=args.top))
    out.parent.mkdir(parents=True, exist_ok=True)

    cats = load_categories()
    listing = "\n\n".join(f"{c}:\n" + "\n".join(f"- {v}" for v in values) for c, values in cats.items())
    template = PROMPT.read_text().replace("{values_by_category}", listing).replace("{top}", str(args.top))
    schema = selection_schema(cats, args.top)

    comments = pd.read_csv(SAMPLE).drop_duplicates("comment_text")[["id", "comment_text"]]
    if args.limit:
        comments = comments.head(args.limit)
    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    todo = comments[~comments["id"].isin(done)]

    backend, client, model = connect(args.model)

    def ask(row):
        answer = backend.chat_json(client, model, system="",
                                   user=template.replace("{comment}", row.comment_text), schema=schema)
        return row, clean_selection(answer, cats, args.top)

    with out.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(ask, row) for row in todo.itertuples()]
        for fut in tqdm(as_completed(futures), total=len(futures)):
            row, selected = fut.result()
            f.write(json.dumps({"id": row.id, "comment": row.comment_text, "selected": selected,
                                "values": [v for chosen in selected.values() for v in chosen]}) + "\n")
            f.flush()
    print(f"{len(todo)} new, {len(done)} already done -> {out}")


if __name__ == "__main__":
    main()
