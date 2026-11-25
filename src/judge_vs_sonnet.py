"""Head-to-head on the same pairs: Sonnet (saved grades) vs Qwen judges (base and fine-tuned, on Tinker).

The pairs are extractability.py's Twitter set: 50 synthetic queries x (1 implicit positive + 1 hard
negative = the top dense-ranked tweet that is not a positive). Sonnet's 0-3 grades on the full texts
are read from archive/extractability/grades_twitter_synth2.jsonl; nothing is sent to Sonnet here.
Fine-tuned judges were trained on the "tune" half of the queries, so results are also reported on
the "eval" half alone, where no judge has seen the query.

    python judge_vs_sonnet.py --judges base:Qwen/Qwen3-8B ft:tw8b_pilot2k_lr1e-4
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import judge_tinker as jt

ROOT = Path(__file__).resolve().parent.parent


def main(a):
    import tinker
    G = [json.loads(l) for l in open(ROOT / "archive" / "extractability" / "grades_twitter_synth2.jsonl")]
    G = [g for g in G if g["cond"] == "full"]
    sonnet = [json.loads(g["reply"])["grade"] for g in G]
    qtext = {q["_id"]: q["text"] for q in map(json.loads, open(ROOT / "data" / "twitter_synth2" / "queries.jsonl"))}
    text = {d["_id"]: " ".join(d["text"].split())[:2500] for d in map(json.loads, open(ROOT / "data" / "twitter" / "corpus.jsonl"))}
    split = json.load(open(jt.J / "split.json"))
    ev = set(split["eval"])
    y = np.array([g["y"] for g in G])
    in_ev = np.array([g["q"] in ev for g in G])
    scores = {"Sonnet 5.5 (saved 0-3 grades)": np.array(sonnet, float)}
    sc = jt.service()
    for spec in a.judges:
        name, ref = spec.split(":", 1)
        if "/" in ref:
            client, label = sc.create_sampling_client(base_model=ref), f"{ref.split('/')[-1]} base"
        else:
            path = open(jt.RUNS / ref / "sampler_path.txt").read().strip()
            client, label = sc.create_sampling_client(model_path=path), f"Qwen3-8B fine-tuned ({ref})"
        client = client.result() if hasattr(client, "result") else client
        P = jt.Prompter(client.get_tokenizer())
        params = tinker.SamplingParams(max_tokens=1, temperature=1.0)
        futs = [client.sample(prompt=tinker.ModelInput.from_ints(P(qtext[g["q"]], text[g["d"]])), num_samples=1,
                              sampling_params=params, topk_sample_logprobs=20) for g in G]
        scores[label] = np.array([jt.p_yes(f.result().sequences[0].topk_logprobs[0], P) for f in futs])
    out = []
    for label, s in scores.items():
        row = {"judge": label, "auc_all_50q": roc_auc_score(y, s), "auc_eval_queries": roc_auc_score(y[in_ev], s[in_ev]),
               "n_eval_queries": int(in_ev.sum() // 2)}
        # pairwise win rate per query: does the positive outscore that query's negative?
        wins = []
        for q in sorted({g["q"] for g in G}):
            i = [k for k, g in enumerate(G) if g["q"] == q]
            p = [s[k] for k in i if y[k] == 1]
            n = [s[k] for k in i if y[k] == 0]
            if p and n:
                wins.append(1.0 if p[0] > n[0] else 0.5 if p[0] == n[0] else 0.0)
        row["per_query_win_rate"] = float(np.mean(wins))
        out.append(row)
        print(json.dumps(row))
    json.dump({"pairs": [{**g, **{k: float(v[i]) for k, v in scores.items()}} for i, g in enumerate(G)], "summary": out},
              open(jt.J / "vs_sonnet.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", nargs="+", default=["base:Qwen/Qwen3-8B", "ft:tw8b_pilot2k_lr1e-4"])
    main(ap.parse_args())
