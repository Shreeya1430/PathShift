"""Slide-supervised K-shot LOCO, separate from patch-supervised probes."""
import argparse
import json

import numpy as np

from ml.config import ALL_CENTERS, FEW_SHOT_K_VALUES, RANDOM_SEEDS, RESULTS_DIR
from ml.data.dataset import load_manifest, build_slide_table, get_loco_indices
from ml.experiments.run_experiments import binary_metrics, load_cached_features
from ml.models.heads import train_attention_mil, predict_attention_mil


def support_indices(train, k, seed):
    rng = np.random.default_rng(seed)
    classes = [train.index[train.slide_label == label].to_numpy() for label in (0, 1)]
    if min(map(len, classes)) < k:
        return None
    return np.concatenate([rng.permutation(ids)[:k] for ids in classes])


def evaluate(df, slides, features, seeds):
    slides = slides.dropna(subset=["slide_label"])
    if slides.slide_id.duplicated().any():
        raise ValueError("Repeated slide identifier")
    records = []
    for c in ALL_CENTERS:
        get_loco_indices(df, c)
        train = slides[slides.center != c]
        test = slides[slides.center == c]
        for k in FEW_SHOT_K_VALUES:
            for seed in seeds:
                row = dict(center=c, k=k, seed=seed, n_positive=int(train.slide_label.sum()),
                           n_negative=int((train.slide_label == 0).sum()))
                row.update(unit="slide", protocol="LOCO", preprocessing="raw", n_eval=len(test),
                           missing_positive=max(0,k-row["n_positive"]), missing_negative=max(0,k-row["n_negative"]))
                records.append(row)
                chosen = support_indices(train, k, seed)
                if chosen is None:
                    row.update(status="insufficient_slides_in_cohort", reason="Insufficient distinct training slides per class")
                    continue
                if test.slide_label.nunique() != 2:
                    row.update(status="insufficient_test_classes",reason="Binary held-out comparison needs both classes")
                    continue
                support = train.loc[chosen]
                bags = [(features[r.indices], r.slide_label, None) for r in support.itertuples()]
                model, _ = train_attention_mil(bags, seed=seed, epochs=28, aux_instance_weight=0)
                probs = np.array([predict_attention_mil(model, features[r.indices])[0]
                                  for r in test.itertuples()])
                row.update(status="completed", support=support.slide_id.tolist(),
                           metrics=binary_metrics(test.slide_label.to_numpy(), probs),
                           predictions=dict(zip(test.slide_id, probs.tolist())))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbones", nargs="+", required=True)
    args = parser.parse_args()
    df = load_manifest()
    slides = build_slide_table(df, strict=False)
    output = RESULTS_DIR / "slide_budget_audit"
    output.mkdir(exist_ok=True)
    slides.drop(columns="indices").to_csv(output / "slide_manifest.csv", index=False)
    for bb in args.backbones:
        features = load_cached_features(bb, "raw", df)
        if features is None:
            raise FileNotFoundError(f"Missing raw embeddings for {bb}")
        records = evaluate(df, slides, features, RANDOM_SEEDS)
        for row in records:
            row.update(model=bb,id=f"{bb}-slide-{row['center']}-{row['seed']}-{row['k']}",strategy="gated_mil",
                       dataset="CAMELYON17 sampled bags", n_train=2*row["k"] if row["status"]=="completed" else 0)
        path = output / f"slide_loco_{bb}.json"
        path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(bb, sum(r["status"] == "completed" for r in records), "completed of", len(records))


if __name__ == "__main__":
    main()
