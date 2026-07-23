"""Build the training table and train the Bayesian win-probability models.

Two variants are trained (paper sections 3.2 and 4.4):
  full - all ten game-state features (requires detailed event data)
  live - the simplified real-time feature set (key events only), used for
         matches where no open event stream exists, like the 2026 World Cup
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from winprob import FULL_FEATURES, LIVE_FEATURES
from winprob import elo
from winprob import statsbomb as sb
from winprob.frames import training_rows
from winprob.model import (WinProbModel, expected_calibration_error, fit_advi,
                           ranked_probability_score)
from winprob.xt import load_grid

ROOT = Path(__file__).resolve().parents[1]


def build_table(data_dir, refresh=False):
    cache = data_dir / "training_table.npz"
    meta_path = data_dir / "training_matches.json"
    n_events = len(list((data_dir / "statsbomb" / "events").glob("*.json")))
    if cache.exists() and meta_path.exists() and not refresh:
        saved = json.loads(meta_path.read_text())
        if isinstance(saved, dict) and saved.get("n_events") == n_events:
            z = np.load(cache)
            return {k: z[k] for k in z.files}, saved["matches"]
        print("event corpus changed -> rebuilding training table")

    grid = load_grid(data_dir)
    metas = list(sb.iter_match_meta(data_dir / "statsbomb"))

    clubs = sorted({(m[side], m["country"]) for m in metas
                    if not m["national"] for side in ("home", "away")})
    unresolved = [n for n, c in clubs if not elo.club_resolvable(n, c, data_dir)]
    if unresolved:
        raise SystemExit(f"club Elo name resolution failed for {unresolved}; "
                         f"add entries to elo.CLUB_OVERRIDES / elo.FD_OVERRIDES")
    if clubs:
        print(f"resolved {len(clubs)} club names for Elo lookups")

    print(f"building training table from {len(metas)} matches ...", flush=True)
    parts, matches = [], []
    t0 = time.time()
    for i, m in enumerate(metas):
        home_t, away_t, _ = sb.match_tallies(data_dir / "statsbomb", m, grid)
        eh = elo.elo_before(m["home"], m["date"], data_dir,
                            national=m["national"], country=m["country"])
        ea = elo.elo_before(m["away"], m["date"], data_dir,
                            national=m["national"], country=m["country"])
        X, y, t, ih = training_rows(home_t, away_t, eh, ea)
        parts.append((X, y, t, ih, np.full(len(y), i)))
        matches.append({
            "idx": i, "match_id": m["match_id"], "date": m["date"].isoformat(),
            "home": m["home"], "away": m["away"],
            "competition": m["competition"], "season": m["season"],
            "national": m["national"],
            "elo_home": eh, "elo_away": ea,
            "reg_home": int(home_t["goals"].sum()),
            "reg_away": int(away_t["goals"].sum()),
        })
        if (i + 1) % 200 == 0:
            print(f"  parsed {i + 1}/{len(metas)} ({time.time() - t0:.0f}s)", flush=True)

    table = {
        "X": np.concatenate([p[0] for p in parts]),
        "y": np.concatenate([p[1] for p in parts]),
        "t": np.concatenate([p[2] for p in parts]).astype(np.int64),
        "is_home": np.concatenate([p[3] for p in parts]),
        "match": np.concatenate([p[4] for p in parts]).astype(np.int64),
    }
    np.savez_compressed(cache, **table)
    meta_path.write_text(json.dumps({"n_events": n_events, "matches": matches}))

    srcs = [elo.elo_source(m[s], national=m["national"])
            for m in matches for s in ("home", "away")]
    print(f"table: {table['X'].shape[0]} team-frame rows; Elo sources: "
          f"{ {s: srcs.count(s) for s in set(srcs)} }", flush=True)
    return table, matches


def outcome_of(match):
    d = match["reg_home"] - match["reg_away"]
    return 0 if d > 0 else (1 if d == 0 else 2)


def subset(table, match_ids):
    mask = np.isin(table["match"], match_ids)
    return {k: v[mask] for k, v in table.items()}


def train_one(name, features, table, iters, samples, seed, save_dir=None):
    cols = [FULL_FEATURES.index(f) for f in features]
    n_rows = table["X"].shape[0]
    minibatch = 65536 if n_rows > 150000 else None
    print(f"\n=== training '{name}': {len(features)} features, {n_rows} rows"
          + (f" (minibatch {minibatch})" if minibatch else "")
          + f", {iters} ADVI iterations ===", flush=True)
    t0 = time.time()
    posterior, hist = fit_advi(table["X"][:, cols], table["y"], table["t"],
                               table["is_home"], n_iter=iters,
                               n_samples=samples, seed=seed,
                               minibatch=minibatch)
    print(f"  {time.time() - t0:.0f}s; ELBO trace: {hist[0]:.0f} -> "
          f"{hist[len(hist) // 2]:.0f} -> {np.mean(hist[-1000:]):.0f}", flush=True)
    model = WinProbModel(posterior["a"], posterior["beta"], posterior["ha"], features)
    mean_w = posterior["a"].mean(axis=(0, 1))
    print("  mean time-averaged weights:",
          {f: round(float(w), 4) for f, w in zip(features, mean_w)})
    print(f"  beta {posterior['beta'].mean():+.3f} | home advantage "
          f"{posterior['ha'].mean():+.3f}", flush=True)
    if save_dir is not None:
        save_dir.mkdir(exist_ok=True)
        model.save(save_dir / f"{name}.npz")
        print(f"  saved -> {save_dir / (name + '.npz')}")
    return model


def evaluate(model, table, matches, holdout_idx):
    cols = [FULL_FEATURES.index(f) for f in model.features]
    windows = {"H1": slice(0, 50), "H2": slice(50, 99),
               "final10": slice(89, 99), "overall": slice(0, 99)}
    rps = {w: [] for w in windows}
    preds, actuals = [], []
    for i in holdout_idx:
        rows = table["match"] == i
        Xm, tm, hm = table["X"][rows][:, cols], table["t"][rows], table["is_home"][rows]
        Xh = np.vstack([Xm[hm == 1][np.argsort(tm[hm == 1])]] * 1)
        Xa = Xm[hm == 0][np.argsort(tm[hm == 0])]
        Xh, Xa = np.vstack([Xh, Xh[-1]]), np.vstack([Xa, Xa[-1]])  # pad frame 100
        probs = model.predict_match(Xh, Xa, neutral=False)
        out = outcome_of(matches[i])
        r = ranked_probability_score(probs[:99], out)
        for w, sl in windows.items():
            rps[w].append(r[sl].mean())
        preds.append(probs[:99])
        actuals.extend([out] * 99)
    line = " | ".join(f"{w} {np.mean(v):.4f}" for w, v in rps.items())
    ece = expected_calibration_error(np.vstack(preds), np.array(actuals), bins=5)
    print(f"  holdout RPS: {line}\n  holdout ECE (M=5): {ece:.4f}", flush=True)
    intl = [r for r, i in zip(rps["overall"], holdout_idx)
            if matches[i].get("national")]
    club = [r for r, i in zip(rps["overall"], holdout_idx)
            if not matches[i].get("national")]
    if intl and club:
        print(f"  RPS by type: internationals {np.mean(intl):.4f} "
              f"(n={len(intl)}) | clubs {np.mean(club):.4f} (n={len(club)})",
              flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iters", type=int, default=200000,
                    help="ADVI iterations for the final models (paper: 200k)")
    ap.add_argument("--eval-iters", type=int, default=80000)
    ap.add_argument("--samples", type=int, default=2000,
                    help="posterior samples kept (paper uses 2000)")
    ap.add_argument("--holdout", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--refresh-table", action="store_true")
    args = ap.parse_args()

    data_dir = ROOT / "data"
    table, matches = build_table(data_dir, refresh=args.refresh_table)
    outs = np.array([outcome_of(m) for m in matches])
    print(f"outcomes: {np.mean(outs == 0):.0%} home win, {np.mean(outs == 1):.0%} "
          f"draw, {np.mean(outs == 2):.0%} away win (regulation)")

    variants = {"full": FULL_FEATURES, "live": LIVE_FEATURES}

    if not args.skip_eval and args.holdout > 0:
        rng = np.random.default_rng(args.seed)
        idx = rng.permutation(len(matches))
        n_hold = int(len(matches) * args.holdout)
        hold, train_ids = idx[:n_hold], idx[n_hold:]
        print(f"\n--- holdout evaluation: {len(train_ids)} train / {n_hold} "
              f"holdout matches, {args.eval_iters} iterations ---")
        sub = subset(table, train_ids)
        for name, feats in variants.items():
            m = train_one(f"eval-{name}", feats, sub, args.eval_iters,
                          args.samples, args.seed)
            evaluate(m, table, matches, hold)

    print(f"\n--- final models on all {len(matches)} matches ---")
    for name, feats in variants.items():
        model = train_one(name, feats, table, args.iters, args.samples,
                          args.seed, save_dir=ROOT / "models")
        if name == "full":
            from winprob.plotting import plot_coefficients

            out_dir = ROOT / "output"
            out_dir.mkdir(exist_ok=True)
            feature_sd = {f: float(table["X"][:, FULL_FEATURES.index(f)].std())
                          for f in FULL_FEATURES}
            plot_coefficients(model, out_dir / "coefficients_full.png", feature_sd)
            print(f"  coefficient chart -> {out_dir / 'coefficients_full.png'}")


if __name__ == "__main__":
    main()
