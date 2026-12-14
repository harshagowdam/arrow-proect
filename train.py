"""Train on the Kaggle Store Sales files, backtest, and export a read-only serving database."""

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from features import make_features, recursive_predict

HORIZON = 16
KEYS = ["date", "store_nbr", "family"]
CATEGORIES = [
    "store_nbr",
    "family_code",
    "city_code",
    "state_code",
    "type_code",
    "cluster",
    "weekday",
    "month",
]


class Panel:
    def __init__(self, folder):
        folder = Path(folder)
        raw = pd.read_csv(
            folder / "train.csv",
            parse_dates=["date"],
            dtype={"sales": "float64", "onpromotion": "int16", "family": "category"},
        )
        test = pd.read_csv(folder / "test.csv", parse_dates=["date"])
        stores = pd.read_csv(folder / "stores.csv").set_index("store_nbr", verify_integrity=True)
        events = pd.read_csv(folder / "holidays_events.csv", parse_dates=["date"])
        self.info = {
            "source": "Corporación Favorita | Kaggle Store Sales - Time Series Forecasting",
            "raw_rows": len(raw),
            "raw_train_days": raw.date.nunique(),
            "observed_zero_rows": int(raw.sales.eq(0).sum()),
            "start": str(raw.date.min().date()),
            "cutoff": str(raw.date.max().date()),
            "file_sha256": {
                name: hashlib.file_digest((folder / name).open("rb"), "sha256").hexdigest()
                for name in ["train.csv", "test.csv", "stores.csv", "holidays_events.csv"]
            },
        }
        if raw[KEYS + ["sales", "onpromotion"]].isna().any().any() or (raw.sales < 0).any():
            raise ValueError("Sales and keys must be observed and quantities nonnegative.")
        self.series = pd.MultiIndex.from_frame(
            raw[["store_nbr", "family"]].drop_duplicates().sort_values(["store_nbr", "family"])
        )
        self.days = pd.date_range(raw.date.min(), test.date.max())
        self.ntrain = self.days.get_loc(raw.date.max()) + 1
        if len(self.days) - self.ntrain != HORIZON:
            raise ValueError("Expected a 16-day competition horizon.")
        index = pd.MultiIndex.from_product(
            [self.days, self.series.levels[0], self.series.levels[1]], names=KEYS
        )
        if len(index) != len(self.days) * len(self.series):
            raise ValueError("Expected a complete store × family grid.")
        future = test.set_index(KEYS, verify_integrity=True)
        expected_keys = index[self.ntrain * len(self.series) :]
        if len(future) != len(expected_keys) or len(expected_keys.difference(future.index)):
            raise ValueError(
                "Future keys must cover every store and family on each of the next 16 dates."
            )
        self.test = test
        obs = raw.set_index(KEYS, verify_integrity=True)
        shape = (len(self.days), len(self.series))
        self.y = obs.sales.reindex(index).to_numpy(dtype="float64").reshape(shape)
        self.promo = (
            pd.concat([obs.onpromotion, future.onpromotion])
            .reindex(index)
            .to_numpy(dtype="float32")
            .reshape(shape)
        )
        self.info["missing_calendar_dates"] = [
            str(x.date()) for x in self.days[: self.ntrain].difference(raw.date.unique())
        ]
        self.info.update(
            stores=int(raw.store_nbr.nunique()),
            families=int(raw.family.nunique()),
            series=len(self.series),
        )
        meta = self.series.to_frame(index=False).merge(stores, on="store_nbr", validate="many_to_one")
        if meta.isna().any().any():
            raise ValueError("Missing store metadata.")
        self.static = {"store_nbr": meta.store_nbr.to_numpy(), "cluster": meta.cluster.to_numpy()}
        self.codes = {}
        for col in ["family", "city", "state", "type"]:
            codes, values = pd.factorize(meta[col], sort=True)
            self.static[col + "_code"] = codes
            self.codes[col] = list(values)
        self.holiday = np.zeros(shape, dtype="int8")
        # Use planned holidays and effective transfer dates. Exclude retrospective events.
        events = events.loc[
            (~events.transferred) & events.type.isin(["Holiday", "Transfer", "Additional", "Bridge"])
        ]
        for e in events.itertuples():
            if e.date in self.days:
                mask = {
                    "National": np.ones(len(meta), bool),
                    "Regional": meta.state.eq(e.locale_name),
                    "Local": meta.city.eq(e.locale_name),
                }[e.locale]
                self.holiday[self.days.get_loc(e.date), np.asarray(mask)] = 1

    def fit(self, origin, threads):
        x = make_features(self.static, self.days, self.promo, self.holiday, 28, origin, self.y[:origin])
        target = self.y[28:origin].ravel()
        valid = np.isfinite(target)
        model = LGBMRegressor(
            n_estimators=150,
            learning_rate=0.075,
            num_leaves=55,
            min_child_samples=90,
            n_jobs=threads,
            random_state=42,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
        model.fit(x.loc[valid], np.log1p(target[valid]), categorical_feature=CATEGORIES)
        return model

    def forecast(self, model, origin):
        predicted = recursive_predict(
            model.predict, self.static, self.days, self.promo, self.holiday, self.y[:origin], HORIZON
        )
        prev_week = self.y[origin - 7 : origin].copy()
        if not np.isfinite(prev_week).all():
            for i in range(7):
                for d in range(origin - 14 + i, -1, -7):
                    if np.isfinite(prev_week[i]).all():
                        break
                    prev_week[i] = np.where(np.isfinite(prev_week[i]), prev_week[i], self.y[d])
            if not np.isfinite(prev_week).all():
                raise ValueError("Insufficient same-weekday history for the baseline.")
        baseline = prev_week[np.arange(HORIZON) % 7]
        return predicted, baseline

    def long(self, start, stop, **columns):
        df = pd.DataFrame(
            {
                "date": np.repeat(self.days[start:stop].strftime("%Y-%m-%d"), len(self.series)),
                "store_nbr": np.tile(self.series.get_level_values(0), stop - start),
                "family": np.tile(self.series.get_level_values(1), stop - start),
            }
        )
        for key, values in columns.items():
            df[key] = values.ravel()
        return df


def scores(frame, fold):
    records = []
    for level, keys in {
        "store_family": KEYS,
        "store": KEYS[:2],
        "family": ["date", "family"],
        "chain": ["date"],
    }.items():
        agg = frame.groupby(keys, observed=True)[["actual", "lightgbm", "seasonal_naive"]].sum()
        for model in ("lightgbm", "seasonal_naive"):
            diff = agg[model] - agg.actual
            logdiff = np.log1p(agg[model]) - np.log1p(agg.actual)
            records.append(
                {
                    "fold": fold,
                    "level": level,
                    "model": model,
                    "n": len(diff),
                    "rmsle": np.sqrt(np.mean(logdiff**2)),
                    "mae": np.mean(abs(diff)),
                    "rmse": np.sqrt(np.mean(diff**2)),
                }
            )
    return records


def build(data, out, threads=4):
    p = Panel(data)
    print("Inputs verified", p.info["raw_rows"], p.info["series"], flush=True)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"Choose a new output directory. Already exists: {out}")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        backtests, metrics = [], []
        for fold, origin in enumerate((p.ntrain - 2 * HORIZON, p.ntrain - HORIZON), start=1):
            model = p.fit(origin, threads)
            pred, naive = p.forecast(model, origin)
            hold = p.long(
                origin,
                origin + HORIZON,
                actual=p.y[origin : origin + HORIZON],
                lightgbm=pred,
                seasonal_naive=naive,
            )
            if hold.actual.isna().any():
                raise ValueError("Expected complete actual sales in both holdouts.")
            hold["fold"] = fold
            metrics.extend(scores(hold, fold))
            backtests.append(hold)
            print("Completed backtest", fold, flush=True)
        back = pd.concat(backtests, ignore_index=True)
        metrics.extend(scores(back, "pooled"))
        met = pd.DataFrame(metrics)
        met["fold"] = met.fold.astype(str)
        model = p.fit(p.ntrain, threads)
        pred, _ = p.forecast(model, p.ntrain)
        f = p.long(p.ntrain, len(p.days), sales=pred, onpromotion=p.promo[p.ntrain :])
        joblib.dump(
            {"model": model, "category_values": p.codes, "feature_names": model.feature_name_},
            stage / "model.joblib",
            compress=3,
        )
        model.booster_.save_model(str(stage / "lightgbm.txt"))
        sub = p.test.copy()
        sub["date"] = sub.date.dt.strftime("%Y-%m-%d")
        sub = sub.merge(f[KEYS + ["sales"]], on=KEYS, validate="one_to_one")[
            ["id", "sales"]
        ].sort_values("id")
        if len(sub) != len(f) or not np.isfinite(sub.sales).all():
            raise ValueError("Forecast export is incomplete.")
        sub.to_csv(stage / "submission.csv", index=False)
        f.to_csv(stage / "forecast.csv", index=False)
        met.to_csv(stage / "metrics.csv", index=False)
        back.to_csv(stage / "backtest.csv.gz", index=False)
        history_days = 56
        recent = p.long(p.ntrain - history_days, p.ntrain, sales=p.y[p.ntrain - history_days : p.ntrain])
        recent = recent.dropna(subset=["sales"])
        p.info.update(
            forecast_start=f.date.min(),
            forecast_end=f.date.max(),
            forecast_rows=len(f),
            history_start=recent.date.min(),
            history_end=recent.date.max(),
            forecast_model="LightGBM",
            folds=[{"start": x.date.min(), "end": x.date.max()} for x in backtests],
        )
        with sqlite3.connect(stage / "retail.db") as conn:
            context = p.series.to_frame(index=False)
            for name, values in p.static.items():
                context[name] = values
            context.to_sql("series_features", conn, index=False)
            conn.execute("CREATE UNIQUE INDEX series_key ON series_features(store_nbr, family)")
            calendar = p.long(p.ntrain, len(p.days), holiday=p.holiday[p.ntrain :])
            calendar = calendar[["date", "store_nbr", "holiday"]].drop_duplicates()
            calendar.to_sql("store_calendar", conn, index=False)
            conn.execute("CREATE UNIQUE INDEX calendar_key ON store_calendar(date, store_nbr)")
            for name, df in [("forecast", f), ("history", recent), ("metrics", met)]:
                df.to_sql(name, conn, index=False)
            for table in ("forecast", "history"):
                conn.execute(f"CREATE UNIQUE INDEX {table}_key ON {table}(date, store_nbr, family)")
            for name, cols in [
                ("store", "date,store_nbr"),
                ("family", "date,family"),
                ("chain", "date"),
            ]:
                conn.execute(
                    f"CREATE VIEW daily_{name} AS SELECT {cols}, SUM(sales) AS sales FROM forecast GROUP BY {cols}"
                )
        (stage / "run.json").write_text(
            json.dumps(p.info, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        os.rename(stage, out)
    print("Exported to", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results_new")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    build(args.data, args.out, args.threads)
