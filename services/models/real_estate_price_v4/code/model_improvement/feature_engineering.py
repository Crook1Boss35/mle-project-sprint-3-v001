"""Преобразования признаков, оценка и регистрация модели этапа 3."""

from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, OneHotEncoder, PolynomialFeatures, StandardScaler


RANDOM_STATE = 42
THREADS = 2
AUTOFEAT_COLUMNS = ["total_area", "rooms", "ceiling_height"]
AUTOFEAT_SAMPLE_SIZE = 8000
ADDED_COLUMNS = ["living_area_share", "relative_floor"]
BUILDING_TYPE = "building_type_int"
VALIDATION_RUNS = {
    "baseline_control": "fe_validation_baseline",
    "sklearn": "fe_validation_sklearn",
    "sklearn_autofeat": "fe_validation_sklearn_autofeat",
}
FINAL_RUN = "fe_sprint2_selected"


def add_property_features(frame):
    """Добавить долю жилой площади и относительный этаж по исходным полям."""
    return frame.assign(
        living_area_share=frame["living_area"].div(frame["total_area"].where(frame["total_area"] > 0)),
        relative_floor=frame["floor"].div(frame["floors_total"].where(frame["floors_total"] > 0)),
    )


def property_feature_names(_, names):
    return [*names, *ADDED_COLUMNS]


def area_by_type(encoded):
    """Умножить стандартизованную площадь на one-hot столбцы типов здания."""
    return encoded[:, :1] * encoded[:, 1:]


def area_by_type_names(_, names):
    return [f"area_x_{name}" for name in names[1:]]


class AutoFeatFeatures(TransformerMixin, BaseEstimator):
    """Подобрать формулы на подвыборке train и вернуть только новые столбцы."""

    def fit(self, x, y):
        from autofeat import AutoFeatRegressor

        positions = np.random.default_rng(RANDOM_STATE).choice(
            len(x), size=min(len(x), AUTOFEAT_SAMPLE_SIZE), replace=False,
        )
        self.generator_ = AutoFeatRegressor(
            feateng_steps=1,
            featsel_runs=0,
            transformations=("log", "sqrt", "^2"),
            n_jobs=1,
            verbose=0,
        )
        self.generator_.fit(x.iloc[positions], np.asarray(y)[positions])
        self.formulas_ = list(self.generator_.new_feat_cols_)
        return self

    def transform(self, x):
        return self.generator_.transform(x).loc[:, self.formulas_].to_numpy()

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.formulas_, dtype=object)


def make_feature_pipeline(model, raw_columns, *, use_autofeat):
    """Собрать единый Pipeline из заданных преобразований и CatBoost baseline."""
    raw_numeric = [column for column in raw_columns if column != BUILDING_TYPE]
    polynomial = Pipeline([
        ("scale", StandardScaler()),
        # Только квадраты и попарные произведения без копий исходных столбцов.
        ("expand", PolynomialFeatures(degree=(2, 2), include_bias=False)),
    ])
    area_type = Pipeline([
        ("encode", ColumnTransformer([
            ("scale_area", StandardScaler(), ["total_area"]),
            ("type", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [BUILDING_TYPE]),
        ], verbose_feature_names_out=False)),
        ("multiply", FunctionTransformer(area_by_type, feature_names_out=area_by_type_names)),
    ])
    transforms = [
        ("numeric", "passthrough", [*raw_numeric, *ADDED_COLUMNS]),
        ("building_type", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), [BUILDING_TYPE]),
        ("polynomial", polynomial, ["total_area", "ceiling_height"]),
        ("quantile_bins", KBinsDiscretizer(n_bins=6, encode="onehot-dense", strategy="quantile", subsample=None), ["total_area", "build_year"]),
        ("area_by_type", area_type, ["total_area", BUILDING_TYPE]),
    ]
    if use_autofeat:
        transforms.append(("autofeat", AutoFeatFeatures(), AUTOFEAT_COLUMNS))
    return Pipeline([
        ("ratios", FunctionTransformer(add_property_features, feature_names_out=property_feature_names)),
        ("preprocessor", ColumnTransformer(transforms)),
        ("model", clone(model).set_params(thread_count=THREADS)),
    ])


def fit_timed(pipeline, x, y):
    start = perf_counter()
    pipeline.fit(x, y)
    return perf_counter() - start


def evaluate(pipeline, x, y):
    """Оценить полный Pipeline, включая время преобразований при predict."""
    start = perf_counter()
    predictions = pipeline.predict(x, thread_count=THREADS)
    seconds = perf_counter() - start
    metrics = {
        "mae": float(mean_absolute_error(y, predictions)),
        "rmse": float(mean_squared_error(y, predictions) ** 0.5),
        "r2": float(r2_score(y, predictions)),
        "predict_seconds": seconds,
        "feature_count": len(pipeline[:-1].get_feature_names_out()),
    }
    return metrics, predictions


def prediction_digest(predictions):
    return sha256(np.asarray(predictions, dtype="<f8").tobytes()).hexdigest()


def log_feature_experiments(env_file, validation, test, candidates, fitted, selected, x_test, predictions):
    """Залогировать валидацию и финальную модель, затем сравнить её предсказания из Registry."""
    import mlflow
    import mlflow.pyfunc
    import mlflow.sklearn
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    from mlflow_server.register_baseline import EXPERIMENT_NAME, MODEL_NAME, SOURCE_COMMIT, configure_s3

    bucket = configure_s3(env_file)
    tracking_uri = "http://127.0.0.1:5000"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None or not experiment.artifact_location.startswith(f"s3://{bucket}/real_estate_sprint2/"):
        raise ValueError("Эксперимент спринта 2 недоступен или использует другой бакет")

    source = Path(__file__).resolve()
    recipe_sha = sha256(source.read_bytes()).hexdigest()
    base_tags = {"stage": "feature_engineering", "source_commit": SOURCE_COMMIT, "recipe_sha256": recipe_sha}

    def finished_run(variant, split):
        runs = client.search_runs([experiment.experiment_id], filter_string=(
            f"tags.recipe_sha256 = '{recipe_sha}' AND tags.variant = '{variant}' AND tags.split = '{split}'"
        ), max_results=10)
        return next((run.info.run_id for run in runs if run.info.status == "FINISHED"), None)

    validation_ids = {}
    for variant, scores in validation.items():
        run_id = finished_run(variant, "validation")
        if run_id is None:
            tags = {**base_tags, "variant": variant, "split": "validation"}
            with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=VALIDATION_RUNS[variant], tags=tags) as run:
                mlflow.log_metrics({f"validation_{key}": value for key, value in scores.items()})
                mlflow.log_param("model_iterations", candidates[variant].named_steps["model"].get_param("iterations"))
                mlflow.log_param("uses_autofeat", variant == "sklearn_autofeat")
                if variant == "sklearn_autofeat":
                    auto = candidates[variant].named_steps["preprocessor"].named_transformers_["autofeat"]
                    mlflow.log_dict({"formulas": auto.formulas_}, "source/autofeat_formulas.json")
                run_id = run.info.run_id
        validation_ids[variant] = run_id

    digest = prediction_digest(predictions)
    run_id = finished_run(selected, "test")
    if run_id is None:
        tags = {**base_tags, "variant": selected, "split": "test", "prediction_sha256": digest}
        packages = ["mlflow", "catboost", "scikit-learn", "numpy", "pandas", "scipy", "joblib", "cloudpickle"]
        if selected == "sklearn_autofeat":
            packages.extend(["autofeat", "numba", "llvmlite", "sympy", "pint"])
        with TemporaryDirectory() as bundle, mlflow.start_run(
            experiment_id=experiment.experiment_id, run_name=FINAL_RUN, tags=tags,
        ) as run:
            code = Path(bundle) / "model_improvement"
            code.mkdir()
            (code / "__init__.py").touch()
            copy2(source, code / source.name)
            mlflow.log_params({"selection_metric": "rmse", "model_iterations": 100, "threads": THREADS,
                "test_rows": len(x_test), "polynomial_degree": 2, "quantile_bins": 6,
                "autofeat_sample_rows": AUTOFEAT_SAMPLE_SIZE if selected == "sklearn_autofeat" else 0})
            mlflow.log_metrics({f"test_{key}": value for key, value in test[selected].items()})
            mlflow.log_dict({"validation": validation, "test": test}, "evaluation/comparison.json")
            mlflow.log_dict({"features": fitted[:-1].get_feature_names_out().tolist()}, "source/features.json")
            mlflow.log_artifact(str(source), artifact_path="source")
            mlflow.sklearn.log_model(
                fitted, artifact_path="model", signature=infer_signature(x_test, predictions),
                code_paths=[str(code)], pip_requirements=[f"{name}=={version(name)}" for name in packages],
            )
            run_id = run.info.run_id

    run = client.get_run(run_id)
    if run.info.status != "FINISHED" or run.data.tags["prediction_sha256"] != digest:
        raise ValueError("В MLflow найден запуск с несовпадающими предсказаниями")
    registered = next((item for item in client.search_model_versions(f"name = '{MODEL_NAME}'") if item.run_id == run_id), None)
    if registered is None:
        registered = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME, await_registration_for=60)
    registered = client.get_model_version(MODEL_NAME, registered.version)
    if registered.status != "READY" or registered.run_id != run_id:
        raise RuntimeError("Версия Pipeline в Registry недоступна")

    model_uri = f"models:/{MODEL_NAME}/{registered.version}"
    loaded = mlflow.pyfunc.load_model(model_uri)
    if loaded.metadata.signature.inputs.input_names() != list(x_test.columns):
        raise ValueError("Сигнатура модели в Registry расходится с исходными признаками")
    np.testing.assert_array_equal(loaded.predict(x_test), predictions)
    return {
        "experiment_id": experiment.experiment_id,
        "run_id": run_id,
        "run_name": FINAL_RUN,
        "model_uri": model_uri,
        "model_status": registered.status,
        "artifact_uri": run.info.artifact_uri,
        "validation_run_ids": validation_ids,
        "verified_predictions": len(predictions),
        "prediction_sha256": digest,
    }
