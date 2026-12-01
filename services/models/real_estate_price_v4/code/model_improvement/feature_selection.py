"""SFS, SBS и регистрация пайплайна с отобранными признаками."""

from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from model_improvement.feature_engineering import BUILDING_TYPE, RANDOM_STATE, THREADS, prediction_digest


SEARCH_ROWS = 12_000
SEARCH_VALID_ROWS = 3_000
SEARCH_ITERATIONS = 50
GROUP_RANGE = (8, 16)
FE_RUN_ID = "f5aa0bb393614dec8f674850b369b2f4"
VALIDATION_RUNS = {"sfs": "fs_validation_sfs", "sbs": "fs_validation_sbs"}
FINAL_RUN = "fs_sprint2_selected"


def feature_groups(names):
    """Сохранить one-hot столбцы и интервалы одной переменной как единый блок."""
    groups = {}
    grouped = {"building_type", "area_by_type", "polynomial"}
    for index, name in enumerate(names):
        prefix, _, _ = name.partition("__")
        if prefix in grouped:
            key = prefix
        elif prefix == "quantile_bins":
            key = name.rsplit("_", 1)[0]
        else:
            key = name
        groups.setdefault(key, []).append(index)
    return list(groups.values())


def prepare_search_data(fe_pipeline, x_fit, y_fit):
    """Обучить предобработку на внутреннем поисковом train и закрепить hold-out."""
    # По одному объекту каждого типа здания гарантирует полный набор one-hot столбцов.
    anchors = x_fit.groupby(BUILDING_TYPE, sort=False).head(1)
    sample = x_fit.drop(index=anchors.index).sample(
        n=SEARCH_ROWS - len(anchors), random_state=RANDOM_STATE,
    )
    search_fit, search_valid = train_test_split(
        sample, test_size=SEARCH_VALID_ROWS, random_state=RANDOM_STATE,
    )
    search_fit = pd.concat([search_fit, anchors])
    preprocessor = clone(fe_pipeline[:-1])
    z_fit = preprocessor.fit_transform(search_fit)
    z_valid = preprocessor.transform(search_valid)
    names = np.asarray(preprocessor.get_feature_names_out())
    if not np.array_equal(names, fe_pipeline[:-1].get_feature_names_out()):
        raise ValueError("Схема признаков поиска отличается от FE v2")

    # Постоянный признак не может быть единственным входом CatBoost при первом шаге SFS.
    active = np.ptp(z_fit, axis=0) > 0
    matrix = np.concatenate([z_fit[:, active], z_valid[:, active]])
    targets = y_fit.loc[search_fit.index.append(search_valid.index)].to_numpy()
    fold = [(np.arange(len(search_fit)), np.arange(len(search_fit), len(matrix)))]
    return matrix, targets, names[active].tolist(), fold


def select_features(model, matrix, targets, names, fold, *, forward):
    """Выбрать набор групп с минимальной RMSE на фиксированном поисковом hold-out."""
    from mlxtend.feature_selection import SequentialFeatureSelector

    groups = feature_groups(names)
    selector = SequentialFeatureSelector(
        clone(model).set_params(iterations=SEARCH_ITERATIONS, thread_count=1),
        k_features=GROUP_RANGE,
        forward=forward,
        floating=False,
        scoring="neg_root_mean_squared_error",
        cv=fold,
        feature_groups=groups,
        n_jobs=THREADS,
    )
    started = perf_counter()
    selector.fit(matrix, targets)
    seconds = perf_counter() - started
    positions = set(selector.k_feature_idx_)
    return {
        "features": [names[index] for index in selector.k_feature_idx_],
        "group_count": sum(bool(positions.intersection(group)) for group in groups),
        "search_rmse": -float(selector.k_score_),
        "search_seconds": seconds,
        "trajectory": {
            int(count): {"rmse": -float(item["avg_score"]), "features": [names[i] for i in item["feature_idx"]]}
            for count, item in sorted(selector.subsets_.items())
        },
    }


def take_columns(matrix, *, source_names, positions):
    if matrix.shape[1] != len(source_names):
        raise ValueError("Число столбцов после FE изменилось")
    return matrix[:, list(positions)]


def selected_feature_names(transformer, input_features):
    schema = transformer.kw_args["source_names"]
    if tuple(input_features) != schema:
        raise ValueError("Порядок столбцов после FE изменился")
    return np.asarray(input_features)[list(transformer.kw_args["positions"])]


def make_selected_pipeline(fe_pipeline, features):
    """Обучить FE и CatBoost заново, применяя зафиксированный список признаков."""
    source_names = tuple(fe_pipeline[:-1].get_feature_names_out())
    positions = tuple(source_names.index(name) for name in features)
    return Pipeline([
        ("ratios", clone(fe_pipeline.named_steps["ratios"])),
        ("preprocessor", clone(fe_pipeline.named_steps["preprocessor"])),
        ("select", FunctionTransformer(take_columns, kw_args={"source_names": source_names, "positions": positions},
                                       feature_names_out=selected_feature_names)),
        ("model", clone(fe_pipeline.named_steps["model"]).set_params(thread_count=THREADS)),
    ])


def log_selection(env_file, searches, validation, test, winner, method, x_test, predictions, importance_path):
    """Сохранить сравнение и важность, зарегистрировать модель и проверить её загрузку."""
    import mlflow
    import mlflow.pyfunc
    import mlflow.sklearn
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    from mlflow_server.register_baseline import EXPERIMENT_NAME, MODEL_NAME, SOURCE_COMMIT, configure_s3

    bucket = configure_s3(env_file)
    uri = "http://127.0.0.1:5000"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None or not experiment.artifact_location.startswith(f"s3://{bucket}/real_estate_sprint2/"):
        raise ValueError("Эксперимент спринта 2 недоступен или использует другой бакет")
    reference = client.get_model_version(MODEL_NAME, "2")
    if reference.status != "READY" or reference.run_id != FE_RUN_ID:
        raise ValueError("Версия FE v2 в Registry отличается от проверенной модели")

    source = Path(__file__).resolve()
    fe_source = source.with_name("feature_engineering.py")
    recipe = sha256(source.read_bytes() + fe_source.read_bytes()).hexdigest()
    tags = {"stage": "feature_selection", "recipe_sha256": recipe, "source_commit": SOURCE_COMMIT,
            "fe_run_id": FE_RUN_ID}
    search_params = {
        "search_rows": SEARCH_ROWS, "search_valid_rows": SEARCH_VALID_ROWS,
        "search_iterations": SEARCH_ITERATIONS, "min_groups": GROUP_RANGE[0], "max_groups": GROUP_RANGE[1],
        "selection_metric": "rmse", "random_state": RANDOM_STATE,
    }

    def completed_run(variant, split):
        query = f"tags.recipe_sha256 = '{recipe}' AND tags.variant = '{variant}' AND tags.split = '{split}'"
        runs = client.search_runs([experiment.experiment_id], filter_string=query, max_results=10)
        return next((run.info.run_id for run in runs if run.info.status == "FINISHED"), None)

    validation_ids = {}
    for variant, search in searches.items():
        run_id = completed_run(variant, "validation")
        if run_id is None:
            with mlflow.start_run(
                experiment_id=experiment.experiment_id, run_name=VALIDATION_RUNS[variant],
                tags={**tags, "variant": variant, "split": "validation"},
            ) as run:
                mlflow.log_params(search_params)
                mlflow.log_metrics({f"validation_{key}": value for key, value in validation[variant].items()})
                mlflow.log_metrics({key: search[key] for key in ("search_rmse", "search_seconds", "group_count")})
                mlflow.log_dict(search, "selection/search.json")
                run_id = run.info.run_id
        validation_ids[variant] = run_id

    digest = prediction_digest(predictions)
    run_id = completed_run(method, "test")
    if run_id is None:
        packages = ("mlflow", "catboost", "scikit-learn", "numpy", "pandas", "scipy", "joblib", "cloudpickle")
        requirements = [f"{name}=={version(name)}" for name in packages]
        with TemporaryDirectory() as directory, mlflow.start_run(
            experiment_id=experiment.experiment_id, run_name=FINAL_RUN,
            tags={**tags, "variant": method, "split": "test", "prediction_sha256": digest},
        ) as run:
            code = Path(directory) / "model_improvement"
            code.mkdir()
            (code / "__init__.py").touch()
            for path in (source, fe_source):
                copy2(path, code / path.name)
                mlflow.log_artifact(str(path), artifact_path="source")
            mlflow.log_params({**search_params, "method": method, "test_rows": len(x_test),
                               "model_iterations": winner.named_steps["model"].get_param("iterations")})
            mlflow.log_metrics({f"test_{key}": value for key, value in test[method].items()})
            mlflow.log_dict({"validation": validation, "test": test}, "evaluation/comparison.json")
            mlflow.log_dict({"method": method, "features": winner[:-1].get_feature_names_out().tolist()},
                            "selection/selected_features.json")
            mlflow.log_artifact(str(importance_path), artifact_path="evaluation")
            extra = [f"{name}=={version(name)}" for name in ("mlxtend", "matplotlib")]
            mlflow.log_text("\n".join([*requirements, *extra]) + "\n", "source/selection_requirements.txt")
            mlflow.sklearn.log_model(
                winner, artifact_path="model", signature=infer_signature(x_test, predictions),
                code_paths=[str(code)], pip_requirements=requirements,
            )
            run_id = run.info.run_id

    run = client.get_run(run_id)
    if run.info.status != "FINISHED" or run.data.tags["prediction_sha256"] != digest:
        raise ValueError("Завершённый запуск расходится с предсказаниями ноутбука")
    registered = next((item for item in client.search_model_versions(f"name = '{MODEL_NAME}'") if item.run_id == run_id), None)
    if registered is None:
        registered = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME, await_registration_for=60)
    registered = client.get_model_version(MODEL_NAME, registered.version)
    if registered.status != "READY" or registered.run_id != run_id:
        raise RuntimeError("Версия после отбора недоступна в Registry")

    model_uri = f"models:/{MODEL_NAME}/{registered.version}"
    loaded = mlflow.pyfunc.load_model(model_uri)
    if loaded.metadata.signature.inputs.input_names() != list(x_test.columns):
        raise ValueError("Сигнатура загруженной модели отличается от FE v2")
    np.testing.assert_array_equal(loaded.predict(x_test), predictions)
    return {
        "experiment_id": experiment.experiment_id, "run_name": FINAL_RUN, "run_id": run_id,
        "model_uri": model_uri, "model_status": registered.status, "variant": method,
        "validation_run_ids": validation_ids, "prediction_sha256": digest, "verified_predictions": len(predictions),
    }
