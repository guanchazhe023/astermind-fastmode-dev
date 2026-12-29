"""Reuse dev's structural builders across serial replay batches."""

from time import perf_counter


def prepared_price(price):
    """One owner per version-checked worker with a fixed model and deployment."""
    from src.kernel.prediction_cache import PredictionPreparation, prediction_cache_scope

    owner = PredictionPreparation()

    def predict(rows, seq):
        start = perf_counter()
        # Burst callers still enter once per batch. Only dev's structural
        # builders survive this scope, never its plan prices or bindings.
        with prediction_cache_scope(preparation=owner):
            result = price(rows, seq)
        result["inside"] = perf_counter() - start
        return result

    return predict
