import pandas as pd

from core.model_training import model_supports_features


def predict_record(model_result, record):
    if not model_result:
        return None, None
    if not model_supports_features(model_result) or not set(
        model_result["feature_names"]
    ).issubset(record):
        raise ValueError("The trained model does not support this CSI feature schema.")
    names = model_result["feature_names"]
    X = pd.DataFrame([[record.get(name) for name in names]], columns=names)
    pipeline = model_result["pipeline"]
    prediction = pipeline.predict(X)[0]
    classifier = pipeline.named_steps["classifier"]
    if hasattr(classifier, "predict_proba"):
        probabilities = pipeline.predict_proba(X)[0]
        confidence = float(max(probabilities))
    else:
        confidence = None
    return str(prediction), confidence
