def predict_record(model_result, record):
    if not model_result:
        count = record.get("occupancy_count_if_available")
        if count is not None:
            if count <= 0:
                return "Empty", 1.0
            if count == 1:
                return "Low", 1.0
            if count <= 3:
                return "Medium", 1.0
            return "High", 1.0
        return "Empty", 0.0
    names = model_result["feature_names"]
    X = [[record.get(name, 0) or 0 for name in names]]
    pipeline = model_result["pipeline"]
    prediction = pipeline.predict(X)[0]
    probabilities = pipeline.predict_proba(X)[0]
    confidence = float(max(probabilities))
    return str(prediction), confidence
