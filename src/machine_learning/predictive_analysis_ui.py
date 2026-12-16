# Adapted from Code Institute Churnometer walkthrough

def predict_sale_price(X_live, price_features, pipeline):
    # Put the live data's columns in the same order the pipeline was trained on,
    # so each value reaches the right feature (prevents a silent wrong prediction)
    X_live_price = X_live.filter(price_features)
    price_prediction = pipeline.predict(X_live_price)
    return price_prediction

ok