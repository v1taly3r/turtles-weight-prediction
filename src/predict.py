import pandas as pd
import joblib
import os

def predict_turtle_weight(shell_length, shell_width, head_length, head_width, circle_count, avg_flipper_length, avg_flipper_width, shell_crack_filled,
scaler=None, model=None):
    """
    Предсказывает массу зелёной морской черепахи (Chelonia mydas) в кг.

    Модель: Ridge (alpha=1.0) с нормализацией MinMaxScaler.

    Параметры:
        shell_length, shell_width - габариты панциря, мм
        head_length, head_width - габариты головы, мм
        circle_count - количество колец роста
        avg_flipper_length, avg_flipper_width - средние габариты ласт, мм
        shell_crack_filled - степень повреждения (0-5)
        scaler - обученный MinMaxScaler (загрузится автоматически)
        model - обученная Ridge-модель (загрузится автоматически)

    Возвращает:
        float - предсказанная масса, кг
        """

    if scaler is None or model is None:
        model_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
        if scaler is None:
            scaler = joblib.load(os.path.join(model_dir, 'scaler.pkl'))
        if model is None:
            model = joblib.load(os.path.join(model_dir, 'ridge_model.pkl'))

    X_new = pd.DataFrame([[shell_length, shell_width, head_length, head_width, circle_count, avg_flipper_length, avg_flipper_width, shell_crack_filled]],
        columns=['shell_length', 'shell_width', 'head_length', 'head_width', 'circle_count', 'avg_flipper_length', 'avg_flipper_width', 'shell_crack_filled'])

    X_scaled = (X_new - scaler.data_min_) / (scaler.data_max_ - scaler.data_min_)
    return model.predict(X_scaled)[0]
