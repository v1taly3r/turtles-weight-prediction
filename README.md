# Прогнозирование массы морских черепах (Chelonia mydas)

Проект для центра реабилитации "Тортилла": модель машинного обучения, предсказывающая массу зелёных морских черепах
по морфометрическим данным, измеренным системой компьютерного зрения TurtleCV.

## Задача

Бесконтактное определение массы черепах по габаритам. Цель - исключить стрессовую процедуру взвешивания.

## Результаты
| Метрика | Значение | Цель |
| MAE | 3.91 кг | <= 5 кг |
| R^2 | 0.9779 | >= 0.97 |
| MAPE | 4.29% | - |

**Модель:** Ridge (alpha=1.0) с нормализацией MinMaxScaler.

## Структура

turtles-weight-prediction/
|---data/turtles.csv
|---notebooks/turtles_weight.ipynb
|---src/predict.py
|---models/
|---requirements.txt
|___README.md

## Использование

from src.predict import predict_turtle_weight

weight = predict_turtle_weight(
	shell_length=1050,
	shell_width=950,
	head_length=170,
	head_width=185,
	circle_count=80,
	avg_flipper_length=550,
	avg_flipper_width=500,
	shell_crack_filled=0
)
print(f'Масса: {weight:.1f} кг')

## Признаки

shell_length, shell_width - габариты панциря, мм
head_length, head_width - габариты головы, мм
circle_count - кольца роста, шт
avg_flipper_length, avg_flipper_width - средние габариты ласт, мм
shell_crack_filled - степень повреждения панциря (0-5)

