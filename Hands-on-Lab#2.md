# Hands-on-Lab#2: Regresión Logística con Iris Species

## Prompt

Implementa un modelo de Regresión Logística para clasificar flores en tres especies: Setosa, Versicolor y Virginica, empleando el dataset Iris disponible en [Kaggle](https://www.kaggle.com/datasets/uciml/iris/data) o en [Hugging Face](https://huggingface.co/datasets/scikit-learn/iris). Utiliza como variables independientes la longitud y el ancho del sépalo (`SepalLengthCm`, `SepalWidthCm`) y la longitud y el ancho del pétalo (`PetalLengthCm`, `PetalWidthCm`), y como variable objetivo la especie de la flor (`Species`). Realiza la división y el escalamiento de los datos, el entrenamiento del modelo y la evaluación de su desempeño mediante Accuracy, Precision, Recall y F1-score.

Finalmente, desarrolla el Statement propuesto en el laboratorio.

---

## 1. Importar librerías

Primero importamos las librerías necesarias para trabajar con datos, dividir el dataset, escalar variables, entrenar el modelo y evaluar resultados.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import log_loss

```

---

## 2. Cargar el dataset

Cargamos el archivo CSV del dataset Iris desde Kaggle. https://www.kaggle.com/datasets/uciml/iris/data

```python
data = pd.read_csv("path.csv")
```

O desde Colab con Hugging Face. https://huggingface.co/datasets/scikit-learn/iris
```python

from datasets import load_dataset

dataset = load_dataset("scikit-learn/iris")
data = dataset["train"].to_pandas()

data.head()
```

---

## 3. Seleccionar variables

Seleccionamos las variables de entrada `X` y la variable objetivo `y`.

En este dataset:

* `X`: medidas de la flor
* `y`: especie de la flor

```python
X = data[["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]]
y = data["Species"]
```

---

## 4. Dividir datos en entrenamiento y prueba

Dividimos el dataset en datos de entrenamiento y datos de prueba.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

---

## 5. Escalar las variables

Escalamos las variables para que el modelo trabaje con valores en una escala similar.

```python
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

---

## 6. Crear y entrenar el modelo

Creamos el modelo de regresión logística y lo entrenamos con los datos de entrenamiento.

```python
model = LogisticRegression(
    max_iter=1000,       # Número máximo de iteraciones. Puede reducirse y analizar las métricas.
    solver="lbfgs",      # Algoritmo de optimización. Puede ser el descenso de gradiente sag
    tol=0.0001,          # Tolerancia de convergencia
    C=1.0,                # Inverso de la intensidad de regularización
    fit_intercept=True,  # Permite aprender el sesgo (bias)
    class_weight=None    # Todas las clases tienen el mismo peso
)

model.fit(X_train_scaled, y_train);  # Entrenamiento del modelo
```
Puedes comprobar cuántas iteraciones realizó realmente:
```python

print(model.n_iter_)
```










---

## 7. Realizar predicciones

Usamos el modelo entrenado para predecir las especies en los datos de prueba.

```python
y_pred = model.predict(X_test_scaled)
```

---

## 8. Evaluar el modelo

Evaluamos el desempeño del modelo mediante Accuracy, Precision, Recall, F1-score y Log Loss. Las primeras cuatro métricas evalúan las clases predichas, mientras que Log Loss evalúa las probabilidades asignadas a las clases reales.

```python
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="macro")
recall = recall_score(y_test, y_pred, average="macro")
f1 = f1_score(y_test, y_pred, average="macro")
y_prob = model.predict_proba(X_test_scaled)
loss = log_loss(y_test, y_prob)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)
print("Log Loss:", loss)
```

---

## 9. Predecir una nueva flor

Creamos un nuevo ejemplo con las medidas de una flor y usamos el modelo para predecir su especie.

```python
new_flower = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
)

new_flower_scaled = scaler.transform(new_flower)

prediction = model.predict(new_flower_scaled)

print("Especie predicha:", prediction[0])
```

---

## Resultado esperado

El modelo debe clasificar las flores Iris en una de las siguientes especies:

* `Iris-setosa`
* `Iris-versicolor`
* `Iris-virginica`

Como el dataset Iris tiene clases bastante diferenciadas, se espera que el modelo obtenga buenos resultados en Accuracy, Precision, Recall y F1-score.


## **Statement**

1\. A partir de los resultados obtenidos en el laboratorio de clasificación de flores Iris, ¿qué métrica de desempeño consideras más idónea para evaluar el modelo y por qué? Justifica tu respuesta considerando las características del dataset y el objetivo de la clasificación.

2\. Utilizando el dataset [Heart Disease UCI](https://huggingface.co/datasets/Nil11/heart-disease-dataset), disponible en Hugging Face, desarrolla un modelo de Regresión Logística para predecir la presencia o ausencia de enfermedades cardíacas, considerando características como la edad (`age`), el colesterol (`chol`), la presión arterial en reposo (`trestbps`) y la frecuencia cardíaca máxima (`thalach`). Transforma la variable objetivo `num` en una clasificación binaria (0: ausencia de enfermedad; 1: presencia de enfermedad, agrupando los valores del 1 al 4). Esta implementación deberá comprender la preparación de los datos, el entrenamiento y la evaluación del modelo mediante Accuracy, Precision, Recall, F1-score, ROC-AUC y Cross-Entropy. Finalmente, identifica la métrica de desempeño más adecuada para este problema y justifica tu elección.

Entrega un notebook (`.ipynb`) que incluya la implementación, los resultados, las visualizaciones y las conclusiones de todo el laboratorio.

