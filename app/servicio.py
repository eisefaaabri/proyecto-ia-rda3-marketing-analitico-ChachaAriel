"""Lógica de la aplicación: carga de los artefactos exportados, validación de la entrada e inferencia dual.

No depende de Streamlit, para que la interfaz (app.py) solo se ocupe de mostrar resultados.
"""
from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # oculta los mensajes informativos de TensorFlow

import joblib
import keras
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf

tf.get_logger().setLevel("ERROR")
log = logging.getLogger(__name__)

RUTA_MODELOS = Path(__file__).resolve().parent.parent / "models"
ARCHIVOS = {
    "red": "modelo_red.keras",
    "tradicional": "modelo_tradicional.pkl",
    "preprocesador": "preprocesador.pkl",
    "label_encoder": "label_encoder.pkl",
    "metricas": "metricas.json",
}
CLAVES_METRICAS = {"meta", "modelos", "esquema_entrada", "perfiles_ejemplo"}
NOMBRES_METRICAS = {"accuracy": "Accuracy", "precision_macro": "Precision (macro)",
                    "recall_macro": "Recall (macro)", "f1_macro": "F1 (macro)"}


class ErrorModelo(Exception):
    """Algún artefacto falta, está dañado o no es coherente con los demás."""


class EntradaInvalida(ValueError):
    """El registro ingresado no cumple el contrato de entrada de los modelos."""


@dataclass(frozen=True)
class Artefactos:
    red: keras.Model
    tradicional: object          # Pipeline de scikit-learn (preprocesador + LogisticRegression)
    preprocesador: object        # ColumnTransformer ajustado, para preparar la entrada de la red
    label_encoder: object
    metricas: dict

    @property
    def esquema(self) -> dict:
        return self.metricas["esquema_entrada"]

    @property
    def clases(self) -> list[str]:
        return self.metricas["meta"]["clases"]


@dataclass(frozen=True)
class Prediccion:
    clase_tradicional: str
    clase_red: str
    prob_red: float                       # probabilidad de la clase elegida por la red (np.max)
    probs_red: dict[str, float]           # distribución Softmax completa
    coinciden: bool


def cargar_artefactos(ruta: Path = RUTA_MODELOS) -> Artefactos:
    faltan = [nombre for nombre in ARCHIVOS.values() if not (ruta / nombre).exists()]
    if faltan:
        raise ErrorModelo(f"Faltan archivos en models/: {', '.join(faltan)}. "
                          "Ejecuta el notebook completo para generarlos.")
    try:
        red = keras.models.load_model(ruta / ARCHIVOS["red"])
        tradicional = joblib.load(ruta / ARCHIVOS["tradicional"])
        preprocesador = joblib.load(ruta / ARCHIVOS["preprocesador"])
        label_encoder = joblib.load(ruta / ARCHIVOS["label_encoder"])
        with open(ruta / ARCHIVOS["metricas"], encoding="utf-8") as f:
            metricas = json.load(f)
    except Exception as exc:  # archivo dañado o generado con otras versiones de las librerías
        log.exception("No se pudieron cargar los artefactos")
        raise ErrorModelo("Los modelos no se pudieron leer. Vuelve a generarlos ejecutando el notebook "
                          "con las versiones de requirements.txt.") from exc

    if not isinstance(metricas, dict) or not CLAVES_METRICAS <= metricas.keys():
        raise ErrorModelo("metricas.json no tiene la estructura esperada. Vuelve a ejecutar el notebook.")
    if list(label_encoder.classes_) != metricas["meta"]["clases"]:
        raise ErrorModelo("Las clases del LabelEncoder no coinciden con las de metricas.json.")
    if red.input_shape[-1] != metricas["meta"]["n_features_codificadas"]:
        raise ErrorModelo("La red espera un número de entradas distinto al del preprocesador exportado.")

    return Artefactos(red=red, tradicional=tradicional, preprocesador=preprocesador,
                      label_encoder=label_encoder, metricas=metricas)


def aviso_version(art: Artefactos) -> str | None:
    """Mensaje si las librerías instaladas no son las mismas con que se exportaron los modelos."""
    exportadas = art.metricas["meta"].get("versiones", {})
    instaladas = {"scikit_learn": sklearn.__version__, "tensorflow": tf.__version__, "keras": keras.__version__}
    distintas = [f"{lib} {exportadas[lib]} (instalada {version})"
                 for lib, version in instaladas.items() if exportadas.get(lib) not in (None, version)]
    if distintas:
        return ("Los modelos se exportaron con otras versiones: " + "; ".join(distintas) +
                ". Instala las de requirements.txt para evitar diferencias en las predicciones.")
    return None


def validar_registro(valores: dict, art: Artefactos) -> pd.DataFrame:
    """Devuelve el registro como DataFrame con las 18 columnas en el orden del entrenamiento."""
    esquema = art.esquema
    fila = {}
    for variable in esquema["features"]:
        if variable not in valores:
            raise EntradaInvalida(f"Falta el valor de «{variable}».")
        valor = valores[variable]

        if variable in esquema["rangos_numericos"]:
            rango = esquema["rangos_numericos"][variable]
            try:
                numero = float(valor)
            except (TypeError, ValueError):
                raise EntradaInvalida(f"«{variable}» debe ser un número.") from None
            if not math.isfinite(numero):
                raise EntradaInvalida(f"«{variable}» debe ser un número.")
            if not rango["min"] <= numero <= rango["max"]:
                raise EntradaInvalida(f"«{variable}» debe estar entre {rango['min']:g} y {rango['max']:g}, "
                                      "que son los límites de los datos de entrenamiento.")
            if rango["entero"] and not numero.is_integer():
                raise EntradaInvalida(f"«{variable}» debe ser un número entero.")
            fila[variable] = int(numero) if rango["entero"] else numero
        else:
            if valor not in esquema["categorias"][variable]:
                raise EntradaInvalida(f"«{valor}» no es una opción válida para «{variable}».")
            fila[variable] = valor

    return pd.DataFrame([fila], columns=esquema["features"])


def predecir(valores: dict, art: Artefactos) -> Prediccion:
    fila = validar_registro(valores, art)

    clase_tradicional = str(art.tradicional.predict(fila)[0])        # el pipeline aplica su propio preprocesamiento

    entrada_red = art.preprocesador.transform(fila)                   # (1, 48), igual que en el entrenamiento
    probs = art.red.predict(entrada_red, verbose=0)[0]                # 3 probabilidades Softmax
    indice = int(np.argmax(probs))
    clase_red = str(art.label_encoder.inverse_transform([indice])[0])

    return Prediccion(clase_tradicional=clase_tradicional, clase_red=clase_red,
                      prob_red=float(np.max(probs)),
                      probs_red={str(c): float(p) for c, p in zip(art.label_encoder.classes_, probs)},
                      coinciden=clase_tradicional == clase_red)


def tabla_metricas(art: Artefactos) -> pd.DataFrame:
    """Métricas de prueba (X_test) leídas de metricas.json, una fila por modelo."""
    modelos = art.metricas["modelos"]
    filas = {
        modelos["tradicional"]["nombre"]: modelos["tradicional"],
        modelos["red_neuronal"]["nombre"]: modelos["red_neuronal"],
    }
    if "referencia_clase_mayoritaria" in art.metricas:
        filas["Responder siempre «Yes» (referencia)"] = art.metricas["referencia_clase_mayoritaria"]
    tabla = pd.DataFrame({nombre: {etiqueta: datos[clave] for clave, etiqueta in NOMBRES_METRICAS.items()}
                          for nombre, datos in filas.items()}).T
    tabla.index.name = "Modelo"
    return tabla.reset_index()


def matriz_confusion(art: Artefactos, modelo: str) -> pd.DataFrame:
    """Matriz de confusión en formato largo (real, predicha, casos) para graficarla."""
    matriz = art.metricas["modelos"][modelo]["matriz_confusion"]
    return pd.DataFrame([{"real": real, "predicha": pred, "casos": int(matriz[i][j])}
                         for i, real in enumerate(art.clases) for j, pred in enumerate(art.clases)])
