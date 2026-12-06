# Proyecto 3 · Redes Neuronales vs. Modelo Tradicional y Aplicación Web

**Inteligencia Artificial · Ingeniería en Sistemas de Información (PUCE)**  
Autor: Ariel Chacha · Docente: Dr. Henry N. Roa  
Repositorio: [github.com/eisefaaabri/proyecto-ia-rda3-marketing-analitico-ChachaAriel](https://github.com/eisefaaabri/proyecto-ia-rda3-marketing-analitico-ChachaAriel)

Predice si un fan reservará GTA VI antes del lanzamiento (`preorder_intent`: *Yes*, *Maybe* o *No*) y compara dos modelos sobre el mismo conjunto de prueba:

- **Modelo tradicional:** la Regresión Logística multinomial con `class_weight='balanced'` del Proyecto 1, con dos fallos corregidos (orden de las etiquetas en el reporte y matriz dispersa del `OneHotEncoder`).
- **Red neuronal en Keras:** `48 → Dense(32, ReLU) → Dropout(0.3) → Dense(3, Softmax)`, entrenada 10 épocas con pesos de clase balanceados.

Se reutilizan el dataset `gta6_fan_expectations_2026.csv`, la limpieza (5 821 filas) y la división `train_test_split(test_size=0.2, random_state=42, stratify=y)` del Proyecto 1.

## Estructura

```text
proyecto-ia-rda3-marketing-analitico-ChachaAriel/
├── .streamlit/config.toml     # Tema de la aplicación
├── app/
│   ├── app.py                 # Interfaz Streamlit
│   └── servicio.py            # Carga de modelos, validación de la entrada e inferencia dual
├── data/gta6_fan_expectations_2026.csv
├── models/
│   ├── modelo_red.keras       # Red neuronal final
│   ├── modelo_tradicional.pkl # Pipeline de la Regresión Logística
│   ├── preprocesador.pkl      # ColumnTransformer que prepara la entrada de la red
│   ├── label_encoder.pkl      # 0 = Maybe, 1 = No, 2 = Yes
│   └── metricas.json          # Métricas de prueba, esquema del formulario y perfiles de ejemplo
├── notebooks/Proyecto3_RedNeuronal_vs_Tradicional.ipynb
└── requirements.txt
```

## Instalación (Windows, PowerShell, Python 3.12)

```powershell
git clone https://github.com/eisefaaabri/proyecto-ia-rda3-marketing-analitico-ChachaAriel.git
cd proyecto-ia-rda3-marketing-analitico-ChachaAriel
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Si PowerShell no permite activar el entorno, ejecuta antes `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`.

## Ejecutar la aplicación

Desde la carpeta del repositorio, con el entorno activado:

```powershell
python -m streamlit run app/app.py
```

Se abre en `http://localhost:8501`. La primera carga tarda unos segundos mientras se inicia TensorFlow. Los modelos ya están en `models/`; no hace falta ejecutar el notebook antes.

## Reproducir el notebook

```powershell
python -m jupyter notebook notebooks/Proyecto3_RedNeuronal_vs_Tradicional.ipynb
```

Con "Ejecutar todo" (alrededor de 1 minuto en CPU) se repite el entrenamiento con semilla fija (`SEED = 42`) y se vuelven a generar los cinco archivos de `models/`.

## Resultados en el conjunto de prueba (1 165 respuestas)

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro |
|---|---:|---:|---:|---:|
| Regresión Logística | 0.5313 | 0.4375 | 0.4438 | 0.4341 |
| Red neuronal | 0.5502 | 0.4441 | 0.4527 | 0.4377 |

La red queda por encima en las cuatro métricas, pero por muy poco: con 10 semillas distintas su F1 macro medio es 0.4316 ± 0.0117 y supera a la Regresión Logística en 6 de 10. En este problema los dos modelos rinden prácticamente igual; la red detecta mejor a los indecisos y la Regresión Logística a quienes no reservarían. El análisis completo está en las secciones 6 y 6.1 del notebook.
