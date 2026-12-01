# MECHDESIGN — análisis mecánico de ejes (v0.6)

Herramienta académica desarrollada en Python y Streamlit para diseñar ejes de transmisión, evaluar resistencia, fatiga y rigidez, representar geometrías escalonadas e importar archivos STEP simples con reconocimiento de tramos coaxiales.

## Inicio

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

**Para Streamlit Community Cloud:** repositorio `danieltimaran-design/MECHDESING`, rama `main`, archivo principal `app.py`, versión de Python **3.12**. El fichero `requirements.txt` incluye el motor CAD opcional CadQuery. Si falla la instalación en el alojamiento, sustituye temporalmente `requirements.txt` por el contenido de `requirements_basicos.txt`; entonces la lectura y reconocimiento STEP no estará disponible, aunque los demás módulos seguirán operando.

## Limitaciones

El cálculo es preliminar y supone ejes macizos circulares, cargas definidas por el usuario y apoyos idealizados. No sustituye una validación de seguridad ni análisis de concentraciones geométricas exactas, vibraciones o rodamientos. No subas información industrial confidencial a una instancia pública.

Se incluye `ejemplos/Eje_escalonado_con_chavetero.step` como archivo de ensayo.
