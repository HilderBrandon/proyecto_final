---
title: Proyecto Final
emoji: "🎮"
colorFrom: blue
colorTo: green
sdk: docker
app_file: app.py
pinned: false
---

# 🎮 Análisis de Ventas de Videojuegos con PySpark + GLM

Aplicación interactiva desplegada en **Hugging Face Spaces** que permite hacer preguntas en lenguaje natural sobre el dataset de ventas de videojuegos. El modelo de lenguaje **GLM-4** (Z.ai) genera código PySpark válido en tiempo real, lo ejecuta sobre un Spark DataFrame y muestra el resultado en una interfaz **Gradio**.

---

## 📦 Dataset

| Campo | Detalle |
|---|---|
| **Nombre** | Video Game Sales (`vgsales.csv`) |
| **Origen** | [github.com/KeithGalli/pandas](https://raw.githubusercontent.com/KeithGalli/pandas/master/data/vgsales.csv) |
| **Filas aprox.** | 16 500 videojuegos |
| **Período** | 1980 – 2020 |

### Columnas

| Columna | Tipo | Descripción |
|---|---|---|
| `Rank` | Integer | Posición global por ventas |
| `Name` | String | Título del videojuego |
| `Platform` | String | Consola / plataforma (PS2, Wii, X360, …) |
| `Year` | String | Año de lanzamiento |
| `Genre` | String | Género (Action, Sports, RPG, …) |
| `Publisher` | String | Empresa publicadora |
| `NA_Sales` | Float | Ventas en Norteamérica (millones de unidades) |
| `EU_Sales` | Float | Ventas en Europa (millones de unidades) |
| `JP_Sales` | Float | Ventas en Japón (millones de unidades) |
| `Other_Sales` | Float | Ventas en otras regiones (millones de unidades) |
| `Global_Sales` | Float | Ventas globales totales (millones de unidades) |

---

## 🏗️ Arquitectura

```
Usuario (pregunta en lenguaje natural)
        │
        ▼
   Gradio (gr.Blocks)
        │
        ▼
   GLM-4 API (Z.ai)  ──►  genera código PySpark
        │
        ▼
   exec() controlado  ──►  PySpark sobre vgsales.csv
        │
        ▼
   Pandas DataFrame  ──►  tabla en Gradio
```

---

## 💡 Preguntas de ejemplo

### 1. Top 5 publishers por ventas globales

**Pregunta:** *"Top 5 publishers por ventas globales"*

**Código generado por GLM-4:**
```python
from pyspark.sql import functions as F

resultado = (
    df.groupBy("Publisher")
      .agg(F.round(F.sum("Global_Sales"), 2).alias("Total_Global_Sales"))
      .orderBy(F.desc("Total_Global_Sales"))
      .limit(5)
)
```

**Resultado esperado:**

| Publisher | Total_Global_Sales |
|---|---|
| Nintendo | 1786.56 |
| Electronic Arts | 1110.32 |
| Activision | 727.46 |
| Sony Computer Entertainment | 607.50 |
| Ubisoft | 474.72 |

**Interpretación:** Nintendo domina ampliamente el mercado global con casi el doble de ventas que el segundo puesto (EA), lo que refleja el éxito sostenido de sus franquicias propias (Mario, Zelda, Pokémon) a lo largo de décadas.

---

### 2. Promedio de ventas en NA por género

**Pregunta:** *"Promedio de ventas en NA por género"*

**Código generado por GLM-4:**
```python
from pyspark.sql import functions as F

resultado = (
    df.groupBy("Genre")
      .agg(F.round(F.avg("NA_Sales"), 4).alias("Avg_NA_Sales"))
      .orderBy(F.desc("Avg_NA_Sales"))
)
```

**Resultado esperado (parcial):**

| Genre | Avg_NA_Sales |
|---|---|
| Platform | 0.2651 |
| Shooter | 0.2479 |
| Sports | 0.2186 |
| Action | 0.1924 |
| Racing | 0.1672 |

**Interpretación:** Los juegos de *Platform* y *Shooter* tienen el mayor promedio de ventas en Norteamérica por título. Esto coincide con la popularidad histórica de franquicias como Super Mario (Platform) y Call of Duty (Shooter) en el mercado norteamericano.

---

### 3. Plataforma con más ventas en Europa

**Pregunta:** *"¿Qué plataforma tiene más ventas en Europa?"*

**Código generado por GLM-4:**
```python
from pyspark.sql import functions as F

resultado = (
    df.groupBy("Platform")
      .agg(F.round(F.sum("EU_Sales"), 2).alias("Total_EU_Sales"))
      .orderBy(F.desc("Total_EU_Sales"))
      .limit(10)
)
```

**Resultado esperado (parcial):**

| Platform | Total_EU_Sales |
|---|---|
| PS2 | 339.29 |
| Wii | 263.35 |
| PS3 | 261.03 |
| DS | 150.12 |
| PS | 149.32 |

**Interpretación:** La PlayStation 2 es la plataforma con mayor volumen de ventas acumuladas en Europa, superando a Wii y PS3. Su larga vida útil y catálogo extenso la convierten en la consola dominante del continente europeo en términos históricos.

---

## 🔑 Gestión de claves de API

Las credenciales **nunca se hardcodean** en el código ni se incluyen en la imagen Docker.

### En desarrollo local

Crea un archivo `.env` en la raíz del proyecto (ya incluido en `.gitignore`):

```env
ZAI_API_KEY=tu_clave_de_z_ai_aqui
HUGGINGFACE_TOKEN=tu_token_de_huggingface_aqui
```

La aplicación las carga automáticamente con `python-dotenv`:

```python
from dotenv import load_dotenv
load_dotenv()
api_key = os.getenv("ZAI_API_KEY")
```

### En Hugging Face Spaces

Configura los **Secrets** desde la interfaz del Space:

1. Ve a tu Space → **Settings** → **Variables and secrets**
2. Añade un nuevo secret con nombre `ZAI_API_KEY` y el valor de tu clave
3. Hugging Face los inyecta automáticamente como variables de entorno en tiempo de ejecución

Opcionalmente puedes agregar `HF_MODEL_ID` para cambiar el modelo de Inference API.
Por defecto el proyecto usa `google/flan-t5-base` (modelo no gated).

> ⚠️ **Nunca subas el archivo `.env` al repositorio.** El `.gitignore` ya lo excluye.

---

## 🚀 Ejecución local

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Crear el archivo .env con tus claves
cp .env.example .env   # edita con tus valores reales

# 3. Ejecutar la aplicación
python app.py
```

La interfaz estará disponible en `http://localhost:7860`.

## 🐳 Despliegue con Docker

```bash
docker build -t vgsales-glm .
docker run -p 7860:7860 --env-file .env vgsales-glm
```

---

## 🛠️ Stack tecnológico

| Componente | Tecnología |
|---|---|
| Procesamiento de datos | Apache Spark (PySpark) |
| Modelo de lenguaje | GLM-4 vía Z.ai API |
| Interfaz de usuario | Gradio `gr.Blocks` |
| Contenedor | Docker (openjdk:11-jre-slim) |
| Despliegue | Hugging Face Spaces |
