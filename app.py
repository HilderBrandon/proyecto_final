import os
import re
import tempfile

import gradio as gr
import pandas as pd
import requests
from dotenv import load_dotenv
from pyspark.sql import SparkSession

load_dotenv()

# ── Spark + Dataset ───────────────────────────────────────────────────────────
spark = (
    SparkSession.builder
    .appName("VGSales_GLM")
    .master("local[*]")
    .config("spark.ui.showConsoleProgress", "false")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

CSV_URL = "https://raw.githubusercontent.com/plotly/datasets/master/gapminderDataFiveYear.csv"

# spark.read.csv no admite URLs HTTP directamente -> descargamos primero
_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
with requests.get(CSV_URL, timeout=30) as response:
    response.raise_for_status()
    with open(_tmp.name, "wb") as out_file:
        out_file.write(response.content)
df = spark.read.csv(_tmp.name, inferSchema=True, header=True)

# ── Hugging Face Inference API ────────────────────────────────────────────────
# Default a modelo no gated para evitar bloqueos de permisos en cuentas nuevas.
HF_MODEL_ID = os.getenv("HF_MODEL_ID", "google/flan-t5-base")
HF_API_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL_ID}"

SYSTEM_PROMPT = (
    "Eres un experto en PySpark. El DataFrame global se llama 'df' y ya existe "
    "junto con la SparkSession 'spark'. No debes crearlos ni importarlos.\n\n"
    "Esquema de columnas del DataFrame:\n"
    "  - country, continent, year (string/integer)\n"
    "  - lifeExp, pop, gdpPercap (float)\n\n"
    "REGLAS ESTRICTAS:\n"
    "1. Genera ÚNICAMENTE código PySpark válido, sin explicaciones ni texto adicional.\n"
    "2. No incluyas bloques markdown (``` o ```python).\n"
    "3. El resultado final DEBE asignarse a una variable llamada 'resultado'.\n"
    "4. 'resultado' puede ser un Spark DataFrame, un Pandas DataFrame o un escalar.\n"
    "5. No importes SparkSession ni crees sesiones nuevas.\n"
    "6. Puedes usar 'from pyspark.sql import functions as F' si lo necesitas.\n"
)


def generar_codigo_glm(pregunta: str) -> str:
    hf_token = os.getenv("HUGGINGFACE_TOKEN")
    if not hf_token:
        return "# ERROR: Variable de entorno HUGGINGFACE_TOKEN no encontrada."

    headers = {"Authorization": f"Bearer {hf_token}"}
    full_prompt = f"{SYSTEM_PROMPT}\n\nUsuario: {pregunta}\n\nAsistente:"

    payload = {"inputs": full_prompt, "parameters": {"max_new_tokens": 500}}

    try:
        resp = requests.post(HF_API_URL, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        
        if isinstance(data, list) and len(data) > 0:
            codigo = data[0].get("generated_text", "").strip()
            # Extrae solo la parte del código (después de "Asistente:")
            if "Asistente:" in codigo:
                codigo = codigo.split("Asistente:")[-1].strip()
        else:
            return "# ERROR: Respuesta inesperada de Hugging Face."
        
        # Limpia bloques markdown por si el modelo los incluye
        codigo = re.sub(r"^```(?:python)?\n?", "", codigo, flags=re.MULTILINE)
        codigo = re.sub(r"\n?```$", "",           codigo, flags=re.MULTILINE)
        return codigo.strip()
    except requests.exceptions.Timeout:
        return "# ERROR: Tiempo de espera agotado al contactar Hugging Face."
    except requests.exceptions.HTTPError as exc:
        return (
            f"# ERROR HTTP {exc.response.status_code}: {exc} | "
            f"modelo={HF_MODEL_ID}"
        )
    except Exception as exc:
        return f"# ERROR inesperado al llamar a la API: {exc}"


# ── Ejecución segura ──────────────────────────────────────────────────────────
def ejecutar_codigo(codigo_str: str):
    """
    Ejecuta el código PySpark en un entorno controlado.
    Devuelve (pandas_df | None, mensaje_error | None).
    """
    if codigo_str.strip().startswith("# ERROR"):
        return None, codigo_str

    entorno = {
        "__builtins__": __builtins__,
        "spark": spark,
        "df": df,
        "pd": pd,
    }

    try:
        exec(codigo_str, entorno)  # noqa: S102
    except Exception as exc:
        return None, f"Error al ejecutar el código generado:\n{type(exc).__name__}: {exc}"

    resultado = entorno.get("resultado")

    if resultado is None:
        return None, "El código se ejecutó pero no asignó nada a la variable 'resultado'."

    # Spark DataFrame → Pandas
    try:
        from pyspark.sql import DataFrame as SparkDF  # noqa: PLC0415
        if isinstance(resultado, SparkDF):
            return resultado.limit(200).toPandas(), None
    except Exception as exc:
        return None, f"Error al convertir Spark DataFrame a Pandas: {exc}"

    # Pandas DataFrame
    if isinstance(resultado, pd.DataFrame):
        return resultado.head(200), None

    # Escalar
    return None, str(resultado)


# ── Pipeline completo ─────────────────────────────────────────────────────────
def analizar(pregunta: str):
    if not pregunta.strip():
        return "", None, "⚠️ Por favor, escribe una pregunta."

    codigo   = generar_codigo_glm(pregunta)
    df_res, mensaje = ejecutar_codigo(codigo)

    if df_res is not None:
        return codigo, df_res, ""
    return codigo, None, mensaje or ""


# ── Interfaz Gradio ───────────────────────────────────────────────────────────
EJEMPLOS = [
    ["Top 5 publishers por ventas globales"],
    ["Promedio de ventas en NA por género"],
    ["Cantidad de juegos lanzados por año"],
    ["¿Qué plataforma tiene más ventas en Europa?"],
    ["Los 10 videojuegos más vendidos a nivel global"],
    ["Distribución de géneros: cuántos juegos hay por género"],
]

with gr.Blocks(title="VGSales + GLM Analyzer", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 🎮 Análisis de Videojuegos con PySpark + GLM\n"
        "Escribe una pregunta en lenguaje natural sobre el dataset de ventas de videojuegos "
        "y el modelo GLM generará el código PySpark para responderla."
    )

    with gr.Row():
        with gr.Column(scale=4):
            pregunta_input = gr.Textbox(
                label="Pregunta",
                placeholder="Ej: Top 5 publishers por ventas globales",
                lines=2,
            )
        with gr.Column(scale=1, min_width=120):
            btn_analizar = gr.Button("Analizar", variant="primary", size="lg")

    codigo_output = gr.Code(
        label="Código PySpark generado por GLM",
        language="python",
        interactive=False,
    )

    tabla_output = gr.DataFrame(
        label="Resultado",
        wrap=True,
    )

    mensaje_output = gr.Textbox(
        label="Mensajes / Errores",
        interactive=False,
        lines=2,
    )

    gr.Examples(
        examples=EJEMPLOS,
        inputs=pregunta_input,
        label="Preguntas de ejemplo (haz clic para cargar)",
    )

    btn_analizar.click(
        fn=analizar,
        inputs=pregunta_input,
        outputs=[codigo_output, tabla_output, mensaje_output],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
