# Base image con Java 17 (requerido por PySpark 3.5+) + Ubuntu 22.04 (Jammy = Python 3.10)
FROM eclipse-temurin:17-jre-jammy

# Evita prompts interactivos de apt
ENV DEBIAN_FRONTEND=noninteractive

# Instala Python 3.10, pip y dependencias del sistema
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-dev \
        wget \
        curl \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Actualiza pip para evitar errores de resolución de dependencias
RUN pip3 install --upgrade pip

# Variables de entorno para PySpark
ENV JAVA_HOME=/opt/java/openjdk
ENV PYSPARK_PYTHON=python3
ENV PYSPARK_DRIVER_PYTHON=python3

# Puerto que usa Gradio (obligatorio en Hugging Face Spaces)
EXPOSE 7860

# Directorio de trabajo
WORKDIR /app

# Copia primero solo requirements.txt para aprovechar la caché de capas
COPY requirements.txt .

# Instala dependencias Python
RUN pip3 install --no-cache-dir -r requirements.txt

# Copia el resto del proyecto
COPY . .

# Hugging Face Spaces inyecta las variables de entorno (Secrets);
# no se incluye el .env para no exponer credenciales en la imagen.
CMD ["python3", "app.py"]
