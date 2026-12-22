# Tutor IA Web - OCR + Gemma 4

Aplicación web construida con **Gradio**, **OpenCV**, **EasyOCR** y **Ollama (Gemma 4)** que permite subir imágenes con texto (apuntes, documentos o capturas), detectar y extraer su contenido visualmente con cajas de confianza y hacer preguntas a un Tutor IA local utilizando ese texto como contexto.

## Instalación y ejecución

Asegúrate de tener **Python** y **[Ollama](https://ollama.com/)** instalados y en ejecución. Después, ejecuta estos comandos en orden desde la carpeta del proyecto:

```bash
# 1. Instalar las dependencias de Python
pip install -r requirements.txt

# 2. Descargar el modelo en Ollama
ollama pull gemma4

# 3. Ejecutar la aplicación
python AeV4_DebuggerIA_CarlosAlcañizAlabau.py
