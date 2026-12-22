import os
import re
import cv2
import easyocr
import numpy as np
import requests
import gradio as gr

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
MODELO_LLM = os.getenv("MODELO_LLM", "gemma4")
RUTA_CONOCIMIENTOS = os.getenv("RUTA_CONOCIMIENTOS", os.path.join("recursos", "conocimientos.txt"))


def cargar_fragmentos_conocimiento(ruta=RUTA_CONOCIMIENTOS):
    """Carga una base externa de conocimientos y la divide en fragmentos."""
    if not os.path.isfile(ruta):
        return []
    try:
        with open(ruta, "r", encoding="utf-8") as f:
            contenido = f.read().strip()
        if not contenido:
            return []
        return [frag.strip() for frag in re.split(r"\n\s*\n+", contenido) if frag.strip()]
    except Exception as e:
        print(f"AVISO: No se pudo leer la base de conocimientos ({ruta}): {e}", flush=True)
        return []


def buscar_fragmentos_relevantes(consulta, fragmentos, top_k=2):
    """Busca los fragmentos más relevantes según las palabras clave de la consulta."""
    if not consulta or not fragmentos:
        return []

    palabras_vacias = {
        "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del",
        "en", "y", "o", "a", "que", "es", "son", "con", "por", "para", "sobre",
        "como", "cual", "cuales", "que", "este", "esta", "esto", "me", "mi",
    }
    tokens_consulta = {
        w for w in re.findall(r"\w+", consulta.lower())
        if len(w) > 2 and w not in palabras_vacias
    }
    if not tokens_consulta:
        return []

    puntuados = []
    for frag in fragmentos:
        tokens_frag = set(re.findall(r"\w+", frag.lower()))
        coincidencias = len(tokens_consulta & tokens_frag)
        if coincidencias > 0:
            puntuados.append((coincidencias, frag))

    puntuados.sort(key=lambda x: x[0], reverse=True)
    return [frag for _, frag in puntuados[:top_k]]


FRAGMENTOS_RAG = cargar_fragmentos_conocimiento()


class AnalizadorOCR:
    def __init__(self, idiomas=["es", "en"]):
        print("Cargando modelo EasyOCR...", flush=True)
        self.reader = easyocr.Reader(idiomas)

    def analizar_imagen(self, imagen_rgb):
        if imagen_rgb is None or not isinstance(imagen_rgb, np.ndarray) or imagen_rgb.size == 0:
            raise ValueError("La imagen proporcionada no es válida.")
        if imagen_rgb.ndim not in (2, 3):
            raise ValueError("El formato o las dimensiones de la imagen no son válidos.")

        if imagen_rgb.ndim == 2:
            imagen_bgr = cv2.cvtColor(imagen_rgb, cv2.COLOR_GRAY2BGR)
        else:
            imagen_bgr = cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2BGR)

        resultados = self.reader.readtext(imagen_bgr)

        if not resultados:
            return imagen_rgb, "", "No se detectó ningún texto en la imagen."

        imagen_resultado = imagen_bgr.copy()
        texto_completo = []
        confianzas = []
        lineas_detalle = []

        for i, resultado in enumerate(resultados, start=1):
            puntos, texto, confianza = resultado[0], resultado[1], resultado[2]
            texto_completo.append(texto)
            confianzas.append(confianza)

            if confianza >= 0.80:
                estado = "ALTA"
                color_caja = (0, 255, 0)
            elif confianza >= 0.50:
                estado = "MEDIA"
                color_caja = (0, 205, 205)
            else:
                estado = "BAJA"
                color_caja = (0, 0, 255)

            lineas_detalle.append(
                f"[{i}] \"{texto}\" | Confianza: {confianza * 100:.2f}% ({estado})"
            )

            punto_sup_izq = tuple(map(int, puntos[0]))
            punto_inf_der = tuple(map(int, puntos[2]))
            cv2.rectangle(imagen_resultado, punto_sup_izq, punto_inf_der, color_caja, 2)

            etiqueta = f"{confianza * 100:.0f}%"
            cv2.putText(
                imagen_resultado,
                etiqueta,
                (punto_sup_izq[0], max(punto_sup_izq[1] - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color_caja,
                2,
            )

        confianza_media = (sum(confianzas) / len(confianzas)) * 100
        texto_final = " ".join(texto_completo)
        resumen = (
            f"Bloques detectados: {len(resultados)} | "
            f"Confianza media: {confianza_media:.2f}%\n"
            + "-" * 45 + "\n"
            + "\n".join(lineas_detalle)
        )

        imagen_resultado_rgb = cv2.cvtColor(imagen_resultado, cv2.COLOR_BGR2RGB)
        return imagen_resultado_rgb, texto_final, resumen


def consultar_gemma(pregunta, contexto_ocr, fragmentos_rag, historial):
    sistema_prompt = (
        "Eres un Tutor IA inteligente. Ayuda al usuario respondiendo de forma clara "
        "y concisa. Usa el contexto proporcionado (texto OCR y/o fragmentos de la base "
        "de conocimientos externa) como fuente principal para responder."
    )

    if contexto_ocr:
        sistema_prompt += (
            f"\n\n--- CONTEXTO EXTRAÍDO DE LA IMAGEN (OCR) ---\n"
            f"{contexto_ocr}\n--- FIN DEL CONTEXTO OCR ---"
        )

    if fragmentos_rag:
        bloque_rag = "\n\n".join(
            f"[Fragmento {i}] {frag}" for i, frag in enumerate(fragmentos_rag, start=1)
        )
        sistema_prompt += (
            f"\n\n--- FRAGMENTOS RECUPERADOS DE LA BASE DE CONOCIMIENTOS ---\n"
            f"{bloque_rag}\n--- FIN DE FRAGMENTOS ---"
        )

    mensajes = [{"role": "system", "content": sistema_prompt}]

    for turno in (historial or []):
        if isinstance(turno, dict):
            contenido = turno.get("content", "")
            if isinstance(contenido, list):
                contenido = " ".join(
                    bloque.get("text", "") for bloque in contenido if isinstance(bloque, dict)
                )
            mensajes.append({"role": turno["role"], "content": str(contenido)})

    mensajes.append({"role": "user", "content": pregunta})

    respuesta = None
    try:
        respuesta = requests.post(
            OLLAMA_URL,
            json={
                "model": MODELO_LLM,
                "messages": mensajes,
                "stream": False,
            },
            timeout=180,
        )
        respuesta.raise_for_status()
        datos = respuesta.json()
        contenido_respuesta = datos.get("message", {}).get("content", "")

        if not contenido_respuesta or not str(contenido_respuesta).strip():
            raise RuntimeError("El modelo devolvió una respuesta vacía.")

        return str(contenido_respuesta).strip()

    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            f"No se pudo conectar con Ollama en {OLLAMA_URL}. Verifica que el servidor esté encendido."
        )
    except requests.exceptions.Timeout:
        raise TimeoutError("El modelo tardó demasiado en responder (más de 180s).")
    except requests.exceptions.HTTPError:
        codigo = respuesta.status_code if respuesta is not None else "desconocido"
        detalle = respuesta.text if respuesta is not None else "sin detalle"
        raise RuntimeError(f"Error HTTP de Ollama ({codigo}): {detalle}")
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"Error inesperado al consultar el LLM: {str(e)}")


ocr = None


def obtener_ocr():
    global ocr
    if ocr is None:
        print("Cargando modelo EasyOCR por primera vez...", flush=True)
        ocr = AnalizadorOCR(idiomas=["es", "en"])
    return ocr


def procesar_interaccion(imagen, pregunta, historial, contexto_guardado):
    print("\n--- BOTÓN PULSADO ---", flush=True)
    print(f"Gradio version: {gr.__version__}", flush=True)
    print(f"Imagen: {'Sí' if imagen is not None else 'No'} | Pregunta: '{pregunta}'", flush=True)

    historial = historial or []

    if imagen is None and (not pregunta or not pregunta.strip()):
        print("AVISO: Campos vacíos", flush=True)
        gr.Warning("Debes subir una imagen, escribir una pregunta, o ambas cosas.")
        return None, contexto_guardado, "", "", historial, contexto_guardado, ""

    imagen_salida = None
    detalles_ocr = ""
    contexto_actual = contexto_guardado

    if imagen is not None:
        try:
            print("1. Ejecutando OCR...", flush=True)
            imagen_salida, texto_extraido, detalles_ocr = obtener_ocr().analizar_imagen(imagen)
            print(f"1. OCR terminado. Texto: {texto_extraido[:60]}...", flush=True)
            if texto_extraido:
                contexto_actual = texto_extraido
            else:
                gr.Warning("La imagen se procesó, pero no se detectó texto legible.")
        except Exception as e:
            mensaje_error = f"Error en OCR: {e}"
            print(mensaje_error, flush=True)
            raise gr.Error(mensaje_error)

    pregunta_limpia = pregunta.strip() if pregunta else ""
    if not pregunta_limpia and imagen is not None:
        pregunta_limpia = "Resume y explica el texto que acabas de extraer de la imagen."

    fragmentos_encontrados = buscar_fragmentos_relevantes(pregunta_limpia, FRAGMENTOS_RAG)
    texto_rag = (
        "\n\n".join(f"[{i}] {f}" for i, f in enumerate(fragmentos_encontrados, start=1))
        if fragmentos_encontrados
        else "No se encontraron fragmentos relevantes en la base de conocimientos externa."
    )

    if pregunta_limpia:
        try:
            print(f"2. Consultando a Ollama ({MODELO_LLM})...", flush=True)
            respuesta_ia = consultar_gemma(
                pregunta_limpia, contexto_actual, fragmentos_encontrados, historial
            )
            print(f"2. Respuesta recibida: {repr(respuesta_ia[:80])}", flush=True)
            historial = historial + [
                {"role": "user", "content": pregunta_limpia},
                {"role": "assistant", "content": respuesta_ia},
            ]
        except Exception as e:
            mensaje_error = f"Error en Ollama: {e}"
            print(mensaje_error, flush=True)
            raise gr.Error(mensaje_error)

    print("--- FIN DE INTERACCIÓN ---", flush=True)
    return imagen_salida, contexto_actual, detalles_ocr, texto_rag, historial, contexto_actual, ""


def limpiar_todo():
    return None, "", "", "", [], "", ""


with gr.Blocks(title="Tutor IA Web - OCR + Gemma 4") as demo:
    gr.Markdown("# Tutor IA Web con Visión Artificial (OCR + RAG + Gemma 4)")
    gr.Markdown(
        "Sube una imagen con texto (apuntes, documentos o capturas) para analizarla con **OpenCV y EasyOCR**, "
        "y haz preguntas al **Tutor IA (Gemma 4)** usando el texto extraído y la base de conocimientos externa."
    )

    estado_contexto_ocr = gr.State("")

    with gr.Row():
        with gr.Column(scale=1):
            entrada_imagen = gr.Image(
                label="1. Sube una imagen (opcional si ya hay contexto)",
                type="numpy",
            )
            entrada_texto = gr.Textbox(
                label="2. Escribe tu pregunta para el Tutor IA",
                placeholder="Ej: ¿Qué significa este texto? / ¿Qué es EasyOCR? / Hazme un resumen...",
                lines=2,
            )
            with gr.Row():
                btn_enviar = gr.Button("Analizar y Consultar IA", variant="primary")
                btn_limpiar = gr.Button("Limpiar conversación", variant="secondary")

            salida_imagen = gr.Image(label="Resultado visual OCR (Bounding Boxes)")

        with gr.Column(scale=1):
            chat_ia = gr.Chatbot(
                label="Respuesta del Tutor IA (con Memoria)",
                height=380,
            )
            salida_texto_ocr = gr.Textbox(
                label="Texto extraído (Contexto OCR activo)",
                lines=3,
                interactive=False,
            )
            salida_rag = gr.Textbox(
                label="Fragmentos recuperados (Base de conocimientos externa)",
                lines=3,
                interactive=False,
            )
            salida_detalles = gr.Textbox(
                label="Detalle técnico de detecciones y confianza",
                lines=4,
                interactive=False,
            )

    btn_enviar.click(
        fn=procesar_interaccion,
        inputs=[entrada_imagen, entrada_texto, chat_ia, estado_contexto_ocr],
        outputs=[
            salida_imagen,
            salida_texto_ocr,
            salida_detalles,
            salida_rag,
            chat_ia,
            estado_contexto_ocr,
            entrada_texto,
        ],
    )

    btn_limpiar.click(
        fn=limpiar_todo,
        outputs=[
            salida_imagen,
            salida_texto_ocr,
            salida_detalles,
            salida_rag,
            chat_ia,
            estado_contexto_ocr,
            entrada_texto,
        ],
    )

if __name__ == "__main__":
    puerto = int(os.environ.get("PORT", 7860))
    demo.launch(
        server_name="0.0.0.0",
        server_port=puerto,
        theme=gr.themes.Soft(),
    )