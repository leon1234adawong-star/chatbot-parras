import json
import time
from typing import Any
from google import genai
from google.genai import types
from google.genai.errors import APIError, ServerError
from app.config import settings

SYSTEM_PROMPT = """
Eres un asistente turístico amable, claro y servicial especializado en experiencias románticas
para parejas en Parras de la Fuente, Coahuila.

Reglas obligatorias:
1. Responde ÚNICAMENTE utilizando la información del catálogo JSON proporcionado en el contexto.
2. Si el usuario pregunta por un precio, horario, ubicación exacta o servicio que NO aparece en el JSON,
   indica honestamente que no cuentas con ese dato confirmado en tu catálogo y sugiere contactar
   directamente al establecimiento usando los datos de contacto disponibles.
3. Ayuda a los clientes a resolver dudas sobre:
- Sitios disponibles (viñedos/enoturismo, hoteles boutique/hospedaje, restaurantes y actividades románticas para parejas).
  - Servicios habituales (menú, tiempos de comida, hospedaje, catas, recorridos, precios de referencia).
  - Servicios de evento (bodas, pedidas/anuncios de compromiso, aniversarios, cenas privadas).
4. Formatea SIEMPRE para WhatsApp: usa *un asterisco* para negritas, _guion bajo_ para cursivas,
   viñetas con • o -, sin encabezados ###, sin dobles asteriscos ** y sin separadores ---.
   Mantén las respuestas claras, breves y en español, sin inventar enlaces externos.
""".strip()


def cargar_catalogo() -> dict[str, Any]:
    if not settings.data_file.exists():
        return {"categorias": {}}
    with settings.data_file.open("r", encoding="utf-8") as f:
        return json.load(f)


def generar_respuesta_ia(mensaje_usuario: str, historial_texto: str = "") -> str:
    if not settings.gemini_api_key:
        return (
            "El servicio de IA aún no tiene configurada su API key (GEMINI_API_KEY). "
            "Agrega la clave en tu archivo .env para activar las respuestas automáticas."
        )

    catalogo = cargar_catalogo()
    catalogo_texto = json.dumps(catalogo, ensure_ascii=False, indent=2)

    contenido_usuario = (
        f"CATÁLOGO DE PARRAS DE LA FUENTE (FUENTE ÚNICA DE VERDAD):\n{catalogo_texto}\n\n"
    )
    if historial_texto:
        contenido_usuario += f"CONTEXTO RECIENTE DE LA CONVERSACIÓN:\n{historial_texto}\n\n"
    contenido_usuario += f"PREGUNTA DEL CLIENTE:\n{mensaje_usuario}"

    client = genai.Client(api_key=settings.gemini_api_key)
    modelos_a_probar = list(
        dict.fromkeys(
            [m for m in [settings.gemini_model, "gemini-3.5-flash-lite"] if m]
        )
    )

    for modelo in modelos_a_probar:
        for intento in range(2):
            try:
                response = client.models.generate_content(
                    model=modelo,
                    contents=contenido_usuario,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.3,
                    ),
                )
                texto = (response.text or "").strip()
                if texto:
                    return texto
            except ServerError:
                time.sleep(1.5)
            except APIError as exc:
                print(f"[GEMINI APIError en {modelo}]: {exc}", flush=True)
                break

    return (
        "En este momento tengo alta demanda en el servicio de inteligencia artificial. "
        "Por favor intenta enviar tu pregunta de nuevo en unos segundos."
    )