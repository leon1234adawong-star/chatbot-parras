import json
import re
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
4. Estructura y formato obligatorio para WhatsApp:
   - Escribe bloques breves (máximo 2 líneas por párrafo) separados por UNA línea en blanco.
   - Si hay muchas opciones en el catálogo, muestra primero las 3 o 4 más relevantes para lo que pide el cliente y ofrece ampliar más.
   - Usa SOLO formato de WhatsApp: *un asterisco* para negritas, _guion bajo_ para cursivas y "• " o "- " para listas.
   - PROHIBIDO usar encabezados (#), dobles o triples asteriscos (** / ***), bloques de código (```) o separadores (---).
   - No dejes espacios ni sangrías al inicio de cada línea.
   - Cierra siempre con una pregunta corta y directa para avanzar, sin inventar enlaces externos.

Ejemplo de estructura esperada:
Tengo estas opciones en el catálogo para una escapada romántica en Parras:

• *Nombre del lugar* — _Tipo de experiencia_
  - Servicio o detalle: dato exacto del catálogo
  - Precio o contacto: dato exacto del catálogo (solo si aparece)

• *Segundo lugar* — _Tipo de experiencia_
  - Servicio o detalle: dato exacto del catálogo

¿Te gustaría saber más detalles de alguna de estas opciones o buscas algo para una ocasión especial como aniversario o cena privada?
""".strip()

MODELOS_GRATUITOS_RESPALDO = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
]


def cargar_catalogo() -> dict[str, Any]:
    if not settings.data_file.exists():
        return {"categorias": {}}
    with settings.data_file.open("r", encoding="utf-8") as f:
        return json.load(f)


def limpiar_formato_whatsapp(texto: str) -> str:
    limpio = (texto or "").strip()
    # Quitar bloques de código markdown si aparecen
    limpio = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", limpio)
    limpio = re.sub(r"\s*```$", "", limpio)
    # Convertir **negrita** o ***negrita*** a *negrita* de WhatsApp
    limpio = re.sub(r"\*{2,3}(.+?)\*{2,3}", r"*\1*", limpio)
    # Eliminar encabezados tipo ### Título
    limpio = re.sub(r"^\s*#{1,6}\s*", "", limpio, flags=re.MULTILINE)
    # Eliminar líneas separadoras ---, ***, ___
    limpio = re.sub(r"^\s*[-*_]{3,}\s*$", "", limpio, flags=re.MULTILINE)
    # Limpiar espacios sobrantes al inicio y final de cada línea
    lineas = [re.sub(r"[ \t]+", " ", linea).strip() for linea in limpio.splitlines()]
    limpio = "\n".join(lineas)
    # Limitar saltos de línea vacíos a máximo uno entre bloques
    limpio = re.sub(r"\n{3,}", "\n\n", limpio)
    return limpio.strip()


def obtener_lista_modelos() -> list[str]:
    fallback = getattr(settings, "gemini_fallback_models", MODELOS_GRATUITOS_RESPALDO)
    candidatos = [settings.gemini_model, *fallback]
    return list(dict.fromkeys(m.strip() for m in candidatos if m and m.strip()))


def generar_respuesta_ia(mensaje_usuario: str, historial_texto: str = "") -> str:
    if not settings.gemini_api_key:
        return (
            "El servicio de IA aún no tiene configurada su API key (GEMINI_API_KEY). "
            "Agrega la clave en tu archivo .env para activar las respuestas automáticas."
        )

    catalogo = cargar_catalogo()
    catalogo_texto = json.dumps(catalogo, ensure_ascii=False, separators=(",", ":"))

    contenido_usuario = (
        f"CATÁLOGO DE PARRAS DE LA FUENTE (FUENTE ÚNICA DE VERDAD):\n{catalogo_texto}\n\n"
    )
    if historial_texto:
        contenido_usuario += f"CONTEXTO RECIENTE DE LA CONVERSACIÓN:\n{historial_texto}\n\n"
    contenido_usuario += f"PREGUNTA DEL CLIENTE:\n{mensaje_usuario}"

    client = genai.Client(api_key=settings.gemini_api_key)
    modelos_a_probar = obtener_lista_modelos()

    for modelo in modelos_a_probar:
        for _intento in range(2):
            try:
                if modelo.startswith("gemma-"):
                    prompt_final = f"{SYSTEM_PROMPT}\n\n{contenido_usuario}"
                    config = types.GenerateContentConfig(temperature=0.3)
                else:
                    prompt_final = contenido_usuario
                    config = types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.3,
                    )

                response = client.models.generate_content(
                    model=modelo,
                    contents=prompt_final,
                    config=config,
                )
                texto = limpiar_formato_whatsapp(response.text or "")
                if texto:
                    print(f"[GEMINI OK] Respuesta generada con {modelo}", flush=True)
                    return texto
            except ServerError:
                time.sleep(1.5)
            except APIError as exc:
                print(
                    f"[GEMINI APIError en {modelo}] Saltando al siguiente sustituto: {exc}",
                    flush=True,
                )
                break

    return (
        "En este momento todos los modelos disponibles alcanzaron su límite temporal de consultas. "
        "Por favor intenta enviar tu pregunta de nuevo más tarde."
    )