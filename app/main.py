from collections import defaultdict, deque
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import PlainTextResponse
from app.config import settings
from app.ai_engine import generar_respuesta_ia
from app.whatsapp_client import enviar_mensaje_whatsapp

app = FastAPI(
    title="Chatbot Turístico Romántico - Parras de la Fuente",
    version="1.0.0",
)

# Memoria reciente en RAM por usuario (últimos 6 intercambios)
historial_usuarios: dict[str, deque[str]] = defaultdict(lambda: deque(maxlen=6))


def construir_historial(telefono: str) -> str:
    mensajes = list(historial_usuarios[telefono])
    return "\n".join(mensajes)


def registrar_turno(telefono: str, rol: str, texto: str) -> None:
    historial_usuarios[telefono].append(f"{rol}: {texto}")


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "chatbot-turismo-parras"}


@app.get("/webhook")
async def verificar_webhook(request: Request):
    params = request.query_params
    mode = params.get("hub.mode")
    token = params.get("hub.verify_token")
    challenge = params.get("hub.challenge")

    if mode == "subscribe" and token == settings.whatsapp_verify_token and challenge:
        return PlainTextResponse(content=challenge, status_code=200)

    raise HTTPException(status_code=403, detail="Verificación de webhook rechazada.")


@app.post("/webhook")
async def recibir_mensaje_whatsapp(request: Request):
    payload = await request.json()

    try:
        entries = payload.get("entry", [])
        for entry in entries:
            for change in entry.get("changes", []):
                value = change.get("value", {})
                mensajes = value.get("messages", [])

                for mensaje in mensajes:
                    if mensaje.get("type") != "text":
                        remitente = mensaje.get("from")
                        if remitente:
                            await enviar_mensaje_whatsapp(
                                remitente,
                                "Por ahora solo puedo leer mensajes de texto. "
                                "Escríbeme tu duda sobre sitios, servicios o eventos en Parras.",
                            )
                        continue

                    remitente = mensaje.get("from", "")
                    texto_cliente = mensaje.get("text", {}).get("body", "").strip()

                    if not remitente or not texto_cliente:
                        continue

                    historial_previo = construir_historial(remitente)
                    respuesta_bot = generar_respuesta_ia(
                        mensaje_usuario=texto_cliente,
                        historial_texto=historial_previo,
                    )

                    registrar_turno(remitente, "Cliente", texto_cliente)
                    registrar_turno(remitente, "Asistente", respuesta_bot)

                    await enviar_mensaje_whatsapp(remitente, respuesta_bot)

        return {"status": "EVENT_RECEIVED"}
    except Exception as exc:
        print(f"[ERROR WEBHOOK] {exc}")
        return {"status": "ERROR_HANDLED"}