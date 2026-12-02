import httpx
from app.config import settings


def normalizar_telefono(telefono: str) -> str:
    return "".join(ch for ch in (telefono or "") if ch.isdigit())


async def enviar_mensaje_whatsapp(telefono_destino: str, texto: str) -> dict:
    if not settings.whatsapp_token or not settings.whatsapp_phone_number_id:
        raise ValueError(
            "Faltan WHATSAPP_TOKEN o WHATSAPP_PHONE_NUMBER_ID en las variables de entorno."
        )

    destino_limpio = normalizar_telefono(telefono_destino)
    if not destino_limpio:
        raise ValueError("El número de teléfono destino no es válido.")

    url = (
        f"https://graph.facebook.com/{settings.whatsapp_api_version}/"
        f"{settings.whatsapp_phone_number_id}/messages"
    )

    headers = {
        "Authorization": f"Bearer {settings.whatsapp_token}",
        "Content-Type": "application/json",
    }

    payload = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": destino_limpio,
        "type": "text",
        "text": {
            "preview_url": False,
            "body": (texto or "")[:4000],
        },
    }

    async with httpx.AsyncClient(timeout=20.0) as client:
        response = await client.post(url, headers=headers, json=payload)
        if response.is_error:
            raise RuntimeError(
                f"Error WhatsApp API ({response.status_code}): {response.text}"
            )
        return response.json()