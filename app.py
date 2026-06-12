from dotenv import load_dotenv
load_dotenv()
import os
import glob
import base64
import json
import re
import io
import threading
import datetime
import requests as http_requests
from flask import Flask, render_template, jsonify, request, send_from_directory
from openai import OpenAI
from PIL import Image
import anthropic

app = Flask(__name__)
openai_client = OpenAI()

UPLOADS_DIR = os.path.join(os.path.dirname(__file__), "uploads")
GENERATED_DIR = os.path.join(os.path.dirname(__file__), "generated")
USAGE_FILE = os.path.join(os.path.dirname(__file__), "usage.json")
PROMPT_HISTORY_DIR = os.path.join(os.path.dirname(__file__), "prompt_history")
BUDGET_USD = 5.0

# Precios por token/imagen (Fable 5 es estimado — precio exacto no publicado aún)
_PRICING = {
    "claude-fable-5":   {"input": 15.0 / 1_000_000, "output": 75.0 / 1_000_000},
    "claude-sonnet-4-6": {"input":  3.0 / 1_000_000, "output": 15.0 / 1_000_000},
    "gpt-image-1":       {"low": 0.011, "medium": 0.042, "high": 0.167},
}

def _load_usage():
    if os.path.exists(USAGE_FILE):
        with open(USAGE_FILE) as f:
            return json.load(f)
    return {
        "claude_fable_5":  {"input_tokens": 0, "output_tokens": 0},
        "claude_sonnet":   {"input_tokens": 0, "output_tokens": 0},
        "images":          {"low": 0, "medium": 0, "high": 0},
    }

def _save_usage(u):
    with open(USAGE_FILE, "w") as f:
        json.dump(u, f, indent=2)

def _estimate_cost(u):
    p = _PRICING
    cost = (
        u["claude_fable_5"]["input_tokens"]  * p["claude-fable-5"]["input"]
        + u["claude_fable_5"]["output_tokens"] * p["claude-fable-5"]["output"]
        + u["claude_sonnet"]["input_tokens"]   * p["claude-sonnet-4-6"]["input"]
        + u["claude_sonnet"]["output_tokens"]  * p["claude-sonnet-4-6"]["output"]
        + u["images"]["low"]    * p["gpt-image-1"]["low"]
        + u["images"]["medium"] * p["gpt-image-1"]["medium"]
        + u["images"]["high"]   * p["gpt-image-1"]["high"]
    )
    return round(cost, 4)

def track_claude(model, input_tokens, output_tokens):
    u = _load_usage()
    key = "claude_fable_5" if "fable" in model else "claude_sonnet"
    u[key]["input_tokens"]  += input_tokens
    u[key]["output_tokens"] += output_tokens
    _save_usage(u)
    return _estimate_cost(u)

def _parse_prompts_json(raw):
    """Parsea la respuesta JSON de Claude de forma tolerante.

    Quita fences markdown, recorta al primer { y último }, y como último
    recurso re-escapa comillas dobles internas dentro de los valores "prompt"
    (causa común de JSONDecodeError cuando el modelo cita texto con ")."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()
    # Recorta a la región entre la primera { y la última }
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end != -1:
        raw = raw[start:end + 1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Repara comillas dobles internas en los valores de "prompt"
        repaired = re.sub(
            r'("prompt"\s*:\s*")(.*?)("\s*[},])',
            lambda m: m.group(1) + m.group(2).replace('"', "'") + m.group(3),
            raw,
            flags=re.DOTALL,
        )
        return json.loads(repaired)

def track_image(quality):
    u = _load_usage()
    q = quality if quality in ("low", "medium", "high") else "low"
    u["images"][q] += 1
    _save_usage(u)
    return _estimate_cost(u)

def _history_path(client_id):
    return os.path.join(PROMPT_HISTORY_DIR, f"{os.path.basename(client_id)}.json")

def load_prompt_history(client_id):
    """Devuelve la lista de sets de prompts ya generados para un cliente."""
    path = _history_path(client_id)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return []

def append_prompt_history(client_id, analysis, prompts):
    """Guarda un nuevo set de prompts en el historial del cliente."""
    os.makedirs(PROMPT_HISTORY_DIR, exist_ok=True)
    history = load_prompt_history(client_id)
    history.append({
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "analysis": analysis,
        "prompts": prompts,
    })
    with open(_history_path(client_id), "w") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    return len(history)

def get_anthropic_client():
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    return anthropic.Anthropic(api_key=key)

CLIENTS = [
    {"id": "pensiones", "name": "Todo Pensiones", "posts": [
        # Fase 1: CONCIENCIA — el dinero que tienes sin saber
        {"n": 1, "title": "El dinero que no ves", "prompt": "Premium legal social media post. Very dark navy #0a0f2e background, faint diffused law library bokeh. TOP center logo: 3D metallic gold ring (brilliant reflective gold, dimensional with visible rim highlight and depth), uppercase serif 'A' and 'G' letters intertwined in gold inside the ring, small gold serif text below the ring: 'TODO DE PENSIONES & LEGAL'. Thin gold horizontal rule with diamond ornament. CENTER: white bold serif very large '¿TIENES PENSION IMSS SIN COBRAR?' — gold italic: 'Muchos trabajadores tienen derecho a una pension mensual que nunca han solicitado.' Dramatic glowing gold peso-coin icon centered below text. Thin gold diamond divider. BOTTOM dark strip gold text: 'Diagnostico sin costo · WhatsApp 631 143 76 81'. Subtle gold filigree ornament in corners. CRITICAL: every element has minimum 40px clearance from every frame edge — zero cutoff anywhere. Square 1:1."},
        # Fase 2: INTERÉS — línea de tiempo de derechos (layout distinto al post 1)
        {"n": 2, "title": "Tu línea de tiempo de derechos", "prompt": "Premium legal timeline infographic. Very dark navy #0a0f2e background. TOP center: 3D metallic gold ring (brilliant, reflective, dimensional depth) with serif gold 'A' and 'G' intertwined inside, gold serif small 'TODO DE PENSIONES & LEGAL' below. Gold divider. White bold title: 'TU LINEA DE TIEMPO DE DERECHOS'. Three horizontal milestone cards with gold left accent bar, rounded corners, semi-transparent dark navy fill: Card 1 — gold pill badge '60 ANOS', white bold 'Pension por Cesantia', gold small 'Si dejaste de trabajar, el IMSS te paga'. Card 2 — gold pill badge '65 ANOS', white bold 'Pension por Vejez', gold small 'Derecho automatico con semanas cotizadas'. Card 3 — gold pill badge 'HOY', white bold 'Modalidad 40', gold small 'Aumenta tu pension antes de pensionarte'. Gold diamond divider. BOTTOM: 'Diagnostico sin costo · WhatsApp 631 143 76 81' gold. CRITICAL: all cards and text minimum 40px from every frame edge. Square 1:1."},
        # Fase 3: CONSIDERACIÓN — 3 pasos con números grandes (layout diferente)
        {"n": 3, "title": "Cómo funciona el proceso", "prompt": "Premium legal three-step process infographic. Very dark navy #0a0f2e background. TOP center: 3D metallic gold ring (dimensional, reflective) with serif gold 'A' 'G' intertwined inside, 'TODO DE PENSIONES & LEGAL' small below. Gold divider. White bold: 'ASI TRAMITAMOS TU PENSION IMSS'. Three stacked wide rounded cards with gold border: Card 1 — large gold circle with number '1' on left, white bold 'DIAGNOSTICO GRATIS', gold small 'Revisamos tus semanas cotizadas sin costo'. Card 2 — gold circle '2', white bold 'TRAMITAMOS TODO', gold small 'Sin ir al IMSS ni a ninguna oficina'. Card 3 — gold circle '3', white bold 'COBRAS TU PENSION', gold small 'Mensualidad garantizada de por vida'. BOTTOM gold strip: 'Diagnostico sin costo · 631 143 76 81'. CRITICAL: all card edges and all text minimum 40px from frame boundaries, nothing cropped. Square 1:1."},
        # Fase 4: CONFIANZA — testimonio con caja grande centrada (concepto distinto)
        {"n": 4, "title": "No eres el único", "prompt": "Premium legal testimonial card. Very dark navy #0a0f2e background, faint library bokeh. TOP center: 3D metallic gold ring (reflective, dimensional) with serif gold 'A' 'G' intertwined, 'TODO DE PENSIONES & LEGAL' below. Gold diamond divider. White bold: 'UN CASO REAL'. Large centered dark navy rounded quote box with gold border — inside: five gold stars at top, white bold italic serif: '\"Tenia 12 anos sin saber que me debian mi pension. Hoy recibo mas de $7,000 al mes.\"' — gold cursive: '— Maria G., Nogales Sonora'. Gold diamond divider. BOTTOM dark strip: 'Diagnostico sin costo · WhatsApp 631 143 76 81' gold. Subtle gold filigree only in bottom corners. CRITICAL: quote box and all text minimum 40px from every edge, nothing clipped. Square 1:1."},
        # Fase 5: DESEO — comparativa antes/después en dos paneles (visual diferente)
        {"n": 5, "title": "Antes y después real", "prompt": "Premium legal before-after split infographic. Very dark navy #0a0f2e background. TOP: 3D gold metallic ring with serif gold 'AG' intertwined, 'TODO DE PENSIONES & LEGAL'. Gold divider. White bold: 'EL CAMBIO QUE HACEMOS'. Two equal side-by-side panels separated by thin gold vertical divider: LEFT panel — red rounded label bold 'ANTES', three white items each with red X icon: 'Sin pension IMSS' / '$0 mensuales' / 'Tramites rechazados'. RIGHT panel — gold rounded label bold 'DESPUES', three white items with gold checkmark: 'Pension IMSS aprobada' / 'Mensualidad garantizada' / 'Sin moverte de casa'. BOTTOM strip: 'Diagnostico sin costo · 631 143 76 81' gold. CRITICAL: all panel text and outer elements minimum 40px from frame edges. Square 1:1."},
        # Fase 6: INTENCIÓN — urgencia con reloj de arena como hero visual (distinto)
        {"n": 6, "title": "El plazo existe", "prompt": "Premium legal urgency post. Very dark navy #0a0f2e background. TOP: 3D metallic gold ring (brilliant reflective) with serif gold 'A' 'G' intertwined, 'TODO DE PENSIONES & LEGAL'. Gold diamond divider. Large bold gold hourglass icon as hero visual centered. White bold serif very large: 'CADA MES QUE PASA ES DINERO PERDIDO'. Gold italic: 'Si cotizaste al IMSS, el reloj ya corre.' Thin gold diamond divider. Three compact gold-bordered rounded pills in a row centered: 'Sin costo' — 'Mismo dia' — 'Sin salir de casa'. BOTTOM dark strip: 'WhatsApp 631 143 76 81' gold. Subtle gold filigree in corners. CRITICAL: every element minimum 40px from all frame edges, zero text cutoff. Square 1:1."},
        # Fase 7: ACCIÓN — CTA con botón WhatsApp grande (concepto distinto al post 6)
        {"n": 7, "title": "Primer paso gratis", "prompt": "Premium legal CTA post. Very dark navy #0a0f2e background. TOP: 3D metallic gold ring (brilliant, reflective, dimensional) with serif gold 'A' 'G' intertwined, 'TODO DE PENSIONES & LEGAL'. Gold divider. White bold serif large: 'REVISA SI TIENES PENSION PENDIENTE'. Gold italic: 'Sin costo. Sin tramites. Sin salir de tu casa.' Three benefit rows centered, each with gold dove checkmark icon: 'Diagnostico 100% gratis' / 'Sin pago anticipado' / 'Solo cobramos si ganamos' white bold. Gold diamond divider. Large rounded CTA button gold-bordered centered: WhatsApp green icon on left + white bold large '631 143 76 81'. Subtle gold filigree ornaments in corners. CRITICAL: the CTA button, all benefit rows, and ALL elements minimum 40px from every frame edge — nothing cut off anywhere. Square 1:1."},
    ]},
    {"id": "biblias", "name": "Biblias TG", "posts": [
        # Fase 1: CONCIENCIA — mostrar el problema con biblias genéricas
        {"n": 1, "title": "La que se te desbarata", "prompt": "Post editorial cinematográfico estilo Biblias TG. Fotografía real de un hombre joven sosteniendo una Biblia de cuero deteriorada con lomo agrietado, expresión pensativa, en interior oscuro con bokeh de iglesia cálido al fondo. La persona ocupa el lado derecho del encuadre. Texto overlay serif blanco regular weight alineado a la izquierda en el tercio izquierdo, en dos bloques: Bloque 1 — 'Algunas Biblias' / 'no resisten' / 'el tiempo.' · Línea horizontal fina blanca corta · Bloque 2 — 'La tuya' / (palabra) 'debería.' en dorado ámbar. Logo TG BIBLES en esquina inferior izquierda: corona estilizada sobre letras 'TG' entrelazadas en blanco, texto serif espaciado 'BIBLES' debajo. Cuadrado 1:1."},
        # Fase 2: INTERÉS — educar sobre la artesanía
        {"n": 2, "title": "Lo que hay detrás", "prompt": "Post editorial cinematográfico estilo Biblias TG. Fotografía real de manos de artesano cosiendo con aguja e hilo la encuadernación de cuero de una Biblia, en taller oscuro con bokeh ámbar cálido al fondo. Las manos ocupan el lado derecho del encuadre. Texto overlay serif blanco regular weight alineado a la izquierda en el tercio izquierdo, dos bloques: Bloque 1 — 'Cada puntada' / 'es intencional.' · Línea horizontal fina blanca corta · Bloque 2 — 'Se nota' / (palabra) 'en los años.' en dorado ámbar. Logo TG BIBLES en esquina inferior izquierda: corona estilizada sobre letras 'TG' entrelazadas en blanco, texto serif espaciado 'BIBLES' debajo. Cuadrado 1:1."},
        # Fase 3: CONSIDERACIÓN — mostrar el producto como solución
        {"n": 3, "title": "El objeto que mereces", "prompt": "Post editorial cinematográfico estilo Biblias TG. Fotografía real de un hombre adulto sosteniendo con reverencia una Biblia de cuero café oscuro cosida a mano, interior oscuro con bokeh de biblioteca cálido al fondo. La persona ocupa el lado derecho del encuadre. Texto overlay serif blanco regular weight alineado a la izquierda en el tercio izquierdo, dos bloques: Bloque 1 — 'La Biblia' / 'que mereces' · Línea horizontal fina blanca corta · Bloque 2 — 'tener.' / (palabras) 'Cuero genuino.' en dorado ámbar. Logo TG BIBLES en esquina inferior izquierda: corona estilizada sobre letras 'TG' entrelazadas en blanco, texto serif espaciado 'BIBLES' debajo. Cuadrado 1:1."},
        # Fase 4: CONFIANZA — prueba social
        {"n": 4, "title": "Lo que dicen los que ya tienen la suya", "prompt": "Post editorial cinematográfico estilo Biblias TG. Fotografía real de un hombre mayor con gafas, cabello gris, sonriente, sentado en escritorio con Biblia de cuero abierta frente a él y libreros al fondo con bokeh oscuro cálido. La persona ocupa el lado derecho del encuadre. Texto overlay serif blanco regular weight alineado a la izquierda en el tercio izquierdo, dos bloques: Bloque 1 — 'La mejor' / 'inversión' · Línea horizontal fina blanca corta · Bloque 2 — 'que he' / (palabra) 'hecho.' en dorado ámbar. Logo TG BIBLES en esquina inferior izquierda: corona estilizada sobre letras 'TG' entrelazadas en blanco, texto serif espaciado 'BIBLES' debajo. Cuadrado 1:1."},
        # Fase 5: DESEO — aspiración y personalización
        {"n": 5, "title": "La tuya con tu nombre", "prompt": "Post editorial cinematográfico estilo Biblias TG. Fotografía real de primer plano de una Biblia de cuero oscuro con un nombre grabado en lámina dorada en la portada, luz lateral cálida y dramática que resalta las letras doradas, poca profundidad de campo, bokeh ámbar al fondo. El producto ocupa el lado derecho del encuadre. Texto overlay serif blanco regular weight alineado a la izquierda en el tercio izquierdo, dos bloques: Bloque 1 — 'La tuya,' · Línea horizontal fina blanca corta · Bloque 2 — 'con tu' / (palabra) 'nombre.' en dorado ámbar. Logo TG BIBLES en esquina inferior izquierda: corona estilizada sobre letras 'TG' entrelazadas en blanco, texto serif espaciado 'BIBLES' debajo. Cuadrado 1:1."},
        # Fase 6: INTENCIÓN — urgencia de regalo / ocasión
        {"n": 6, "title": "Para que dure más que tú", "prompt": "Post editorial cinematográfico estilo Biblias TG. Fotografía real de un hombre mayor pasándole una Biblia de cuero premium a un hombre joven, interior oscuro cálido con bokeh de biblioteca al fondo, momento emotivo generacional. Las personas ocupan el lado derecho del encuadre. Texto overlay serif blanco regular weight alineado a la izquierda en el tercio izquierdo, dos bloques: Bloque 1 — 'Para que dure' · Línea horizontal fina blanca corta · Bloque 2 — 'más que' / (palabra) 'tú.' en dorado ámbar. Logo TG BIBLES en esquina inferior izquierda: corona estilizada sobre letras 'TG' entrelazadas en blanco, texto serif espaciado 'BIBLES' debajo. Cuadrado 1:1."},
        # Fase 7: ACCIÓN — CTA directo
        {"n": 7, "title": "Lista en 5 días", "prompt": "Post editorial cinematográfico estilo Biblias TG. Fotografía real de un hombre joven sonriendo al sostener una Biblia de cuero premium recién recibida, interior oscuro con bokeh ámbar cálido, actitud de satisfacción y orgullo. La persona ocupa el lado derecho del encuadre. Texto overlay serif blanco regular weight alineado a la izquierda en el tercio izquierdo, dos bloques: Bloque 1 — 'Lista en' / '5 días.' · Línea horizontal fina blanca corta · Bloque 2 — 'Con tu nombre' / (palabra) 'grabado.' en dorado ámbar. Logo TG BIBLES en esquina inferior izquierda: corona estilizada sobre letras 'TG' entrelazadas en blanco, texto serif espaciado 'BIBLES' debajo. Cuadrado 1:1."},
    ]},
    {"id": "dcl", "name": "DCL Canino", "posts": [
        # Fase 1: CONCIENCIA — mostrar el dolor (perro que avergüenza)
        {"n": 1, "title": "El perro que te avergüenza", "prompt": "Post de entrenamiento canino. Logo DCL arriba al centro: letras 'DCL' doradas bold grandes con silueta negra de pastor alemán sentado a la derecha de la 'L', línea tricolor delgada debajo de las letras. NO incluir texto 'DOG CONFIDENCE & LEADERSHIP' en ninguna parte. Perro grande ladrando agresivamente jalando la correa en público, dueño estresado. Texto overlay sans-serif bold rojo grande en la parte inferior: '¿TE PASA ESTO?'. Subtexto blanco bold: 'No estás solo. Tiene solución.' Barra footer oscura: 'DCL Entrenamiento Canino · Nogales · Diagnóstico GRATIS'. Cuadrado 1:1."},
        # Fase 2: INTERÉS — educar por qué pasa
        {"n": 2, "title": "No es tu culpa", "prompt": "Post educativo canino. Logo DCL arriba al centro: letras 'DCL' doradas bold grandes con silueta negra de pastor alemán sentado a la derecha de la 'L', línea tricolor delgada debajo de las letras. NO incluir texto 'DOG CONFIDENCE & LEADERSHIP' en ninguna parte. Fondo claro limpio. Titular bold negro grande: 'NO ES TU CULPA.'. Subtítulo rojo bold: 'Es falta de método.' Tres filas con íconos de pata: texto negro 'Sin estructura → ansiedad' · 'Sin límites → caos' · 'Sin liderazgo → desobediencia'. Barra footer oscura: 'DCL Entrenamiento Canino · Nogales · Diagnóstico GRATIS'. Cuadrado 1:1."},
        # Fase 3: CONSIDERACIÓN — presentar el método
        {"n": 3, "title": "El método que usamos", "prompt": "Post profesional de entrenamiento canino. Logo DCL arriba al centro: letras 'DCL' doradas bold grandes con silueta negra de pastor alemán sentado a la derecha de la 'L', línea tricolor delgada debajo de las letras. NO incluir texto 'DOG CONFIDENCE & LEADERSHIP' en ninguna parte. Entrenador con Pastor Alemán sentado obediente en exterior. Texto overlay sans-serif bold negro parte inferior izquierda: 'EL MÉTODO DCL'. Subtexto rojo bold: 'Confianza y liderazgo, sin maltrato.' Barra footer oscura: 'DCL Entrenamiento Canino · Nogales · Diagnóstico GRATIS'. Cuadrado 1:1."},
        # Fase 4: CONFIANZA — resultados reales
        {"n": 4, "title": "Perros que lo lograron", "prompt": "Post de prueba social canina. Logo DCL arriba al centro: letras 'DCL' doradas bold grandes con silueta negra de pastor alemán sentado a la derecha de la 'L', línea tricolor delgada debajo de las letras. NO incluir texto 'DOG CONFIDENCE & LEADERSHIP' en ninguna parte. Collage cuadrícula de cuatro perros de razas distintas, cada uno sentado tranquilo mirando a cámara. Etiqueta verde bold sobre cada perro: 'ENTRENADO ✓'. Texto bold negro superior: 'ELLOS LO LOGRARON.'. Subtexto rojo bold: '¿El tuyo será el próximo?'. Barra footer oscura: 'DCL Entrenamiento Canino · Nogales · Diagnóstico GRATIS'. Cuadrado 1:1."},
        # Fase 5: DESEO — la transformación
        {"n": 5, "title": "Así se ve cuando funciona", "prompt": "Post comparativo. Logo DCL arriba al centro: letras 'DCL' doradas bold grandes con silueta negra de pastor alemán sentado a la derecha de la 'L', línea tricolor delgada debajo de las letras. NO incluir texto 'DOG CONFIDENCE & LEADERSHIP' en ninguna parte. Split izquierda-derecha. Izquierda: perro en caos jalando correa, tonos cálidos. Etiqueta roja bold grande: 'ANTES'. Barra negra con texto blanco bold: 'SIN CONTROL'. Derecha: perro sentado obediente, tonos suaves. Etiqueta verde bold: 'DESPUÉS'. Barra negra: 'ENTRENADO'. Barra footer oscura: 'DCL Entrenamiento Canino · Nogales · Diagnóstico GRATIS'. Cuadrado 1:1."},
        # Fase 6: INTENCIÓN — urgencia de cupos
        {"n": 6, "title": "Esta semana hay lugar", "prompt": "Post de urgencia de cupos DCL. Logo DCL arriba al centro: letras 'DCL' doradas bold grandes con silueta negra de pastor alemán sentado a la derecha de la 'L', línea tricolor delgada debajo de las letras. NO incluir texto 'DOG CONFIDENCE & LEADERSHIP' en ninguna parte. Texto bold negro grande centrado: 'ESTA SEMANA HAY LUGAR.'. Subtexto rojo bold: 'Los cupos se llenan rápido.' Calendario con X en días ocupados y solo 2-3 resaltados en verde como disponibles. Huella de pata decorativa. Barra footer oscura: 'DCL Entrenamiento Canino · Nogales · Diagnóstico GRATIS'. Cuadrado 1:1."},
        # Fase 7: ACCIÓN — CTA primera consulta gratis
        {"n": 7, "title": "Lo merece — primera sesión gratis", "prompt": "Post de CTA canino. Logo DCL arriba al centro: letras 'DCL' doradas bold grandes con silueta negra de pastor alemán sentado a la derecha de la 'L', línea tricolor delgada debajo de las letras. NO incluir texto 'DOG CONFIDENCE & LEADERSHIP' en ninguna parte. Retrato de primer plano de perro con ojos suaves y amorosos mirando directo a cámara. Texto overlay bold negro en la parte inferior: 'ÉL LO MERECE.'. Subtexto rojo bold: 'Primera sesión diagnóstico — sin costo.' Ícono WhatsApp verde. Barra footer oscura: 'DCL Entrenamiento Canino · Nogales · Diagnóstico GRATIS'. Cuadrado 1:1."},
    ]},
    {"id": "elizabeth", "name": "Elizabeth Inbursa", "posts": [
        # OpenAI genera fondo + texto. La foto de Elizabeth se composita (cutout.png).
        # Fase 1
        {"n": 1, "title": "El número que nadie quiere ver", "prompt": "Professional financial social media post. Dark navy blue #0a1628 background. RIGHT 60%: dramatic stack of crisp Mexican 500-peso bills tied with gold band and scattered gold coins, warm dramatic side lighting. LEFT 40%: completely smooth flat dark navy blue, no objects — reserved for person photo. TEXT on right side, every element minimum 35px from all frame edges: small gold Inbursa pinwheel logo + 'INBURSA' gold bold + 'Asesora Financiera' white small + thin gold divider. White bold large: '¿CUANTOS DOCUMENTOS NECESITAS PARA TU CREDITO?' — gold bold extra-large: '¡SOLO 2!' — two dark rounded boxes with gold border side by side: '01 INE VIGENTE' / '02 COMPROBANTE DE PENSION IMSS' white bold. BOTTOM dark bar gold-top-line: 'Elizabeth Ramirez · Asesora Inbursa' white + '6311831599' gold bold. CRITICAL: all text and elements fully inside frame, nothing cut off. Square 1:1."},
        # Fase 2
        {"n": 2, "title": "¿Cuánto pagarías al mes?", "prompt": "Professional financial social media post. Dark navy blue #0a1628 background. RIGHT 60%: pile of Mexican 500-peso bills and gold coin stacks, bottom-right, warm dramatic lighting. LEFT 40%: empty flat dark navy. TEXT on right, minimum 35px from all frame edges: gold Inbursa pinwheel + 'INBURSA' gold bold + 'Asesora Financiera' white + thin gold divider. White bold large: '¿CUANTO PAGARIAS AL MES?' — gold smaller: 'Sin letra chica. Sin sorpresas.' — dark rounded table with gold border: header row gold bold 'MONTO / PLAZO / MENSUAL', four data rows white text, last column gold: '$50,000 / 48 meses / $1,533' and '$100,000 / 60 meses / $3,067' and '$200,000 / 60 meses / $4,890' and '$400,000 / 60 meses / $8,200'. BOTTOM bar: 'Elizabeth Ramirez · Asesora Inbursa' white + '6311831599' gold. CRITICAL: all text fully inside frame. Square 1:1."},
        # Fase 3
        {"n": 3, "title": "Crédito sin buró", "prompt": "Professional financial social media post. Dark navy blue #0a1628 background. RIGHT 60%: Mexican 500-peso bills fanned out with gold coins, warm golden glow from below. LEFT 40%: empty flat dark navy. TEXT on right, minimum 35px from all frame edges: gold Inbursa pinwheel + 'INBURSA' gold bold + 'Asesora Financiera' white + gold divider. White bold large: '¡TRAMITA SIN SALIR DE CASA!' — gold: 'Sin citas. Sin filas. Sin perder tu dia.' — four dark rounded rows with green check circle icon: 'ASESORIA POR WHATSAPP' / 'DOCUMENTOS POR FOTO' / 'DEPOSITO EN 24-48 HRS' / 'SIN IR AL BANCO' white bold. Gold circular badge: '¡ES ASI DE FACIL!' BOTTOM bar: 'Elizabeth Ramirez · Asesora Inbursa' white + '6311831599' gold. CRITICAL: all text inside frame. Square 1:1."},
        # Fase 4
        {"n": 4, "title": "Testimonio real", "prompt": "Professional financial social media post. Dark navy blue #0a1628 background. RIGHT 60%: very subtle radial blue glow, slightly brighter center. LEFT 40%: empty dark navy. TEXT on right, minimum 35px from all frame edges: gold Inbursa pinwheel + 'INBURSA' gold bold + 'Asesora Financiera' white + gold divider. White bold large: '¿QUE DICEN NUESTROS CLIENTES?' — dark rounded quote box with gold border: large gold opening quote mark, white italic serif: 'Me depositaron en menos de 24 horas. Pense que era complicado y fue sencillo.' — gold italic: '— Jose M., jubilado IMSS Nogales'. Five gold stars. BOTTOM bar: 'Elizabeth Ramirez · Asesora Inbursa' white + '6311831599' gold. CRITICAL: all text inside frame. Square 1:1."},
        # Fase 5
        {"n": 5, "title": "Los que sí piensan", "prompt": "Professional financial social media post. Dark navy blue #0a1628 background. RIGHT 60%: stack of Mexican 500-peso bills with warm golden spotlight from above. LEFT 40%: empty dark navy. TEXT on right, minimum 35px from all frame edges: gold Inbursa pinwheel + 'INBURSA' gold bold + 'Asesora Financiera' white + gold divider. White bold large: '¿QUE HARIAS CON EFECTIVO HOY?' — gold: 'Tu pension IMSS puede ser tu garantia de credito.' — four dark rounded rows with gold peso-sign icon: 'Remodelar tu casa' / 'Apoyar a tus hijos' / 'Cubrir gastos medicos' / 'Empezar un negocio' white bold. BOTTOM bar: 'Elizabeth Ramirez · Asesora Inbursa' white + '6311831599' gold. CRITICAL: all text inside frame. Square 1:1."},
        # Fase 6
        {"n": 6, "title": "Nunca es tarde — pero hoy importa", "prompt": "Professional financial social media post. Dark navy blue #0a1628 background. RIGHT 60%: gold coins and a couple of Mexican peso bills, warm amber lighting, bottom-right. LEFT 40%: empty dark navy. TEXT on right, minimum 35px from all frame edges: gold Inbursa pinwheel + 'INBURSA' gold bold + 'Asesora Financiera' white + gold divider. White bold large: '¡NUNCA ES TARDE PARA EMPEZAR!' — gold: 'Pero hoy puede ser el dia que cambie todo.' — large gold rounded CTA box with white border, dark bold text: 'SOLICITA TU CREDITO HOY' / 'RESPUESTA EL MISMO DIA'. BOTTOM bar: 'Elizabeth Ramirez · Asesora Inbursa' white + '6311831599' gold. CRITICAL: all text inside frame. Square 1:1."},
        # Fase 7
        {"n": 7, "title": "10 minutos", "prompt": "Professional financial social media post. Very dark navy #0a1628 background. RIGHT 60%: soft elegant bokeh circles deep blue and warm gold tones, unfocused. LEFT 40%: empty very dark navy. TEXT on right, minimum 35px from all frame edges: gold Inbursa pinwheel + 'INBURSA' gold bold + 'Asesora Financiera' white + gold divider. CENTER: enormous gold bold '10' / large gold bold 'MINUTOS' — white: '¿Tienes tu INE y comprobante de pension? Escribeme ahora.' — large green rounded button: '6311831599' white bold large. BOTTOM bar: 'Elizabeth Ramirez · Asesora Inbursa' white + '6311831599' gold. CRITICAL: all text inside frame. Square 1:1."},
    ]},
    {"id": "pollos", "name": "Pollos a la Leña", "posts": [
        # Fase 1: CONCIENCIA — letrero vintage estilo carnicería (concepto tipográfico, sin foto de comida)
        {"n": 1, "title": "El letrero que todos conocen", "prompt": "Vintage butcher-shop style social media poster. Deep dark red textured background like aged wood. A large distressed circular badge/seal centered: thick outer ring with alternating red and white, bold stamped letters around the ring: 'POLLOS A LA LENA · NOGALES SONORA ·'. Inside the seal: bold vintage illustration of a whole roasted chicken on a spit over flames. Bold distressed white type below the seal: 'DESDE QUE ABRIMOS LA TRADICION NO CAMBIA'. Small red-and-white lace strip at bottom inside frame. All elements minimum 40px from every frame edge. Square 1:1."},
        # Fase 2: INTERÉS — ingredientes crudos antes de la cocción (totalmente distinto)
        {"n": 2, "title": "El secreto está en el marinado", "prompt": "Rustic ingredient flat-lay food photography. Dark slate surface overhead shot: a whole raw chicken in center surrounded by artfully arranged ingredients — dried chili peppers, garlic heads, fresh oregano sprigs, coarse salt, a small bowl of achiote paste, halved limes, black peppercorns. Warm moody side lighting from left casts long shadows. Text overlay bold white BOTTOM-LEFT inside frame (min 40px margin): 'EL SECRETO ESTA EN EL MARINADO.' — white italic small: 'Solo ingredientes naturales.' CRITICAL: all text inside frame with 40px margin. Square 1:1."},
        # Fase 3: CONSIDERACIÓN — manos sirviendo la porción (acción humana, distinto)
        {"n": 3, "title": "La porción que nadie deja", "prompt": "Warm action food photography. Close-up of skilled hands using tongs to place golden rotisserie chicken pieces into an open white styrofoam container on a worn wooden counter. The chicken glistens under warm overhead light, steam rising. Blurred background of a busy kitchen. Red-and-white lace cloth visible at the edge of the counter. Text overlay bold white TOP-RIGHT inside frame (min 40px margin): large 'LA PORCION' — bold orange-red below: 'QUE NADIE DEJA.' CRITICAL: text inside frame. Square 1:1."},
        # Fase 4: CONFIANZA — exterior nocturno del local (ambiente, no comida)
        {"n": 4, "title": "Nogales lo sabe", "prompt": "Warm night exterior photograph of a small rotisserie chicken street restaurant. Bright warm orange-yellow light spills out from the open storefront, illuminating the street. A rotating spit with golden chickens is visible through the window. A small queue of 2-3 satisfied customers waiting at the counter. Moody blue night sky contrast. Text overlay bold white centered inside frame (min 40px from edges): five orange stars at top. Bold white: '\"El mejor pollo de Nogales.\"' — white italic small: '— Siempre lleno, siempre fresco.' CRITICAL: text inside frame with 40px margin. Square 1:1."},
        # Fase 5: DESEO — bolsa de pedido lista para llevar (takeout focus, totalmente distinto)
        {"n": 5, "title": "Listo para llevar", "prompt": "Clean product-style food photography. A white paper bag with red-and-white lace pattern, sealed with a sticker that reads 'POLLOS A LA LENA', placed on a dark wood surface. Beside it: a small container of chipotle salsa and lime wedges peeking out. Warm narrow spotlight from above, dark background. Steam rising from the bag top suggests heat inside. Text overlay bold white centered BELOW the bag inside frame (min 40px margin): 'TU PEDIDO LISTO' — red bold below: 'EN MINUTOS.' CRITICAL: text inside frame. Square 1:1."},
        # Fase 6: INTENCIÓN — post tipográfico puro con textura de fuego (sin foto de pollo)
        {"n": 6, "title": "Promo del día", "prompt": "Bold typographic social media post, no food photo. Background: deep black with a dramatic realistic fire/ember texture visible at the bottom third — glowing orange and red embers, subtle smoke. Upper two-thirds: clean very dark background. Text layout centered, all minimum 40px from frame edges: white bold extra-large distressed: 'HOY' — orange-red bold very large: 'POLLOS A LA LENA' — white bold regular: 'El pollo que Nogales eligio.' — large green WhatsApp pill button centered: white bold 'PIDE HOY'. CRITICAL: all text and button fully inside frame. Square 1:1."},
        # Fase 7: ACCIÓN — menú estilo pizarrón (distinto a todo lo anterior)
        {"n": 7, "title": "Dónde encontrarnos", "prompt": "Chalkboard menu-style social media card. Dark charcoal-textured blackboard background. TOP: hand-drawn chalk style banner: 'POLLOS A LA LENA' in large white chalk lettering with decorative underline. CENTER: chalk illustration of a whole roasted chicken. Below: chalk-style text 'FRESCOS · TODOS LOS DIAS' — chalk divider line — red-and-white lace pattern accent at bottom. Map pin icon chalk-style + 'Nogales, Sonora' white chalk small. Large green WhatsApp icon. NO invented phone numbers or addresses. All elements minimum 40px from frame edges. Square 1:1."},
    ]},
    {"id": "floreria", "name": "Florería Lizeth", "refs_dir": "/workspaces/imagegen/Clientes/Floreria lizeth", "posts": [
        # Fase 1: CONCIENCIA — despertar la emoción de regalar flores
        {"n": 1, "title": "Un detalle que lo dice todo", "prompt": "Fotografía editorial de florería premium. Ramo de rosas fucsia y lilies rosados con gypsophila (nube) y eucalipto, fresco y vibrante, sobre muro verde de follaje al fondo con espejo de mosaico plateado decorativo. Luz natural suave y cálida. Texto overlay script elegante blanco grande centrado arriba: 'Hay detalles que dicen lo que las palabras no pueden'. Logo discreto abajo al centro: 'Florería Lizeth'. Cuadrado 1:1. Todo el texto en español."},
        # Fase 2: INTERÉS — mostrar la variedad y frescura
        {"n": 2, "title": "Flores frescas cada día", "prompt": "Fotografía de florería mostrando variedad de flores frescas: rosas fucsia, lilies rosados, gypsophila y eucalipto recién cortados sobre superficie de espejo de mosaico plateado, muro verde al fondo. Gotas de agua sobre los pétalos sugiriendo frescura. Texto overlay sans-serif bold blanco arriba: 'FLORES FRESCAS, TODOS LOS DÍAS'. Subtexto script rosa: 'Seleccionadas a mano para ti'. Logo 'Florería Lizeth' abajo. Cuadrado 1:1. Todo el texto en español."},
        # Fase 3: CONSIDERACIÓN — los tipos de arreglo que ofrecen
        {"n": 3, "title": "Para cada ocasión", "prompt": "Composición de florería elegante. Arreglo floral de rosas fucsia y lilies con nube y eucalipto en presentación vertical sobre muro verde con espejo de mosaico plateado. Texto overlay bold blanco centrado arriba: 'UN ARREGLO PARA CADA MOMENTO'. Tres etiquetas script rosa elegantes: 'Cumpleaños · Aniversario · Solo porque sí'. Logo 'Florería Lizeth' abajo al centro. Iluminación romántica cálida. Cuadrado 1:1. Todo el texto en español."},
        # Fase 4: CONFIANZA — prueba social
        {"n": 4, "title": "Sonrisas entregadas", "prompt": "Tarjeta testimonial de florería premium. Fondo de muro verde de follaje difuminado con un ramo de rosas fucsia y lilies suave al lado derecho. Cinco estrellas doradas centradas arriba. Cita blanca cursiva script grande centrada: 'El ramo más hermoso, llegó fresco y perfecto. Mi mamá lloró de felicidad.'. Nombre rosa cursiva: '— Clienta feliz, Nogales'. Logo 'Florería Lizeth' abajo. Cuadrado 1:1. Todo el texto en español."},
        # Fase 5: DESEO — la entrega y la experiencia
        {"n": 5, "title": "Entregamos emociones", "prompt": "Fotografía aspiracional de florería. Ramo grande y lujoso de rosas fucsia, lilies rosados, gypsophila y eucalipto envuelto en papel elegante con listón, sostenido como para entregar, muro verde con espejo de mosaico plateado al fondo. Luz dorada cálida. Texto overlay script blanco grande arriba: 'Entregamos a domicilio en todo Nogales'. Subtexto sans-serif rosa: 'Tú pides, nosotros sorprendemos'. Logo 'Florería Lizeth' abajo. Cuadrado 1:1. Todo el texto en español."},
        # Fase 6: INTENCIÓN — urgencia / temporada
        {"n": 6, "title": "Aparta el tuyo", "prompt": "Post promocional de florería. Fondo de muro verde con ramo de rosas fucsia y lilies vibrante a un lado, espejo de mosaico plateado. Titular bold blanco extra grande arriba: 'LAS FECHAS ESPECIALES SE AGOTAN'. Subtexto script rosa: 'Aparta tu arreglo con anticipación'. Sello circular rosa y dorado: 'CUPO LIMITADO'. Ícono de WhatsApp verde. Logo 'Florería Lizeth' abajo. NO inventes números de teléfono. Cuadrado 1:1. Todo el texto en español."},
        # Fase 7: ACCIÓN — cómo ordenar
        {"n": 7, "title": "Pide el tuyo hoy", "prompt": "Post de llamada a la acción de florería. Fondo limpio con muro verde suave y un ramo de rosas fucsia y lilies a la derecha, espejo de mosaico plateado. Texto bold blanco grande centrado: 'ORDENA TU RAMO HOY'. Subtexto script rosa: 'Flores frescas · Entrega a domicilio · Diseños personalizados'. Ícono de WhatsApp verde grande centrado. Logo 'Florería Lizeth' abajo. NO inventes números de teléfono ni direcciones. Cuadrado 1:1. Todo el texto en español."},
    ]},
    {"id": "texana", "name": "La Texana", "posts": [
        # Fase 1: CONCIENCIA — despertar el antojo (hero shot costillas)
        {"n": 1, "title": "Fall off the bone", "prompt": "Social media post square 1:1 for La Texana BBQ restaurant. Food photography: individual BBQ pork ribs (separate bone-in rib pieces, NOT an intact rack — ribs are cut and portioned individually showing exposed bone tips), glazed with abundant dark shiny BBQ sauce, grilled corn, and purple-white coleslaw, served in an open white styrofoam clamshell container with white paper liner, on dark wood surface. Very dark background with large soft bokeh circles in purple/magenta and cyan/teal, plus warm amber light below. Warm side lighting makes the sauce glisten. TEXT LAYOUT — all text centered horizontally, fully inside the frame with generous padding from all edges: TOP AREA centered: line 1 in heavy bold condensed distressed western typeface, pure white with black outline, large size: 'PAQUETE 1' — line 2 in clean regular amber/gold typeface, medium size: 'Costillas · Elote · Ensalada de Col'. BOTTOM CENTER area: oval badge logo with thick black border and cream interior — top arch bold serif black text 'LA TEXANA', center black silhouette of a running boar facing right flanked by one five-pointed star on each side, bottom arch bold serif black text 'Y SUS COSTILLAS', tiny text 'EST 2017' left and 'Nogales Sonora' right — logo fully visible, not touching any edge. WhatsApp icon + '631 187 0340' in small white text below the logo. Square 1:1."},
        # Fase 2: INTERÉS — mostrar el proceso real en horno
        {"n": 2, "title": "Horno real", "prompt": "Social media post square 1:1 for La Texana BBQ restaurant. Dramatic cooking process photo: large closed electric convection oven (rotisserie-style, no open fire, no gas, no flames whatsoever) viewed from the front, glass door showing individual bone-in rib pieces (NOT a full rack — separate portioned ribs) resting on metal racks inside, glowing with warm amber radiant heat from the electric heating elements — the glow comes from the oven walls, not from flames. Steam and rendered fat dripping. Very dark background with bokeh orbs in purple/magenta and cyan/teal plus amber glints. TEXT LAYOUT — all text centered horizontally, fully inside the frame with generous padding from all edges: TOP AREA centered: line 1 heavy bold condensed distressed western typeface, pure white with black outline, large size: 'HORNO REAL.' — line 2 clean regular amber/gold typeface: 'Sin trucos. Sin atajos.' BOTTOM CENTER: oval badge logo with thick black border and cream interior — top arch bold serif black 'LA TEXANA', center black silhouette of a running boar facing right with one five-pointed star on each side, bottom arch bold serif black 'Y SUS COSTILLAS', tiny text 'EST 2017' left and 'Nogales Sonora' right — logo fully visible, not touching any edge. '631 187 0340' small white text below logo. Square 1:1."},
        # Fase 3: CONSIDERACIÓN — mostrar la calidad
        {"n": 3, "title": "El pull", "prompt": "Social media post square 1:1 for La Texana BBQ restaurant. Dramatic macro photo: a BBQ rib being pulled apart from the bone, revealing tender juicy meat fibers with steam rising, dark shiny BBQ sauce dripping. The meat is the hero, centered in the frame. Very dark background with bokeh orbs in purple/magenta and cyan/teal plus warm amber. Intense side lighting makes the sauce shine and highlights the juiciness. TEXT LAYOUT — all text centered horizontally, fully inside the frame with generous padding: TOP AREA centered: line 1 heavy bold condensed distressed western typeface, pure white with black outline, large: 'ASÍ DE TIERNA.' — line 2 clean regular amber/gold: 'Cae sola del hueso.' BOTTOM CENTER: oval badge logo with thick black border and cream interior — top arch bold serif black 'LA TEXANA', center black silhouette of a running boar facing right with one five-pointed star on each side, bottom arch bold serif black 'Y SUS COSTILLAS', tiny text 'EST 2017' left and 'Nogales Sonora' right — logo fully visible, not touching any edge. '631 187 0340' small white text below logo. Square 1:1."},
        # Fase 4: CONFIANZA — testimonio de clientes
        {"n": 4, "title": "5 estrellas", "prompt": "Social media testimonial post square 1:1 for La Texana BBQ restaurant. Very dark nearly black background with soft bokeh orbs in purple/magenta and cyan/teal plus warm amber light. TEXT LAYOUT — all elements centered horizontally, fully inside the frame with generous padding from all edges: TOP AREA: five gold stars in a row, medium size, centered. Below: quote in white bold italic serif, medium size, centered, max 2 lines: '\"Las mejores costillas de Nogales. Siempre regreso.\"' Below: name in regular amber/gold: '— Cliente frecuente, Nogales Sonora'. Small BBQ rib icon as decorative element. BOTTOM CENTER: oval badge logo with thick black border and cream interior — top arch bold serif black 'LA TEXANA', center black silhouette of a running boar facing right with one five-pointed star on each side, bottom arch bold serif black 'Y SUS COSTILLAS', tiny text 'EST 2017' left and 'Nogales Sonora' right — logo fully visible, not touching any edge. '631 187 0340' small white text below logo. Square 1:1."},
        # Fase 5: DESEO — la experiencia completa del festín
        {"n": 5, "title": "La mesa completa", "prompt": "Social media post square 1:1 for La Texana BBQ restaurant. Overhead flat lay shot: ONE single open white styrofoam clamshell container (like a takeout box opened flat, one unified piece) placed on dark wood surface, with three compartments inside: the large main compartment holds individual BBQ bone-in rib pieces (separate portioned ribs, NOT a full intact rack — each rib is a separate cut piece showing exposed bone ends) glazed in dark shiny sauce, one smaller compartment holds a grilled corn cob, and another smaller compartment holds purple-white coleslaw. Artisan wedge fries also inside the container. The container is ONE piece, not separate plates. Perimeter bokeh of purple/magenta and cyan/teal orbs plus warm amber light. TEXT LAYOUT — all text centered horizontally, fully inside the frame with generous padding: TOP AREA centered: line 1 heavy bold condensed distressed western typeface, pure white with black outline, large: 'PAQUETE FAMILIAR' — line 2 clean regular amber/gold: 'Costillas + guarniciones'. BOTTOM CENTER: oval badge logo with thick black border and cream interior — top arch bold serif black 'LA TEXANA', center black silhouette of a running boar facing right with one five-pointed star on each side, bottom arch bold serif black 'Y SUS COSTILLAS', tiny text 'EST 2017' left and 'Nogales Sonora' right — logo fully visible, not touching any edge. '631 187 0340' small white text below logo. Square 1:1."},
        # Fase 6: INTENCIÓN — FOMO del restaurante lleno
        {"n": 6, "title": "El que sí ha ido sabe", "prompt": "Social media post square 1:1 for La Texana BBQ restaurant. Interior restaurant photo during busy hours: dark vibrant atmosphere, tables with diners enjoying food slightly blurred in background, styrofoam containers with ribs visible on tables, bokeh orbs in purple/magenta and cyan/teal in background, warm dramatic amber lighting. TEXT LAYOUT — all text centered horizontally, fully inside the frame with generous padding: TOP AREA centered: line 1 heavy bold condensed distressed western typeface, pure white with black outline, large: '¿YA FUISTE?' — line 2 clean regular amber/gold: 'El que sí ha ido ya sabe.' BOTTOM CENTER: oval badge logo with thick black border and cream interior — top arch bold serif black 'LA TEXANA', center black silhouette of a running boar facing right with one five-pointed star on each side, bottom arch bold serif black 'Y SUS COSTILLAS', tiny text 'EST 2017' left and 'Nogales Sonora' right — logo fully visible, not touching any edge. '631 187 0340' small white text below logo. Square 1:1."},
        # Fase 7: ACCIÓN — reservar antes de que se llene
        {"n": 7, "title": "Los viernes se llenan", "prompt": "Social media CTA post square 1:1 for La Texana BBQ restaurant. Pure dark nearly black background with soft symmetrical bokeh orbs in purple/magenta and cyan/teal, warm amber glints at bottom. No food photo — typography and logo only. TEXT LAYOUT — all elements centered horizontally, fully inside the frame with generous padding from all edges: CENTER AREA: line 1 heavy bold condensed distressed western typeface, pure white with black outline, very large: '¿YA TIENES' — line 2 same typeface very large: 'TU MESA?' — below in clean regular amber/gold medium: 'Los viernes se llenan rápido.' — below WhatsApp green icon + bold white '631 187 0340'. BOTTOM CENTER: oval badge logo with thick black border and cream interior — top arch bold serif black 'LA TEXANA', center black silhouette of a running boar facing right with one five-pointed star on each side, bottom arch bold serif black 'Y SUS COSTILLAS', tiny text 'EST 2017' left and 'Nogales Sonora' right — logo fully visible, not touching any edge. Square 1:1."},
    ]},
    {"id": "decoracake", "name": "Decoracake", "posts": [
        # ref_1 = DAMARI esencia cereza | ref_2 = Pillsbury Yellow | ref_3 = Pillsbury Strawberry
        # ref_4 = Betty Crocker Choc Fudge | ref_5 = Betty Crocker French Vanilla | ref_6 = Betty Crocker Red Velvet
        # ref_7/8 = Topper Mi Graduación + perlas + sprinkles | ref_9-12 = Toppers Happy Birthday dorados
        # ref_13/14 = Pistola rociadora morada + polvos glitter luster dust
        # NOTA: productos/conceptos rotados para NO repetir los diseños ya generados
        # (ver Decoracake/ Lunes-Domingo: cajas Betty Crocker/Pillsbury, topper graduación, perlas).
        # Fase 1: CONCIENCIA — el saborizante como diferenciador (héroe: esencia)
        {"n": 1, "title": "El secreto del sabor", "prompt": "Dramatic close-up product photography for Decoracake baking supply store. Hero: a dark amber glass bottle of DAMARI flavoring essence with white cap and blue/pink label, standing on a clean white marble surface with a few fresh strawberries and a scatter of sugar beside it. Warm side lighting, dreamy soft pink bokeh background. Text overlay bold hot pink sans-serif centered at top: 'EL SECRETO ESTÁ EN EL SABOR'. Subtitle smaller black: 'Unas gotas cambian todo tu pastel.' Small pink logo 'Decoracake' bottom center. Square 1:1. Keep the product look faithful to the reference style; do not copy any text from references."},
        # Fase 2: INTERÉS — abundancia de la tienda (héroe: muro de producto, NO una caja)
        {"n": 2, "title": "Todo en un solo lugar", "prompt": "Editorial wide-angle photography for Decoracake baking supply store. Hero: a vibrant pink display wall packed with hanging bags of baking supplies — sprinkles, pearls, glitters, piping tips, molds — softly out of focus to create a rich abundant texture, with one organized shelf of products in sharp focus in the foreground. Bright cheerful lighting, signature hot-pink palette. Text overlay bold white sans-serif with pink outline centered at top: 'TODO PARA REPOSTERÍA EN UN SOLO LUGAR'. Subtitle smaller white: 'Más de 500 insumos disponibles.' Small pink logo 'Decoracake' bottom center. Square 1:1. Do not copy any text from references."},
        # Fase 3: CONSIDERACIÓN — herramienta de decoración (héroe: pistola + luster dust)
        {"n": 3, "title": "Decora como profesional", "prompt": "Clean product photography for Decoracake baking supply store. Hero: a purple cake airbrush spray gun next to small jars of metallic luster dust powders (gold, rose, blue) arranged on a clean white surface, with a partially airbrushed mini cake showing a shimmering gold finish beside them. Soft studio lighting, soft pink bokeh background. Text overlay bold hot pink centered at top: 'DECORA COMO PROFESIONAL'. Subtitle smaller black: 'Aerógrafo · Luster dust · Acabado brillante.' Small pink text bottom: 'Decoracake — insumos para repostería'. Square 1:1. Do not copy any text from references."},
        # Fase 4: CONFIANZA — pastel terminado + testimonio (héroe: pastel decorado, NO caja)
        {"n": 4, "title": "Resultados que enamoran", "prompt": "Warm lifestyle photography for Decoracake baking supply store. Hero: a beautifully decorated homemade layer cake with smooth buttercream, gold pearl accents and a delicate topper, on a cake stand with soft natural light. Soft pink bokeh background. Five gold stars centered above. Text overlay bold hot pink at top centered: 'HECHO EN CASA, CON INSUMOS DECORACAKE'. Subtitle black italic: 'Quedó hermoso y delicioso. Volveré por más. — Mariana R.' Small pink text bottom: 'Decoracake'. Square 1:1. Do not copy any text from references."},
        # Fase 5: DESEO — detalle macro de decoraciones (héroe: perlas/sprinkles macro)
        {"n": 5, "title": "Los detalles enamoran", "prompt": "Dramatic macro product photography for Decoracake baking supply store. Hero: an extreme close-up of glossy gold pearl balls, edible glitter and colorful sprinkles cascading over a slice of frosted cake, sparkling under warm directional light, shallow depth of field. Soft pink bokeh background. Text overlay bold hot pink centered at top: 'LOS DETALLES LO CAMBIAN TODO'. Subtitle smaller black: 'Perlas · Glitters comestibles · Sprinkles.' Small pink text bottom: 'Decoracake — insumos para repostería'. Square 1:1. Do not copy any text from references."},
        # Fase 6: INTENCIÓN — urgencia de temporada (héroe: topper graduación)
        {"n": 6, "title": "Temporada de graduaciones", "prompt": "Urgency seasonal product post for Decoracake baking supply store. Hero: an elegant gold-glitter acrylic graduation cake topper that reads 'Mi Graduación', standing upright on a clean white surface with a small graduation cap decoration, festive but clean. Soft pink bokeh background. Bold pink circular badge overlaid top-right: '¡TEMPORADA!'. Text overlay bold hot pink centered: 'TEMPORADA DE GRADUACIONES'. Subtitle black: 'Aparta tus toppers antes de que se agoten.' Small pink text: 'Decoracake'. Square 1:1. Do not copy any text from references."},
        # Fase 7: ACCIÓN — CTA con kit de inicio (héroe: surtido distinto + WhatsApp)
        {"n": 7, "title": "Pide tu kit hoy", "prompt": "Clean flat lay photography for Decoracake baking supply store. Hero: a tidy starter kit arranged on a white surface — one DAMARI essence bottle, a small bag of sprinkles, a set of piping tips and a single elegant cake topper, neatly composed with generous white space. Soft top-down studio lighting, soft pink bokeh edges. Text overlay bold hot pink centered at top: 'ARMA TU KIT Y PIDE HOY'. Subtitle black: 'Te lo preparamos listo para recoger.' Green WhatsApp icon + small black text: 'Pide por WhatsApp'. Small pink logo 'Decoracake' bottom. NO inventes números de teléfono. Square 1:1. Do not copy any text from references."},
    ]},
    {"id": "davidinmobiliaria", "name": "David Inmobiliaria", "posts": [
        # Fase 1: CONCIENCIA — la oportunidad de invertir en tierra
        {"n": 1, "title": "La inversión que llevas años buscando", "prompt": "Sobre la fotografía del terreno de referencia, integra un render CGI fotorrealista de una casa habitación moderna de dos plantas que encaje naturalmente en el espacio vacío visible. Conserva el cielo real, la calle y el entorno. Overlay de texto en banner blanco parte inferior: tipografía sans-serif bold azul marino oscuro 'TERRENO EN VENTA · Nogales, Sonora'. Texto pequeño azul: 'David Vega · 624 267 39 17'. Sin precios. Cuadrado 1:1."},
        # Fase 2: INTERÉS — por qué invertir en lotes ahora
        {"n": 2, "title": "Por qué el terreno no pierde valor", "prompt": "Sobre la fotografía del terreno de referencia con overlay oscuro semitransparente. Tres puntos bold blancos con íconos dorados superpuestos sobre la imagen: 'PLUSVALÍA GARANTIZADA · PROPIEDAD QUE NO SE DEPRECIA · CONSTRUYE CUANDO QUIERAS'. Titular bold blanco grande arriba: '¿POR QUÉ INVERTIR EN ESTE TERRENO?'. Sin precios. Texto pequeño inferior: 'David Vega · 624 267 39 17'. Cuadrado 1:1."},
        # Fase 3: CONSIDERACIÓN — listing de propiedades disponibles
        {"n": 3, "title": "Lotes disponibles ahora", "prompt": "Sobre la fotografía real del terreno de referencia, integra un render CGI fotorrealista de un local comercial moderno que encaje en el espacio vacío visible, respetando la calle, el cielo y el entorno reales. Banner inferior blanco: texto sans-serif bold azul marino 'PROPIEDAD DISPONIBLE · Nogales, Sonora'. Sin precios. Contacto pequeño: 'David Vega · 624 267 39 17'. Cuadrado 1:1."},
        # Fase 4: CONFIANZA — clientes que ya invirtieron
        {"n": 4, "title": "Ya tienen su terreno asegurado", "prompt": "Sobre la fotografía del terreno de referencia, agrega franja semitransparente azul marino en la parte inferior con texto blanco bold italic: '\"La mejor inversión que encontramos en Nogales. La ubicación es perfecta.\" — Familia compradora'. Cinco estrellas doradas sobre la franja. Sin precios. Texto pequeño: 'David Vega · 624 267 39 17'. Cuadrado 1:1."},
        # Fase 5: DESEO — lo que puedes construir en el lote
        {"n": 5, "title": "Imagina lo que puedes construir", "prompt": "Toma la fotografía del terreno de referencia exactamente. Sobre el espacio vacío del terreno, integra un render arquitectónico CGI fotorrealista de alta calidad de una casa moderna con jardín, que encaje naturalmente con el entorno y la calle reales. Efecto de transición: mitad izquierda con terreno tal como está, mitad derecha con el render construido. Texto bold blanco overlay: 'IMAGINA LO QUE PUEDES CONSTRUIR'. Sin precios. Cuadrado 1:1."},
        # Fase 6: INTENCIÓN — urgencia de últimos lotes
        {"n": 6, "title": "Últimos lotes disponibles", "prompt": "Sobre la fotografía del terreno de referencia, agrega overlay de urgencia. Franja semitransparente azul marino en la parte superior con texto bold blanco muy grande: 'ÚLTIMOS LOTES DISPONIBLES'. Pin de ubicación rojo sobre el terreno. Efecto de destello en el área del terreno vacío. Sin precios. Texto inferior: 'David Vega · 624 267 39 17'. Cuadrado 1:1."},
        # Fase 7: ACCIÓN — contacto directo con David
        {"n": 7, "title": "Habla hoy con David", "prompt": "Sobre la fotografía del terreno de referencia con overlay oscuro semitransparente. Círculo vacío con borde dorado centrado (espacio reservado para foto de perfil, sin persona dentro). Texto bold blanco grande: 'DAVID VEGA'. Texto azul claro: 'Asesor Inmobiliario · Nogales, Sonora'. Número bold blanco grande: '624 267 39 17'. Ícono WhatsApp verde. Sin precios. Cuadrado 1:1."},
    ]},
    {"id": "rivasdental", "name": "Rivas Dental Lab", "posts": [
        # Fase 1: CONCIENCIA — el problema de las restauraciones mal hechas
        {"n": 1, "title": "La corona que no encajó", "prompt": "Tarjeta dental premium estilo Rivas Dental Lab. Fondo azul marino oscuro con gradiente azul luminoso. Tag superior izquierda redondeado: 'CASO #1'. Tag superior derecha: 'RIVAS DENTAL LAB'. Título blanco bold muy grande: '¿Corona mal ajustada?'. Subtítulo azul claro: 'Tu paciente lo siente — nosotros lo solucionamos.' Tres filas redondeadas con íconos azules: 'MATERIAL — Porcelana de baja densidad'; 'PROBLEMA — Microfiltraciones y sensibilidad'; 'SOLUCIÓN — Rehacemos la pieza con precisión CAD/CAM'. Botón azul redondeado inferior bold: '★ PRECISIÓN RIVAS'. Footer: 'Nogales, Sonora · Servicio a Dentistas · rivas.lab'. Cuadrado 1:1."},
        # Fase 2: INTERÉS — mostrar la artesanía técnica del laboratorio
        {"n": 2, "title": "Precisión que se ve", "prompt": "Tarjeta dental premium Rivas Dental Lab. Fondo azul marino oscuro con gradiente luminoso. Tag: 'CASO #2 · RIVAS DENTAL LAB'. Título blanco bold grande: 'Incrustación CAD/CAM'. Subtítulo azul claro: 'Disilicato de litio — precisión digital'. Tres filas redondeadas: 'MATERIAL — Disilicato de litio e.max Press'; 'TIEMPO ENTREGA — 3 días hábiles'; 'INDICACIÓN — Sector posterior, alta resistencia'. Botón azul: '★ TECNOLOGÍA CAD/CAM'. Footer: 'Nogales, Sonora · Servicio a Dentistas · rivas.lab'. Cuadrado 1:1."},
        # Fase 3: CONSIDERACIÓN — servicios del laboratorio
        {"n": 3, "title": "Restauraciones que duran", "prompt": "Cuadrícula de servicios Rivas Dental Lab. Fondo azul marino oscuro con gradiente. Tag: 'RIVAS DENTAL LAB'. Título blanco bold grande: 'Nuestros Servicios'. Subtítulo azul: 'Nogales, Sonora — Servicio exclusivo a dentistas'. Cuatro filas redondeadas con íconos: 'CORONAS UNITARIAS'; 'CARILLAS DE PORCELANA'; 'PRÓTESIS PARCIAL / TOTAL'; 'RESTAURACIONES SOBRE IMPLANTES'. Botón azul: '★ CALIDAD GARANTIZADA'. Footer: 'rivas.lab'. Cuadrado 1:1."},
        # Fase 4: CONFIANZA — respaldo de dentistas que confían
        {"n": 4, "title": "Los dentistas que nos eligen", "prompt": "Tarjeta testimonial Rivas Dental Lab. Fondo azul marino oscuro con gradiente. Tag: 'RIVAS DENTAL LAB'. Título azul claro bold: 'Lo que dicen los doctores'. Cita blanca bold italic grande: '\"El ajuste es perfecto. Mis pacientes no necesitan ajustes posteriores. Excelente calidad.\"'. Nombre azul bold: 'Dr. García · Clínica Dental Nogales'. Cinco estrellas azules. Botón azul redondeado: '★ RESEÑA VERIFICADA'. Footer: 'Nogales, Sonora · rivas.lab'. Cuadrado 1:1."},
        # Fase 5: DESEO — la sonrisa perfecta como resultado final
        {"n": 5, "title": "El resultado que importa", "prompt": "Tarjeta de resultado Rivas Dental Lab. Fondo azul marino oscuro. Tag: 'CASO #5 · RIVAS DENTAL LAB'. Título blanco bold grande: 'El resultado que importa'. Subtítulo azul: 'Tu paciente sonríe con confianza'. Fotografía central de sonrisa con restauraciones dentales de apariencia natural. Fila redondeada: 'RESULTADO — Restauraciones 100% naturales, cero ajustes posteriores'. Botón azul: '★ TRANSFORMACIÓN REAL'. Footer: 'Nogales, Sonora · rivas.lab'. Cuadrado 1:1."},
        # Fase 6: INTENCIÓN — tiempos de entrega competitivos
        {"n": 6, "title": "Listo en 5 días hábiles", "prompt": "Tarjeta de entrega rápida Rivas Dental Lab. Fondo azul marino oscuro con gradiente. Tag: 'RIVAS DENTAL LAB'. Número '5' blanco bold gigante centrado. Texto azul bold debajo: 'DÍAS HÁBILES'. Subtítulo azul claro: 'Entrega puntual, sin sacrificar calidad'. Tres filas redondeadas con íconos de paloma azul: 'Ajuste preciso'; 'Color natural'; 'Acabado premium'. Botón azul: '★ PEDIDO SIN DEMORAS'. Footer: 'Nogales, Sonora · rivas.lab'. Cuadrado 1:1."},
        # Fase 7: ACCIÓN — solicitar cotización
        {"n": 7, "title": "Cotiza tu caso hoy", "prompt": "Tarjeta de CTA Rivas Dental Lab. Fondo azul marino oscuro con gradiente. Tag: 'RIVAS DENTAL LAB'. Título blanco bold grande: 'Cotiza tu Caso'. Subtítulo azul: 'Envíanos la prescripción y te respondemos al momento'. Dos filas redondeadas: 'WHATSAPP — número de contacto directo'; 'WEB — rivas.lab'. Botón azul grande redondeado: '★ ENVÍA TU CASO HOY'. Footer: 'Nogales, Sonora · Servicio a Dentistas · rivas.lab'. Cuadrado 1:1."},
    ]},
    {"id": "broquelito", "name": "El Broquelito", "posts": [
        # PRODUCTO REAL: esclava estilo ID mexicana — cadena plana trenzada de plata ancha,
        # placa central ovalada alargada con borde de corte diamante serrado brillante,
        # fondo plateado mate con grabado floral en los laterales de la placa,
        # nombre en letras cursivas doradas realzadas al centro de la placa.
        # También disponible en versión totalmente dorada.
        # Fase 1: CONCIENCIA — la esclava genérica que no dice nada de ti
        {"n": 1, "title": "No todas las esclavas son iguales", "prompt": "Post de joyería premium para El Broquelito. Cuadrado 1:1. La esclava de referencia es una esclava ID mexicana artesanal: cadena plana trenzada de plata, placa ovalada alargada con borde de corte diamante serrado, grabado floral plateado en los laterales de la placa, nombre en letras cursivas doradas realzadas al centro. Composición: fondo partido — mitad izquierda blanco apagado con esclavas lisas genéricas apiladas sin orden; mitad derecha negro profundo con la esclava ID de referencia sobre terciopelo negro, iluminación lateral cálida estrecha que hace brillar el borde de corte diamante y las letras doradas del nombre. Texto overlay bold blanco parte superior centrado: 'NO TODAS LAS ESCLAVAS SON IGUALES'. Texto dorado cursiva debajo: 'La tuya merece decir tu nombre.' Logo EL BROQUELITO esquina inferior derecha: diamante estilizado dorado con corona, bold dorado 'EL BROQUELITO', pequeño '— JOYERÍA PERSONALIZADA —'. Cuadrado 1:1."},
        # Fase 2: INTERÉS — el proceso artesanal del grabado
        {"n": 2, "title": "Grabada a mano, pieza por pieza", "prompt": "Post de proceso artesanal para El Broquelito. Cuadrado 1:1. La esclava de referencia es una esclava ID mexicana artesanal: cadena plana trenzada de plata, placa ovalada alargada con borde de corte diamante serrado, grabado floral en los laterales, letras cursivas doradas realzadas al centro de la placa. Composición: primer plano dramático de manos de artesano sosteniendo la esclava ID de referencia sobre superficie oscura de taller, buril apoyado sobre la placa en el punto de grabado, luz lateral cálida desde la izquierda resaltando el brillo del borde serrado y las letras doradas, profundidad de campo mínima con la placa perfectamente nítida y el fondo de taller completamente difuminado. Texto overlay bold blanco parte superior: 'GRABADA A MANO.' Texto dorado cursiva: 'Pieza por pieza, solo para ti.' Logo EL BROQUELITO esquina inferior derecha: diamante dorado con corona, bold dorado 'EL BROQUELITO', pequeño '— JOYERÍA PERSONALIZADA —'. Cuadrado 1:1."},
        # Fase 3: CONSIDERACIÓN — la colección disponible
        {"n": 3, "title": "Encuentra la tuya", "prompt": "Post de colección para El Broquelito. Cuadrado 1:1. La esclava de referencia es una esclava ID mexicana artesanal: cadena plana trenzada de plata, placa ovalada alargada con borde de corte diamante serrado, grabado floral en los laterales, letras cursivas doradas realzadas. Composición: flat lay cenital sobre terciopelo negro — cuatro esclavas ID de referencia dispuestas en abanico ligeramente abierto, cada una con un nombre diferente en la placa, iluminación suave de estudio con foco puntual que resalta el brillo del borde serrado y las letras doradas en cada placa, fondo terciopelo negro absorbiendo la luz. Texto overlay bold blanco parte superior izquierda: 'ENCUENTRA LA TUYA.' Texto dorado cursiva: 'Plata · Oro · Tu nombre.' Logo EL BROQUELITO esquina inferior derecha: diamante dorado con corona, bold dorado 'EL BROQUELITO', pequeño '— JOYERÍA PERSONALIZADA —'. Cuadrado 1:1."},
        # Fase 4: CONFIANZA — la pieza puesta en la muñeca
        {"n": 4, "title": "Las que ya la llevan puesta", "prompt": "Post lifestyle para El Broquelito. Cuadrado 1:1. La esclava de referencia es una esclava ID mexicana artesanal: cadena plana trenzada de plata, placa ovalada alargada con borde de corte diamante serrado, grabado floral en los laterales, letras cursivas doradas realzadas. Composición: primer plano de muñeca femenina con la esclava ID de referencia puesta, la placa al centro de la muñeca con el nombre visible y nítido, mano descansando suavemente sobre mármol negro, luz de tira estrecha desde arriba que crea un destello brillante sobre el borde serrado de la placa y las letras doradas, bokeh suave oscuro de fondo. Texto overlay bold blanco parte superior: 'ELLAS YA TIENEN LA SUYA.' Texto dorado cursiva pequeño: '¿Y tú?' Logo EL BROQUELITO esquina inferior derecha: diamante dorado con corona, bold dorado 'EL BROQUELITO', pequeño '— JOYERÍA PERSONALIZADA —'. Cuadrado 1:1."},
        # Fase 5: DESEO — personalización total con tu nombre
        {"n": 5, "title": "La tuya, solo tuya", "prompt": "Post macro de producto para El Broquelito. Cuadrado 1:1. La esclava de referencia es una esclava ID mexicana artesanal: cadena plana trenzada de plata, placa ovalada alargada con borde de corte diamante serrado, grabado floral en los laterales, letras cursivas doradas realzadas al centro. Composición: macro extremo de la placa de la esclava ID centrada y ligeramente angulada sobre terciopelo negro, una sola luz de tira estrecha desde arriba crea un destello brillante a lo largo del borde de corte diamante mientras las letras doradas cursivas brillan en primer plano, profundidad de campo ultra reducida con el nombre dorado perfectamente nítido y la cadena trenzada disolviéndose en bokeh suave a ambos lados. Texto overlay bold blanco parte superior: 'LA TUYA.' Texto dorado cursiva: 'Solo tuya. Con tu nombre.' Logo EL BROQUELITO esquina inferior derecha: diamante dorado con corona, bold dorado 'EL BROQUELITO', pequeño '— JOYERÍA PERSONALIZADA —'. Cuadrado 1:1."},
        # Fase 6: INTENCIÓN — cupos limitados
        {"n": 6, "title": "Cupos limitados esta semana", "prompt": "Post de urgencia para El Broquelito. Cuadrado 1:1. La esclava de referencia es una esclava ID mexicana artesanal: cadena plana trenzada de plata, placa ovalada alargada con borde de corte diamante serrado, grabado floral en los laterales, letras cursivas doradas realzadas. Composición: tres esclavas ID de referencia con distintos nombres colocadas en paralelo, ligeramente escalonadas, sobre piedra pizarra oscura, luz puntual cenital dramática creando destellos brillantes sobre cada borde serrado y letras doradas, sombras largas y profundas entre ellas, ambiente minimalista y exclusivo. Sello circular dorado en esquina superior derecha con texto bold negro: '¡POCAS PIEZAS!'. Texto overlay bold blanco muy grande centrado: 'CUPOS LIMITADOS.' Texto dorado cursiva: 'Esta semana: pocos lugares.' Logo EL BROQUELITO esquina inferior derecha: diamante dorado con corona, bold dorado 'EL BROQUELITO', pequeño '— JOYERÍA PERSONALIZADA —'. Cuadrado 1:1."},
        # Fase 7: ACCIÓN — pedir por WhatsApp
        {"n": 7, "title": "Pide la tuya hoy", "prompt": "Post de llamada a la acción para El Broquelito. Cuadrado 1:1. La esclava de referencia es una esclava ID mexicana artesanal: cadena plana trenzada de plata, placa ovalada alargada con borde de corte diamante serrado, grabado floral en los laterales, letras cursivas doradas realzadas. Composición: esclava ID de referencia centrada y apoyada de frente sobre superficie de cuero negro oscuro contra fondo negro puro, iluminada por dos luces rim simétricas y cálidas desde ambos lados creando un halo de destellos a lo largo del borde serrado y las letras doradas, ambiente de vitrina de joyería exclusiva, toda la placa y el nombre completamente visibles y nítidos. Texto overlay bold blanco muy grande parte superior centrado: 'HAZ TU PEDIDO HOY.' Texto dorado cursiva: 'Escríbenos por WhatsApp.' Ícono grande de WhatsApp verde centrado. Logo EL BROQUELITO esquina inferior derecha: diamante dorado con corona, bold dorado 'EL BROQUELITO', pequeño '— JOYERÍA PERSONALIZADA —'. Cuadrado 1:1."},
    ]},
]

FONT_BOLD   = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REGULAR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_SERIF_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"

GOLD   = (212, 175, 55)
WHITE  = (255, 255, 255)
DARK   = (6, 14, 26)
GREEN  = (46, 204, 113)
RED    = (231, 76, 60)
LBLUE  = (100, 160, 220)

# Text data for each Elizabeth post (Python renders all text)
ELIZABETH_TEXT = {
    1: {
        "layout": "two_boxes",
        "title": "¿CUÁNTOS DOCUMENTOS\nNECESITAS PARA TU CRÉDITO?",
        "highlight": "¡SOLO 2!",
        "items": ["01  INE VIGENTE", "02  COMPROBANTE\n     DE PENSIÓN IMSS"],
    },
    2: {
        "layout": "table",
        "title": "¿CUÁNTO PAGARÍAS\nAL MES?",
        "subtitle": "Sin letra chica. Sin sorpresas.",
        "table_head": ["MONTO", "PLAZO", "MENSUAL"],
        "table_rows": [
            ("$50,000",  "48 meses", "$1,533"),
            ("$100,000", "60 meses", "$3,067"),
            ("$200,000", "60 meses", "$4,890"),
            ("$400,000", "60 meses", "$8,200"),
        ],
    },
    3: {
        "layout": "checklist",
        "title": "¡TRAMITA SIN\nSALIR DE CASA!",
        "subtitle": "Sin citas. Sin filas. Sin perder tu día.",
        "checklist": [
            "ASESORÍA POR WHATSAPP",
            "DOCUMENTOS POR FOTO",
            "DEPÓSITO EN 24-48 HRS",
            "SIN IR AL BANCO",
        ],
        "seal": "¡ES ASÍ\nDE FÁCIL!",
    },
    4: {
        "layout": "testimonial",
        "title": "¿QUÉ DICEN\nNUESTROS CLIENTES?",
        "quote": '"Me depositaron en menos de\n24 horas. Pensé que era\ncomplicado y fue sencillo."',
        "author": "— José M., jubilado IMSS Nogales",
        "stars": 5,
    },
    5: {
        "layout": "checklist",
        "title": "¿QUÉ HARÍAS CON\nEFECTIVO HOY?",
        "subtitle": "Tu pensión IMSS puede ser\ntu garantía de crédito.",
        "checklist": [
            "Remodelar tu casa",
            "Apoyar a tus hijos",
            "Cubrir gastos médicos",
            "Empezar un negocio",
        ],
    },
    6: {
        "layout": "cta_box",
        "title": "¡NUNCA ES TARDE\nPARA EMPEZAR!",
        "subtitle": "Pero hoy puede ser el día\nque cambie todo.",
        "box": "SOLICITA TU CRÉDITO HOY\nRESPUESTA EL MISMO DÍA",
    },
    7: {
        "layout": "cta_phone",
        "big": "10\nMINUTOS",
        "subtitle": "¿Tienes tu INE y comprobante\nde pensión? Escríbeme ahora.",
        "phone": "6311831599",
    },
}


def _fnt(path, size):
    from PIL import ImageFont
    return ImageFont.truetype(path, size)


def _draw_rounded_rect(draw, xy, radius, fill, outline=None, outline_width=2):
    from PIL import ImageDraw
    x0, y0, x1, y1 = xy
    draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=fill,
                           outline=outline, width=outline_width)


def _text_w(draw, text, font):
    return draw.textlength(text, font=font)


def render_elizabeth_text(img_b64, post_n):
    """Renders professional text overlay for Elizabeth posts."""
    from PIL import ImageFont, ImageDraw

    data = base64.b64decode(img_b64)
    img = Image.open(io.BytesIO(data)).convert("RGBA")
    W, H = img.size  # 1024x1024

    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Layout zones
    LEFT_MARGIN = 415   # text starts after Elizabeth
    RIGHT_MARGIN = W - 20
    TEXT_W = RIGHT_MARGIN - LEFT_MARGIN
    cx = LEFT_MARGIN + TEXT_W // 2  # center of text area

    post_data = ELIZABETH_TEXT.get(post_n, {})
    layout = post_data.get("layout", "checklist")

    # ── HEADER: Inbursa logo area (top, full width, centered) ────────────────
    logo_y = 18
    # Cross/windmill shape approximation
    cross_cx, cross_cy, arm = cx, logo_y + 22, 16
    pts = []
    import math
    for i in range(4):
        angle = math.radians(i * 90 - 45)
        pts += [
            (cross_cx + int(arm * 0.35 * math.cos(angle - 0.5)),
             cross_cy + int(arm * 0.35 * math.sin(angle - 0.5))),
            (cross_cx + int(arm * math.cos(angle)),
             cross_cy + int(arm * math.sin(angle))),
            (cross_cx + int(arm * 0.35 * math.cos(angle + 0.5)),
             cross_cy + int(arm * 0.35 * math.sin(angle + 0.5))),
        ]
    draw.polygon(pts, fill=GOLD)
    draw.ellipse([cross_cx - 5, cross_cy - 5, cross_cx + 5, cross_cy + 5], fill=GOLD)

    fnt_logo = _fnt(FONT_BOLD, 22)
    fnt_sub  = _fnt(FONT_REGULAR, 13)
    draw.text((cx, logo_y + 46), "INBURSA", font=fnt_logo, fill=GOLD, anchor="mm")
    draw.text((cx, logo_y + 64), "Asesora Financiera", font=fnt_sub, fill=WHITE, anchor="mm")

    # Divider
    div_y = logo_y + 76
    draw.line([(LEFT_MARGIN, div_y), (RIGHT_MARGIN, div_y)], fill=GOLD, width=1)

    content_y = div_y + 14

    # ── CONTENT by layout ────────────────────────────────────────────────────
    if layout == "two_boxes":
        fnt_title = _fnt(FONT_BOLD, 26)
        fnt_hi    = _fnt(FONT_BOLD, 52)
        fnt_item  = _fnt(FONT_BOLD, 18)

        # Title
        for line in post_data["title"].split("\n"):
            draw.text((cx, content_y), line, font=fnt_title, fill=WHITE, anchor="mm")
            content_y += 32
        content_y += 6

        # Highlight
        draw.text((cx, content_y + 26), post_data["highlight"], font=fnt_hi, fill=GOLD, anchor="mm")
        content_y += 72

        # Two boxes
        box_h = 100
        pad = 8
        bx0 = LEFT_MARGIN + pad
        bmid = LEFT_MARGIN + TEXT_W // 2 - pad // 2
        bx1 = RIGHT_MARGIN - pad

        for i, item_text in enumerate(post_data["items"]):
            bx_left  = bx0 if i == 0 else bmid + pad
            bx_right = bmid if i == 0 else bx1
            _draw_rounded_rect(draw, [bx_left, content_y, bx_right, content_y + box_h],
                               8, fill=(10, 30, 60, 200), outline=GOLD)
            lines = item_text.split("\n")
            ly = content_y + box_h // 2 - (len(lines) * 20) // 2
            for ln in lines:
                draw.text(((bx_left + bx_right) // 2, ly), ln,
                          font=fnt_item, fill=WHITE, anchor="mm")
                ly += 24
        content_y += box_h + 14

    elif layout == "table":
        fnt_title = _fnt(FONT_BOLD, 28)
        fnt_sub   = _fnt(FONT_REGULAR, 15)
        fnt_head  = _fnt(FONT_BOLD, 14)
        fnt_cell  = _fnt(FONT_REGULAR, 15)

        for line in post_data["title"].split("\n"):
            draw.text((cx, content_y), line, font=fnt_title, fill=WHITE, anchor="mm")
            content_y += 34
        draw.text((cx, content_y), post_data["subtitle"], font=fnt_sub,
                  fill=GOLD, anchor="mm")
        content_y += 28

        # Table
        cols = [TEXT_W * p // 100 for p in [35, 35, 30]]
        col_x = [LEFT_MARGIN]
        for c in cols[:-1]:
            col_x.append(col_x[-1] + c)
        row_h = 36
        head = post_data["table_head"]
        rows = post_data["table_rows"]
        total_h = row_h * (len(rows) + 1)
        _draw_rounded_rect(draw, [LEFT_MARGIN + 4, content_y,
                                  RIGHT_MARGIN - 4, content_y + total_h],
                           6, fill=(10, 30, 60, 200), outline=GOLD)
        # Header row
        for j, h in enumerate(head):
            tx = col_x[j] + cols[j] // 2
            draw.text((tx, content_y + row_h // 2), h,
                      font=fnt_head, fill=GOLD, anchor="mm")
        draw.line([(LEFT_MARGIN + 4, content_y + row_h),
                   (RIGHT_MARGIN - 4, content_y + row_h)], fill=GOLD, width=1)
        for i, row in enumerate(rows):
            ry = content_y + row_h * (i + 1)
            for j, cell in enumerate(row):
                tx = col_x[j] + cols[j] // 2
                clr = GOLD if j == 2 else WHITE
                draw.text((tx, ry + row_h // 2), cell,
                          font=fnt_cell, fill=clr, anchor="mm")
            if i < len(rows) - 1:
                draw.line([(LEFT_MARGIN + 4, ry + row_h),
                           (RIGHT_MARGIN - 4, ry + row_h)],
                          fill=(40, 60, 90, 180), width=1)
        content_y += total_h + 10

    elif layout == "checklist":
        fnt_title = _fnt(FONT_BOLD, 28)
        fnt_sub   = _fnt(FONT_REGULAR, 15)
        fnt_item  = _fnt(FONT_BOLD, 16)

        for line in post_data["title"].split("\n"):
            draw.text((cx, content_y), line, font=fnt_title, fill=WHITE, anchor="mm")
            content_y += 34
        if post_data.get("subtitle"):
            draw.text((cx, content_y), post_data["subtitle"].replace("\n", " "),
                      font=fnt_sub, fill=GOLD, anchor="mm")
            content_y += 24
        content_y += 8

        item_h = 46
        for item in post_data["checklist"]:
            _draw_rounded_rect(draw,
                [LEFT_MARGIN + 4, content_y, RIGHT_MARGIN - 4, content_y + item_h],
                8, fill=(10, 30, 60, 200), outline=(30, 60, 100))
            # Check circle
            draw.ellipse([LEFT_MARGIN + 12, content_y + 10,
                          LEFT_MARGIN + 32, content_y + 30],
                         fill=GREEN)
            draw.text((LEFT_MARGIN + 22, content_y + 20), "✓",
                      font=_fnt(FONT_BOLD, 14), fill=WHITE, anchor="mm")
            draw.text((LEFT_MARGIN + 40, content_y + item_h // 2), item,
                      font=fnt_item, fill=WHITE, anchor="lm")
            content_y += item_h + 6

        if post_data.get("seal"):
            content_y += 8
            seal_r = 48
            draw.ellipse([cx - seal_r, content_y, cx + seal_r, content_y + seal_r * 2],
                         fill=GOLD, outline=WHITE, width=2)
            for k, ln in enumerate(post_data["seal"].split("\n")):
                draw.text((cx, content_y + seal_r - 10 + k * 20), ln,
                          font=_fnt(FONT_BOLD, 15), fill=DARK, anchor="mm")
            content_y += seal_r * 2 + 8

    elif layout == "testimonial":
        fnt_title = _fnt(FONT_BOLD, 26)
        fnt_quote = _fnt(FONT_SERIF_BOLD, 16)
        fnt_name  = _fnt(FONT_REGULAR, 14)

        for line in post_data["title"].split("\n"):
            draw.text((cx, content_y), line, font=fnt_title, fill=WHITE, anchor="mm")
            content_y += 32
        content_y += 14

        # Quote box
        quote_lines = post_data["quote"].split("\n")
        box_h = len(quote_lines) * 24 + 40
        _draw_rounded_rect(draw,
            [LEFT_MARGIN + 4, content_y, RIGHT_MARGIN - 4, content_y + box_h],
            10, fill=(10, 30, 60, 200), outline=GOLD)
        draw.text((cx, content_y + 18), "““", font=_fnt(FONT_SERIF_BOLD, 28),
                  fill=GOLD, anchor="mm")
        qy = content_y + 34
        for ln in quote_lines:
            draw.text((cx, qy), ln, font=fnt_quote, fill=WHITE, anchor="mm")
            qy += 24
        content_y += box_h + 10

        draw.text((cx, content_y), post_data["author"],
                  font=fnt_name, fill=GOLD, anchor="mm")
        content_y += 24

        stars = "★" * post_data.get("stars", 5)
        draw.text((cx, content_y), stars, font=_fnt(FONT_BOLD, 22),
                  fill=GOLD, anchor="mm")
        content_y += 30

    elif layout == "cta_box":
        fnt_title = _fnt(FONT_BOLD, 30)
        fnt_sub   = _fnt(FONT_REGULAR, 16)
        fnt_box   = _fnt(FONT_BOLD, 18)

        for line in post_data["title"].split("\n"):
            draw.text((cx, content_y), line, font=fnt_title, fill=WHITE, anchor="mm")
            content_y += 36
        for line in post_data["subtitle"].split("\n"):
            draw.text((cx, content_y), line, font=fnt_sub, fill=GOLD, anchor="mm")
            content_y += 22
        content_y += 16

        box_lines = post_data["box"].split("\n")
        box_h = len(box_lines) * 34 + 24
        _draw_rounded_rect(draw,
            [LEFT_MARGIN + 16, content_y, RIGHT_MARGIN - 16, content_y + box_h],
            10, fill=GOLD, outline=WHITE, outline_width=2)
        by = content_y + 12
        for ln in box_lines:
            draw.text((cx, by + 17), ln, font=fnt_box, fill=DARK, anchor="mm")
            by += 34
        content_y += box_h + 10

    elif layout == "cta_phone":
        fnt_big  = _fnt(FONT_BOLD, 72)
        fnt_sub  = _fnt(FONT_REGULAR, 17)
        fnt_ph   = _fnt(FONT_BOLD, 36)

        for line in post_data["big"].split("\n"):
            draw.text((cx, content_y + 50), line, font=fnt_big, fill=GOLD, anchor="mm")
            content_y += 82
        content_y += 10
        for line in post_data["subtitle"].split("\n"):
            draw.text((cx, content_y), line, font=fnt_sub, fill=WHITE, anchor="mm")
            content_y += 22
        content_y += 20
        # WhatsApp badge
        badge_h = 56
        _draw_rounded_rect(draw,
            [LEFT_MARGIN + 20, content_y, RIGHT_MARGIN - 20, content_y + badge_h],
            28, fill=GREEN)
        draw.text((cx, content_y + badge_h // 2), "📱 " + post_data["phone"],
                  font=fnt_ph, fill=WHITE, anchor="mm")
        content_y += badge_h + 10

    # ── FOOTER BAR ────────────────────────────────────────────────────────────
    footer_h = 60
    footer_y = H - footer_h
    draw.rectangle([0, footer_y, W, H], fill=(4, 10, 20, 230))
    draw.line([(0, footer_y), (W, footer_y)], fill=GOLD, width=2)

    fnt_footer = _fnt(FONT_BOLD, 16)
    fnt_phone  = _fnt(FONT_BOLD, 20)
    draw.text((W // 2 - 120, footer_y + 14), "Elizabeth Ramírez · Asesora Inbursa",
              font=fnt_footer, fill=WHITE, anchor="lm")
    draw.text((W // 2 - 120, footer_y + 38), "📲  6311831599",
              font=fnt_phone, fill=GOLD, anchor="lm")

    # Composite overlay
    result = Image.alpha_composite(img, overlay)
    out = io.BytesIO()
    result.convert("RGB").save(out, format="PNG")
    out.seek(0)
    return base64.b64encode(out.read()).decode()


def composite_cutout_on_background(bg_b64, cutout_path, target_size=1024):
    """Composita el recorte de la persona sobre el fondo generado por IA."""
    bg_data = base64.b64decode(bg_b64)
    bg = Image.open(io.BytesIO(bg_data)).convert("RGBA").resize((target_size, target_size), Image.LANCZOS)

    cutout = Image.open(cutout_path).convert("RGBA")
    # Background removal tools leave near-transparent ghost pixels (alpha < 30)
    # that extend the bounding box far beyond the actual body. Threshold first.
    clean_alpha = cutout.split()[3].point(lambda p: p if p >= 30 else 0)
    bbox = clean_alpha.getbbox()
    person = cutout.crop(bbox)

    # Flip so Elizabeth faces RIGHT (toward the text area)
    person = person.transpose(Image.FLIP_LEFT_RIGHT)

    # Scale to fill the left ~45% of the image — keeps text visible on the right
    max_w = int(target_size * 0.45)
    max_h = int(target_size * 0.95)
    scale = min(max_w / person.width, max_h / person.height)
    new_w = int(person.width * scale)
    new_h = int(person.height * scale)
    person = person.resize((new_w, new_h), Image.LANCZOS)

    x = 6
    y = target_size - new_h - 4
    bg.paste(person, (x, y), person)

    out = io.BytesIO()
    bg.convert("RGB").save(out, format="PNG")
    out.seek(0)
    return base64.b64encode(out.read()).decode()

@app.route("/")
def index():
    anthropic_ready = bool(os.getenv("ANTHROPIC_API_KEY"))
    return render_template("index.html", clients=CLIENTS, anthropic_ready=anthropic_ready)

@app.route("/upload-reference", methods=["POST"])
def upload_reference():
    client_id = request.form.get("client_id")
    if not client_id:
        return jsonify({"error": "client_id requerido"}), 400
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "imagen requerida"}), 400

    client_dir = os.path.join(UPLOADS_DIR, client_id)
    os.makedirs(client_dir, exist_ok=True)

    existing = glob.glob(os.path.join(client_dir, "ref_*"))
    idx = len(existing) + 1
    ext = os.path.splitext(file.filename)[1].lower() or ".png"
    filename = f"ref_{idx}{ext}"
    filepath = os.path.join(client_dir, filename)
    file.save(filepath)

    return jsonify({"filename": filename, "url": f"/uploads/{client_id}/{filename}"})

@app.route("/delete-reference", methods=["POST"])
def delete_reference():
    data = request.json
    client_id = data.get("client_id")
    filename = data.get("filename")
    if not client_id or not filename:
        return jsonify({"error": "faltan parámetros"}), 400
    filepath = os.path.join(UPLOADS_DIR, client_id, os.path.basename(filename))
    if os.path.exists(filepath):
        os.remove(filepath)
    return jsonify({"ok": True})

@app.route("/references/<client_id>")
def get_references(client_id):
    client_dir = os.path.join(UPLOADS_DIR, client_id)
    if not os.path.exists(client_dir):
        return jsonify({"files": []})
    files = [f for f in os.listdir(client_dir) if not f.startswith(".")]
    files.sort()
    return jsonify({"files": [{"filename": f, "url": f"/uploads/{client_id}/{f}"} for f in files]})

@app.route("/uploads/<client_id>/<filename>")
def serve_upload(client_id, filename):
    client_dir = os.path.join(UPLOADS_DIR, client_id)
    return send_from_directory(client_dir, filename)

@app.route("/analyze-references", methods=["POST"])
def analyze_references():
    data = request.json
    client_id = data.get("client_id")

    ac = get_anthropic_client()
    if not ac:
        return jsonify({"error": "Agrega ANTHROPIC_API_KEY en .env para usar esta función"}), 400

    cl = next((c for c in CLIENTS if c["id"] == client_id), None)
    if not cl:
        return jsonify({"error": "Cliente no encontrado"}), 404

    client_dir = os.path.join(UPLOADS_DIR, client_id)
    if not os.path.exists(client_dir):
        return jsonify({"error": "No hay imágenes de referencia para este cliente"}), 400

    refs = sorted([f for f in os.listdir(client_dir) if not f.startswith(".")])
    if not refs:
        return jsonify({"error": "No hay imágenes de referencia para este cliente"}), 400

    content = []
    for ref in refs[:4]:
        filepath = os.path.join(client_dir, ref)
        ext = os.path.splitext(ref)[1].lower()
        media_type = "image/jpeg" if ext in [".jpg", ".jpeg"] else "image/webp" if ext == ".webp" else "image/png"
        with open(filepath, "rb") as f:
            img_data = base64.b64encode(f.read()).decode()
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": img_data}
        })

    posts_info = "\n".join([f"Post {p['n']} ({p['title']}): {p['prompt']}" for p in cl["posts"]])

    # Historial: prompts ya generados antes, para que el modelo NO los repita
    history = load_prompt_history(client_id)
    history_block = ""
    if history:
        prev = []
        for h in history:
            for p in h.get("prompts", []):
                prev.append(f"- {p['prompt']}")
        history_block = (
            "\n\nPROMPTS YA GENERADOS ANTERIORMENTE PARA ESTE CLIENTE — "
            "NO los repitas. Crea variaciones COMPLETAMENTE NUEVAS y distintas: "
            "usa otros productos, encuadres, composiciones, ángulos y conceptos "
            "que no aparezcan en esta lista:\n" + "\n".join(prev)
        )

    content.append({
        "type": "text",
        "text": f"""Eres un experto en dirección de arte y generación de imágenes con IA.

Analiza estas imágenes de referencia del cliente "{cl['name']}" y extrae:
- Colores dominantes y paleta de marca
- Estilo visual y mood (moderno, cálido, oscuro, minimalista, etc.)
- Tipografía y elementos gráficos si los hay
- Estética general del negocio

Con esa información, reescribe los 7 prompts de generación de imágenes. Cada prompt debe:
- Mantener su fase del embudo de ventas (el concepto y propósito)
- Incorporar los colores exactos, estilo y estética que viste en las referencias
- Especificar técnicas fotográficas profesionales
- Máximo 150 palabras
- Todo el texto en español
- NO copiar ni repetir el texto, las publicaciones, los diseños específicos ni las composiciones exactas de las imágenes de referencia — usar las referencias solo como guía de estilo visual (paleta, tipografía, estética), creando contenido completamente nuevo y original
- VARIEDAD OBLIGATORIA: cada uno de los 7 prompts debe usar un producto/sujeto, encuadre y composición DISTINTOS entre sí. No repitas el mismo concepto visual en varios posts (ej. no hagas 5 fotos casi idénticas del mismo tipo de producto).{history_block}

Prompts actuales:
{posts_info}

Responde ÚNICAMENTE con un JSON válido, sin texto adicional, con este formato exacto:
{{"analysis": "descripción breve del estilo detectado", "prompts": [{{"n": 1, "prompt": "..."}}, {{"n": 2, "prompt": "..."}}, {{"n": 3, "prompt": "..."}}, {{"n": 4, "prompt": "..."}}, {{"n": 5, "prompt": "..."}}, {{"n": 6, "prompt": "..."}}, {{"n": 7, "prompt": "..."}}]}}

CRÍTICO: Dentro del texto de cada prompt usa SOLO comillas simples (') para citar texto, nunca comillas dobles ("), para no romper el JSON. Ejemplo correcto: texto 'FELIZ CUMPLEAÑOS' en dorado."""
    })

    try:
        message = ac.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=6000,
            messages=[{"role": "user", "content": content}]
        )
        cost = track_claude("claude-sonnet-4-6", message.usage.input_tokens, message.usage.output_tokens)
        raw = next(b.text for b in message.content if b.type == "text").strip()
        result = _parse_prompts_json(raw)
        # Persiste este set para evitar repeticiones en futuras generaciones
        version = append_prompt_history(client_id, result.get("analysis", ""), result.get("prompts", []))
        result["_usage"] = {"cost_usd": cost, "alert": cost >= BUDGET_USD * 0.8}
        result["_history_version"] = version
        return jsonify(result)
    except json.JSONDecodeError as e:
        return jsonify({"error": f"Error al parsear respuesta de Claude: {str(e)}"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/generate", methods=["POST"])
def generate():
    data = request.json
    client_id = data.get("client_id")
    post_n = data.get("post_n")
    custom_prompt = data.get("prompt")

    if custom_prompt:
        prompt = custom_prompt
    else:
        cl = next((c for c in CLIENTS if c["id"] == client_id), None)
        if not cl:
            return jsonify({"error": "Cliente no encontrado"}), 404
        post = next((p for p in cl["posts"] if p["n"] == post_n), None)
        if not post:
            return jsonify({"error": "Post no encontrado"}), 404
        prompt = post["prompt"]

    # Rotate through reference images based on post number.
    # Elizabeth: re-enabled — uses her ref photos with images.edit for better integration.
    # Florería (and any client with refs_dir): also pulls from the Clientes folder.
    ref_image = None
    client_dir = os.path.join(UPLOADS_DIR, client_id) if client_id else None
    _cl = next((c for c in CLIENTS if c["id"] == client_id), None) if client_id else None

    if client_dir and os.path.exists(client_dir):
        if client_id == "elizabeth":
            # Elizabeth: no reference photos — generate clean background, user adds photo manually
            all_refs = []
        else:
            refs = sorted([f for f in os.listdir(client_dir) if not f.startswith(".")])
            all_refs = [os.path.join(client_dir, r) for r in refs]

            # Add static photos from client's refs_dir (e.g. Clientes/Floreria lizeth/)
            static_dir = _cl.get("refs_dir") if _cl else None
            if static_dir and os.path.exists(static_dir):
                static_files = sorted([
                    os.path.join(static_dir, f) for f in os.listdir(static_dir)
                    if os.path.splitext(f)[1].lower() in ('.jpg', '.jpeg', '.png', '.webp')
                ])
                all_refs += static_files

        if all_refs:
            idx = ((post_n or 1) - 1) % len(all_refs)
            ref_image = all_refs[idx]

    quality = data.get("quality", "low")
    if quality not in ("low", "medium", "high"):
        quality = "low"

    try:
        if ref_image:
            if client_id == "davidinmobiliaria":
                ref_prompt = (
                    prompt
                    + " INSTRUCCIÓN CRÍTICA: Usa la fotografía del terreno/propiedad de la imagen de referencia "
                    "como base exacta — no inventes ni reemplaces el terreno mostrado. "
                    "Sobre el espacio vacío del terreno, integra de forma fotorrealista el elemento visual descrito. "
                    "Conserva el cielo, la calle, el entorno y todos los detalles reales de la fotografía de referencia. "
                    "No agregues precios."
                )
            elif client_id == "dcl":
                ref_prompt = (
                    prompt
                    + " IMPORTANTE: Replica el estilo tipográfico de la imagen de referencia. "
                    "Crea una composición nueva y original con ese estilo visual; "
                    "no copies la disposición exacta ni el contenido específico de la referencia. "
                    "CRÍTICO: NO incluyas el texto 'DOG CONFIDENCE & LEADERSHIP' en ninguna parte de la imagen. "
                    "El logo es únicamente las letras DCL doradas con la silueta del perro y la línea tricolor."
                )
            elif client_id == "elizabeth":
                # Load Fable person description if available for richer integration
                _desc_path = os.path.join(UPLOADS_DIR, "elizabeth", "person_desc.json")
                _person_note = ""
                if os.path.exists(_desc_path):
                    with open(_desc_path) as _df:
                        _pd = json.load(_df)
                    _desc = _pd.get("description", "")
                    if _desc:
                        _person_note = (
                            f" The reference shows the financial advisor. Place her on the LEFT 40%: {_desc} "
                            "She faces right toward the text, confident professional pose, "
                            "blended naturally into the dark navy financial poster setting."
                        )
                if not _person_note:
                    _person_note = (
                        " LEFT 40% of image: keep as smooth flat dark navy blue #0a1628, "
                        "minimal elements — reserved for person photo overlay."
                    )
                ref_prompt = (
                    prompt
                    + _person_note
                    + " Use the reference image for styling, lighting, and background tone guidance."
                )
            elif client_id == "decoracake":
                ref_prompt = (
                    prompt
                    + " INSTRUCCIÓN CRÍTICA: El producto que aparece en la imagen de referencia ES el producto real "
                    "de Decoracake — úsalo como el objeto principal de la imagen, no lo inventes ni lo reemplaces. "
                    "El empaque, etiqueta, forma y colores del producto deben ser exactamente los de la referencia. "
                    "Aplica solo la composición, iluminación y estilo descritos en el prompt; "
                    "no copies el texto ni el diseño gráfico de la referencia."
                )
            elif client_id == "texana":
                ref_prompt = (
                    prompt
                    + " STYLE REFERENCE: Use the reference image only for the food photography style, "
                    "bokeh colors (purple/magenta and cyan/teal), dark background tone, and sauce appearance. "
                    "DO NOT copy the text position or alignment from the reference — the reference has left-aligned text "
                    "but this image must have ALL TEXT HORIZONTALLY CENTERED in the image. "
                    "Text must never start at the left edge; every line of text must be centered "
                    "like a movie poster or billboard, with equal space on both sides. "
                    "Do not copy any text content from the reference image."
                )
            elif client_id == "broquelito":
                ref_prompt = (
                    prompt
                    + " INSTRUCCIÓN CRÍTICA DE PRODUCTO: La imagen de referencia muestra la esclava ID mexicana real "
                    "de El Broquelito. Reproduce fielmente su forma exacta: cadena plana trenzada de plata ancha, "
                    "placa central ovalada alargada con borde de corte diamante serrado brillante, "
                    "grabado floral en los laterales de la placa, nombre en letras cursivas doradas realzadas al centro. "
                    "Este producto específico debe ser el objeto principal de la imagen — no lo reemplaces con "
                    "otro tipo de pulsera, esclava lisa, cuff, bangle ni ningún otro diseño diferente. "
                    "Aplica únicamente la composición, iluminación y escena descritas en el prompt; "
                    "no copies el fondo ni el encuadre de la foto de referencia."
                )
            else:
                ref_prompt = (
                    prompt
                    + " IMPORTANTE: Replica el estilo tipográfico de la imagen de referencia — "
                    "misma familia tipográfica, peso de fuente (bold/italic), colores de texto y jerarquía visual. "
                    "Incluye en la imagen el texto especificado en español con ese estilo tipográfico. "
                    "Crea una composición nueva y original con ese estilo visual; "
                    "no copies la disposición exacta ni el contenido específico de la referencia."
                )
            with open(ref_image, "rb") as img_file:
                response = openai_client.images.edit(
                    model="gpt-image-1",
                    image=img_file,
                    prompt=ref_prompt,
                    size="1024x1024",
                    quality=quality,
                    n=1,
                )
        else:
            gen_prompt = prompt
            if client_id == "elizabeth":
                gen_prompt = (
                    prompt
                    + " LEFT 40% of image: keep as smooth flat dark navy blue #0a1628, "
                    "no objects — reserved for person photo overlay."
                )
            response = openai_client.images.generate(
                model="gpt-image-1",
                prompt=gen_prompt,
                size="1024x1024",
                quality=quality,
                n=1,
            )
        img_b64 = response.data[0].b64_json
        track_image(quality)

        # Compositing: pega el cutout de la persona sobre el fondo generado.
        # Para Elizabeth: busca cutout_{n}.png primero (pose específica), luego cutout.png.
        composited = False
        if client_id:
            client_dir_c = os.path.join(UPLOADS_DIR, client_id)
            cutout_path = None
            # Skip cutout for Elizabeth if Fable person_desc.json was used (AI integrated person)
            _fable_used = (
                client_id == "elizabeth"
                and ref_image is not None
                and os.path.exists(os.path.join(client_dir_c, "person_desc.json"))
            )
            if not _fable_used:
                if post_n:
                    specific = os.path.join(client_dir_c, f"cutout_{post_n}.png")
                    if os.path.exists(specific):
                        cutout_path = specific
                if not cutout_path:
                    fallback = os.path.join(client_dir_c, "cutout.png")
                    if os.path.exists(fallback):
                        cutout_path = fallback
                if cutout_path:
                    img_b64 = composite_cutout_on_background(img_b64, cutout_path)
                    composited = True

        # Save generated image to generated/{client_id}/post_{n}_{count:03d}.png
        saved_path = None
        if client_id and post_n:
            client_gen_dir = os.path.join(GENERATED_DIR, client_id)
            os.makedirs(client_gen_dir, exist_ok=True)
            existing = glob.glob(os.path.join(client_gen_dir, f"post_{post_n}_*.png"))
            count = len(existing) + 1
            filename = f"post_{post_n}_{count:03d}.png"
            saved_path = os.path.join(client_gen_dir, filename)
            with open(saved_path, "wb") as f:
                f.write(base64.b64decode(img_b64))

        return jsonify({
            "image_b64": img_b64,
            "client_id": client_id,
            "post_n": post_n,
            "used_reference": ref_image is not None,
            "composited_person": composited,
            "saved_as": saved_path
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/prompt-history/<client_id>")
def api_prompt_history(client_id):
    history = load_prompt_history(client_id)
    return jsonify({
        "client_id": client_id,
        "versions": len(history),
        "history": history,
    })

@app.route("/credits")
def credits():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return jsonify({"error": "No hay OPENAI_API_KEY"}), 400
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        r = http_requests.get(
            "https://api.openai.com/v1/dashboard/billing/credit_grants",
            headers=headers, timeout=8
        )
        if r.status_code == 200:
            d = r.json()
            return jsonify({
                "total_granted": d.get("total_granted", 0),
                "total_used":    d.get("total_used", 0),
                "total_available": d.get("total_available", 0),
                "source": "credit_grants"
            })
        # fallback: subscription endpoint
        r2 = http_requests.get(
            "https://api.openai.com/v1/dashboard/billing/subscription",
            headers=headers, timeout=8
        )
        if r2.status_code == 200:
            d2 = r2.json()
            return jsonify({
                "plan": d2.get("plan", {}).get("title", "—"),
                "hard_limit_usd": d2.get("hard_limit_usd"),
                "source": "subscription"
            })
        return jsonify({"error": f"OpenAI respondió {r.status_code} — cuenta pay-as-you-go sin créditos prepagados"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/enhance-prompt", methods=["POST"])
def enhance_prompt():
    data = request.json
    original_prompt = data.get("prompt", "")
    title = data.get("title", "")
    client_name = data.get("client_name", "")

    ac = get_anthropic_client()
    if not ac:
        return jsonify({"error": "Agrega ANTHROPIC_API_KEY en tu archivo .env para usar esta función"}), 400

    try:
        message = ac.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=400,
            messages=[{
                "role": "user",
                "content": f"""Mejora este prompt de generación de imágenes para producir resultados más impactantes y profesionales para redes sociales.

Cliente: {client_name}
Post: {title}
Prompt original: {original_prompt}

Reglas:
- Mantén el concepto y propósito original
- Mejora descripción visual, iluminación, composición y estilo
- Especifica técnicas fotográficas profesionales
- Máximo 150 palabras
- Escribe el prompt COMPLETAMENTE en español
- Responde SOLO con el prompt mejorado, sin explicaciones ni comillas"""
            }]
        )
        track_claude("claude-sonnet-4-6", message.usage.input_tokens, message.usage.output_tokens)
        enhanced = next(b.text for b in message.content if b.type == "text").strip()
        return jsonify({"enhanced_prompt": enhanced})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/usage")
def api_usage():
    u = _load_usage()
    cost = _estimate_cost(u)
    remaining = round(BUDGET_USD - cost, 4)
    pct = round((cost / BUDGET_USD) * 100, 1)
    images_total = u["images"]["low"] + u["images"]["medium"] + u["images"]["high"]
    return jsonify({
        "budget_usd": BUDGET_USD,
        "cost_usd": cost,
        "remaining_usd": remaining,
        "percent_used": pct,
        "alert": pct >= 80,
        "images_generated": images_total,
        "tokens": {
            "fable5_input":  u["claude_fable_5"]["input_tokens"],
            "fable5_output": u["claude_fable_5"]["output_tokens"],
            "sonnet_input":  u["claude_sonnet"]["input_tokens"],
            "sonnet_output": u["claude_sonnet"]["output_tokens"],
        },
        "note": "Precio de Fable 5 es estimado — verifica en console.anthropic.com"
    })

@app.route("/api/usage/reset", methods=["POST"])
def reset_usage():
    _save_usage({
        "claude_fable_5": {"input_tokens": 0, "output_tokens": 0},
        "claude_sonnet":  {"input_tokens": 0, "output_tokens": 0},
        "images":         {"low": 0, "medium": 0, "high": 0},
    })
    return jsonify({"ok": True, "message": "Contador reiniciado"})

@app.route("/fable-analyze-person", methods=["POST"])
def fable_analyze_person():
    """Usa Fable 5 para describir la apariencia de la persona en las fotos de referencia.
    La descripción se guarda en uploads/{client_id}/person_desc.json y se inyecta
    automáticamente en el prompt de generate para integrar a la persona de forma natural."""
    data = request.json
    client_id = data.get("client_id")

    ac = get_anthropic_client()
    if not ac:
        return jsonify({"error": "Agrega ANTHROPIC_API_KEY en .env"}), 400

    cl = next((c for c in CLIENTS if c["id"] == client_id), None)
    if not cl:
        return jsonify({"error": "Cliente no encontrado"}), 404

    client_dir = os.path.join(UPLOADS_DIR, client_id)
    if not os.path.exists(client_dir):
        return jsonify({"error": "No hay fotos de referencia para este cliente"}), 400

    refs = sorted([f for f in os.listdir(client_dir)
                   if not f.startswith(".") and "cutout" not in f])
    if not refs:
        return jsonify({"error": "No hay fotos de referencia (sin cutout)"}), 400

    content = []
    for ref in refs[:4]:
        filepath = os.path.join(client_dir, ref)
        ext = os.path.splitext(ref)[1].lower()
        media_type = ("image/jpeg" if ext in (".jpg", ".jpeg")
                      else "image/webp" if ext == ".webp" else "image/png")
        with open(filepath, "rb") as f:
            img_data = base64.b64encode(f.read()).decode()
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": img_data}
        })

    content.append({
        "type": "text",
        "text": f"""You are an art director for AI image generation.

Analyze these reference photos of {cl['name']} and write a concise visual description
of the main person's appearance suitable for inserting directly into an image-generation prompt.

Describe: skin tone, hair (color, length, style), approximate age range, clothing (color, style,
type of garment), pose/attitude, facial expression, and any notable accessories.

Reply with ONE paragraph in English, max 80 words, ready to paste into a prompt.
No headers, no explanations — just the description.

Example format:
"A professional Latina woman in her 30s, warm light-brown skin, dark shoulder-length hair
styled neatly, wearing a navy blue blazer over a white blouse, confident friendly smile,
natural professional stance facing right, polished business attire."
"""
    })

    try:
        model = "claude-fable-5"
        try:
            message = ac.messages.create(
                model=model, max_tokens=300,
                messages=[{"role": "user", "content": content}]
            )
        except Exception:
            model = "claude-sonnet-4-6"
            message = ac.messages.create(
                model=model, max_tokens=300,
                messages=[{"role": "user", "content": content}]
            )

        cost = track_claude(model, message.usage.input_tokens, message.usage.output_tokens)
        description = next(b.text for b in message.content if b.type == "text").strip()

        desc_path = os.path.join(client_dir, "person_desc.json")
        with open(desc_path, "w") as f:
            json.dump({"description": description, "client_id": client_id, "model": model}, f,
                      ensure_ascii=False, indent=2)

        return jsonify({"description": description, "model": model, "cost_usd": cost})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Claude API ────────────────────────────────────────────────────────────────
# Endpoints GET para que Claude (claude.ai) pueda disparar generaciones y
# monitorear el sistema. Agrega CLAUDE_TRIGGER_KEY=algo-largo en tu .env.
# Rutas: /api/claude/{ping, clientes, prompt, generate, job, status}

_claude_jobs = {}
_claude_job_lock = threading.Lock()
_claude_job_seq = [0]


def _claude_auth_check(req):
    key = req.args.get("key")
    expected = os.getenv("CLAUDE_TRIGGER_KEY")
    if not expected:
        return {"ok": False, "error": "CLAUDE_TRIGGER_KEY no configurada en .env"}, 500
    if key != expected:
        return {"ok": False, "error": "No autorizado"}, 401
    return None, None


def _calidad_normalizada(raw):
    m = {"baja": "low", "media": "medium", "alta": "high",
         "low": "low", "medium": "medium", "high": "high"}
    return m.get((raw or "").lower(), "low")


def _generar_imagen_interna(client_id, post_n, quality="low"):
    """Misma lógica que /generate pero invocable fuera del request context."""
    cl = next((c for c in CLIENTS if c["id"] == client_id), None)
    if not cl:
        raise ValueError(f"Cliente '{client_id}' no encontrado")
    post = next((p for p in cl["posts"] if p["n"] == post_n), None)
    if not post:
        raise ValueError(f"Post {post_n} no encontrado para '{client_id}'")

    base_prompt = post["prompt"]
    ref_image = None
    client_dir = os.path.join(UPLOADS_DIR, client_id)

    if os.path.exists(client_dir):
        if client_id == "elizabeth":
            all_refs = []
        else:
            refs = sorted([f for f in os.listdir(client_dir) if not f.startswith(".")])
            all_refs = [os.path.join(client_dir, r) for r in refs]
            static_dir = cl.get("refs_dir")
            if static_dir and os.path.exists(static_dir):
                all_refs += sorted([
                    os.path.join(static_dir, f) for f in os.listdir(static_dir)
                    if os.path.splitext(f)[1].lower() in ('.jpg', '.jpeg', '.png', '.webp')
                ])
        if all_refs:
            ref_image = all_refs[(post_n - 1) % len(all_refs)]

    if ref_image:
        if client_id == "davidinmobiliaria":
            ref_prompt = base_prompt + (
                " INSTRUCCIÓN CRÍTICA: Usa la fotografía del terreno/propiedad de la imagen de referencia "
                "como base exacta — no inventes ni reemplaces el terreno mostrado. "
                "Sobre el espacio vacío del terreno, integra de forma fotorrealista el elemento visual descrito. "
                "Conserva el cielo, la calle, el entorno y todos los detalles reales de la fotografía de referencia. "
                "No agregues precios.")
        elif client_id == "dcl":
            ref_prompt = base_prompt + (
                " IMPORTANTE: Replica el estilo tipográfico de la imagen de referencia. "
                "Crea una composición nueva y original con ese estilo visual; "
                "no copies la disposición exacta ni el contenido específico de la referencia. "
                "CRÍTICO: NO incluyas el texto 'DOG CONFIDENCE & LEADERSHIP' en ninguna parte de la imagen. "
                "El logo es únicamente las letras DCL doradas con la silueta del perro y la línea tricolor.")
        elif client_id == "decoracake":
            ref_prompt = base_prompt + (
                " INSTRUCCIÓN CRÍTICA: El producto que aparece en la imagen de referencia ES el producto real "
                "de Decoracake — úsalo como el objeto principal de la imagen, no lo inventes ni lo reemplaces. "
                "El empaque, etiqueta, forma y colores del producto deben ser exactamente los de la referencia. "
                "Aplica solo la composición, iluminación y estilo descritos en el prompt; "
                "no copies el texto ni el diseño gráfico de la referencia.")
        elif client_id == "texana":
            ref_prompt = base_prompt + (
                " STYLE REFERENCE: Use the reference image only for the food photography style, "
                "bokeh colors (purple/magenta and cyan/teal), dark background tone, and sauce appearance. "
                "DO NOT copy the text position or alignment from the reference. "
                "ALL TEXT HORIZONTALLY CENTERED in the image. "
                "Do not copy any text content from the reference image.")
        elif client_id == "broquelito":
            ref_prompt = base_prompt + (
                " INSTRUCCIÓN CRÍTICA DE PRODUCTO: La imagen de referencia muestra la esclava ID mexicana real "
                "de El Broquelito. Reproduce fielmente su forma exacta: cadena plana trenzada de plata ancha, "
                "placa central ovalada alargada con borde de corte diamante serrado brillante, "
                "grabado floral en los laterales de la placa, nombre en letras cursivas doradas realzadas al centro. "
                "No lo reemplaces con otro tipo de pulsera. "
                "Aplica únicamente la composición descritas en el prompt; "
                "no copies el fondo ni el encuadre de la foto de referencia.")
        else:
            ref_prompt = base_prompt + (
                " IMPORTANTE: Replica el estilo tipográfico de la imagen de referencia — "
                "misma familia tipográfica, peso de fuente, colores de texto y jerarquía visual. "
                "Crea una composición nueva y original con ese estilo visual; "
                "no copies la disposición exacta ni el contenido específico de la referencia.")
        with open(ref_image, "rb") as img_file:
            response = openai_client.images.edit(
                model="gpt-image-1", image=img_file,
                prompt=ref_prompt, size="1024x1024", quality=quality, n=1,
            )
    else:
        gen_prompt = base_prompt
        if client_id == "elizabeth":
            gen_prompt += (" LEFT 40% of image: keep as smooth flat dark navy blue #0a1628, "
                           "no objects — reserved for person photo overlay.")
        response = openai_client.images.generate(
            model="gpt-image-1", prompt=gen_prompt,
            size="1024x1024", quality=quality, n=1,
        )

    img_b64 = response.data[0].b64_json
    track_image(quality)

    # Compositing
    client_dir_c = os.path.join(UPLOADS_DIR, client_id)
    fable_used = (client_id == "elizabeth" and ref_image is not None
                  and os.path.exists(os.path.join(client_dir_c, "person_desc.json")))
    if not fable_used:
        cutout_path = None
        sp = os.path.join(client_dir_c, f"cutout_{post_n}.png")
        if os.path.exists(sp):
            cutout_path = sp
        if not cutout_path:
            fb = os.path.join(client_dir_c, "cutout.png")
            if os.path.exists(fb):
                cutout_path = fb
        if cutout_path:
            img_b64 = composite_cutout_on_background(img_b64, cutout_path)

    client_gen_dir = os.path.join(GENERATED_DIR, client_id)
    os.makedirs(client_gen_dir, exist_ok=True)
    existing = glob.glob(os.path.join(client_gen_dir, f"post_{post_n}_*.png"))
    count = len(existing) + 1
    filename = f"post_{post_n}_{count:03d}.png"
    saved_path = os.path.join(client_gen_dir, filename)
    with open(saved_path, "wb") as f:
        f.write(base64.b64decode(img_b64))

    return {"url": f"/generated/{client_id}/{filename}", "saved_path": saved_path}


@app.route("/api/claude/ping")
def claude_ping():
    err, code = _claude_auth_check(request)
    if err:
        return jsonify(err), code
    return jsonify({"ok": True, "mensaje": "Sistema de generación conectado",
                    "hora": datetime.datetime.now().isoformat()})


@app.route("/api/claude/clientes")
def claude_clientes():
    err, code = _claude_auth_check(request)
    if err:
        return jsonify(err), code
    lista = [{"id": c["id"], "nombre": c["name"],
              "totalPrompts": len(c["posts"])} for c in CLIENTS]
    return jsonify({"ok": True, "clientes": lista})


@app.route("/api/claude/prompt")
def claude_prompt():
    err, code = _claude_auth_check(request)
    if err:
        return jsonify(err), code
    cid = request.args.get("cliente")
    item = request.args.get("item")
    if not cid or not item:
        return jsonify({"ok": False, "error": "Faltan parámetros: cliente, item"}), 400
    cl = next((c for c in CLIENTS if c["id"] == cid), None)
    if not cl:
        return jsonify({"ok": False, "error": f"Cliente '{cid}' no encontrado"}), 404
    try:
        idx = int(item) - 1
    except ValueError:
        return jsonify({"ok": False, "error": "item debe ser un número"}), 400
    if idx < 0 or idx >= len(cl["posts"]):
        return jsonify({"ok": False,
                        "error": f"Item {item} no existe (hay {len(cl['posts'])})"}), 404
    p = cl["posts"][idx]
    return jsonify({"ok": True, "cliente": cid, "item": int(item),
                    "titulo": p.get("title"), "prompt": p["prompt"]})


@app.route("/api/claude/generate")
def claude_generate():
    err, code = _claude_auth_check(request)
    if err:
        return jsonify(err), code

    cid = request.args.get("cliente")
    item = request.args.get("item")
    calidad = _calidad_normalizada(request.args.get("calidad", "low"))
    wait = request.args.get("wait") == "1"

    if not cid or not item:
        return jsonify({"ok": False, "error": "Faltan parámetros: cliente, item"}), 400
    try:
        post_n = int(item)
    except ValueError:
        return jsonify({"ok": False, "error": "item debe ser un número"}), 400

    with _claude_job_lock:
        _claude_job_seq[0] += 1
        job_id = f"job_{_claude_job_seq[0]}_{int(datetime.datetime.now().timestamp())}"
        job = {
            "jobId": job_id, "status": "generando",
            "cliente": cid, "item": post_n, "calidad": calidad,
            "imageUrl": None, "error": None,
            "inicio": datetime.datetime.now().isoformat(), "fin": None,
        }
        _claude_jobs[job_id] = job

    def _run():
        try:
            resultado = _generar_imagen_interna(cid, post_n, calidad)
            with _claude_job_lock:
                job["status"] = "completado"
                job["imageUrl"] = resultado["url"]
                job["fin"] = datetime.datetime.now().isoformat()
        except Exception as e:
            with _claude_job_lock:
                job["status"] = "error"
                job["error"] = str(e)
                job["fin"] = datetime.datetime.now().isoformat()

    if wait:
        _run()
        return jsonify({"ok": job["status"] == "completado", **job})

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({
        "ok": True,
        "mensaje": "Generación iniciada. Consulta /api/claude/job para ver el resultado.",
        "jobId": job_id,
        "consultaResultado": f"/api/claude/job?key=TU_KEY&jobId={job_id}",
    })


@app.route("/api/claude/job")
def claude_job():
    err, code = _claude_auth_check(request)
    if err:
        return jsonify(err), code
    job = _claude_jobs.get(request.args.get("jobId"))
    if not job:
        return jsonify({"ok": False, "error": "Job no encontrado"}), 404
    return jsonify({"ok": True, **job})


@app.route("/api/claude/status")
def claude_status():
    err, code = _claude_auth_check(request)
    if err:
        return jsonify(err), code
    with _claude_job_lock:
        lista = list(_claude_jobs.values())
    return jsonify({
        "ok": True,
        "jobsClaude": lista,
        "totalJobs": len(lista),
        "completados": sum(1 for j in lista if j["status"] == "completado"),
        "errores": sum(1 for j in lista if j["status"] == "error"),
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
