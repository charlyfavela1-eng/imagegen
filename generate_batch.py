"""Batch image generation for selected clients."""
from dotenv import load_dotenv
load_dotenv()

import os
import sys
import base64
import time
from pathlib import Path
from openai import OpenAI

# Import CLIENTS list from app
sys.path.insert(0, os.path.dirname(__file__))
from app import CLIENTS

TARGET_CLIENTS = {"pensiones", "pollos", "biblias", "elizabeth", "decoracake", "floreria"}
QUALITY = "medium"
OUTPUT_DIR = Path(__file__).parent / "batch_output"

client = OpenAI()

def generate_image(prompt, quality="medium"):
    response = client.images.generate(
        model="gpt-image-1",
        prompt=prompt,
        size="1024x1024",
        quality=quality,
        n=1,
    )
    b64 = response.data[0].b64_json
    return base64.b64decode(b64)

def main():
    selected = [c for c in CLIENTS if c["id"] in TARGET_CLIENTS]
    total = sum(len(c["posts"]) for c in selected)
    done = 0
    errors = []

    print(f"Generando {total} imágenes para {len(selected)} clientes ({QUALITY} quality)...")
    print(f"Costo estimado: ~${total * 0.042:.2f} USD\n")

    for cl in selected:
        client_dir = OUTPUT_DIR / cl["id"]
        client_dir.mkdir(parents=True, exist_ok=True)

        for post in cl["posts"]:
            n = post["n"]
            title = post["title"]
            prompt = post["prompt"]
            out_path = client_dir / f"post_{n:02d}_{title.replace(' ', '_').replace('/', '-')[:40]}.png"

            if out_path.exists():
                print(f"  [skip] {cl['name']} post {n} — ya existe")
                done += 1
                continue

            print(f"  [{done+1}/{total}] {cl['name']} — Post {n}: {title}...")
            try:
                img_bytes = generate_image(prompt, QUALITY)
                out_path.write_bytes(img_bytes)
                print(f"         ✓ guardado → {out_path.relative_to(Path(__file__).parent)}")
                done += 1
            except Exception as e:
                print(f"         ✗ ERROR: {e}")
                errors.append({"client": cl["name"], "post": n, "error": str(e)})
                done += 1

            # Small delay to avoid rate limits
            time.sleep(0.5)

        print()

    print(f"Listo. {done - len(errors)}/{total} imágenes generadas.")
    if errors:
        print(f"\nErrores ({len(errors)}):")
        for e in errors:
            print(f"  - {e['client']} post {e['post']}: {e['error']}")

if __name__ == "__main__":
    main()
