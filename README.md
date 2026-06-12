# Generador de Imágenes — 6 Clientes

Genera 42 imágenes con DALL-E 3 para 6 clientes de marketing local.

## Deploy en Render

1. Sube este repo a GitHub
2. Ve a render.com → New → Web Service
3. Conecta el repo
4. En "Environment Variables" agrega:
   - Key: `OPENAI_API_KEY`
   - Value: tu API key de OpenAI (sk-proj-...)
5. Build Command: `pip install -r requirements.txt`
6. Start Command: `gunicorn app:app`
7. Deploy

## Uso

- Abre la URL de Render
- Selecciona el cliente con las tabs
- "Generar todas" → genera las 7 imágenes en secuencia
- O genera una por una
- Costo aprox: $0.04 USD por imagen (DALL-E 3 standard)
