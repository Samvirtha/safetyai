import base64, json, requests

def analyze(api_key, model, event, image_path):
    if not api_key: raise ValueError('Gemini API key required')
    if not model.replace('-','').replace('.','').isalnum(): raise ValueError('Invalid model name')
    prompt='Review this flagged industrial safety incident for a human reviewer. Treat the detection as uncertain, describe only visible evidence, state limitations and suggest a verification step. Do not infer identity or claim safety certification. Event: '+json.dumps(event)
    data={'contents':[{'parts':[{'text':prompt},{'inline_data':{'mime_type':'image/jpeg','data':base64.b64encode(image_path.read_bytes()).decode()}}]}]}
    response=requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent',headers={'x-goog-api-key':api_key},json=data,timeout=60)
    if not response.ok: raise RuntimeError(f'Gemini request failed (HTTP {response.status_code})')
    return '\n'.join(p.get('text','') for p in response.json()['candidates'][0]['content']['parts'])
