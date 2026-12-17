"""Autenticación local de Nathaly para integrar en create_app(). Python 3.12."""
from __future__ import annotations
import base64
import hashlib
import hmac
import os
import secrets
import time
from collections import defaultdict, deque
from typing import Any
from fastapi import FastAPI, HTTPException, Request
from .nathaly_dpapi import load_auth_environment
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

COOKIE = 'nathaly_session'
TTL = 8 * 3600

class LoginData(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    password: str = Field(min_length=1, max_length=256)

def install_auth(app: FastAPI) -> None:
    """Instalar una sola vez dentro de create_app antes de retornar app.

    Requiere NATHALY_USER, NATHALY_PASSWORD y NATHALY_SESSION_SECRET.
    Protege rutas /api/ excepto /api/auth/login y /api/auth/me.
    """
    load_auth_environment()
    username = os.environ.get('NATHALY_USER', '')
    password = os.environ.get('NATHALY_PASSWORD', '')
    secret = os.environ.get('NATHALY_SESSION_SECRET', '')
    if not username or not password or len(secret) < 32:
        raise RuntimeError('Configura NATHALY_USER, NATHALY_PASSWORD y NATHALY_SESSION_SECRET (>=32 caracteres).')
    key = secret.encode('utf-8')
    attempts: dict[str, deque[float]] = defaultdict(deque)

    def sign(user: str) -> str:
        payload = base64.urlsafe_b64encode(f'{user}:{int(time.time()) + TTL}:{secrets.token_hex(12)}'.encode()).decode().rstrip('=')
        mac = hmac.new(key, payload.encode(), hashlib.sha256).hexdigest()
        return payload + '.' + mac

    def verify(token: str | None) -> bool:
        if not token or '.' not in token: return False
        try:
            payload, mac = token.rsplit('.', 1)
            if not hmac.compare_digest(hmac.new(key, payload.encode(), hashlib.sha256).hexdigest(), mac): return False
            raw = base64.urlsafe_b64decode(payload + '=' * (-len(payload) % 4)).decode()
            user, expiry, _ = raw.split(':', 2)
            return hmac.compare_digest(user, username) and int(expiry) > time.time()
        except (ValueError, UnicodeError): return False

    @app.middleware('http')
    async def session_guard(request: Request, call_next):
        path = request.url.path
        if path.startswith('/api/') and path not in {'/api/auth/login', '/api/auth/me'}:
            if not verify(request.cookies.get(COOKIE)):
                return JSONResponse({'detail': 'Sesión requerida'}, status_code=401)
            if request.method not in {'GET', 'HEAD', 'OPTIONS'}:
                origin = request.headers.get('origin', '')
                host = request.headers.get('host', '')
                if not origin or origin not in {f'http://{host}', f'https://{host}'}:
                    return JSONResponse({'detail': 'Origen no autorizado'}, status_code=403)
        return await call_next(request)

    @app.post('/api/auth/login')
    async def login(body: LoginData, request: Request):
        host = request.headers.get('host', '')
        origin = request.headers.get('origin', '')
        if not origin or origin not in {f'http://{host}', f'https://{host}'}:
            raise HTTPException(403, 'Origen no autorizado')
        ip = request.client.host if request.client else 'local'
        now = time.monotonic()
        bucket = attempts[ip]
        while bucket and now - bucket[0] > 300: bucket.popleft()
        if len(bucket) >= 5: raise HTTPException(429, 'Demasiados intentos')
        valid = hmac.compare_digest(body.username, username) & hmac.compare_digest(body.password, password)
        if not valid:
            bucket.append(now)
            raise HTTPException(401, 'Credenciales incorrectas')
        bucket.clear()
        response = JSONResponse({'username': username, 'status': 'authenticated'})
        response.set_cookie(COOKIE, sign(username), httponly=True, secure=request.url.scheme == 'https', samesite='strict', max_age=TTL, path='/')
        return response

    @app.get('/api/auth/me')
    async def me(request: Request):
        if not verify(request.cookies.get(COOKIE)): raise HTTPException(401, 'Sesión requerida')
        return {'username': username}

    @app.post('/api/auth/logout')
    async def logout():
        response = JSONResponse({'status': 'signed_out'})
        response.delete_cookie(COOKIE, path='/')
        return response
