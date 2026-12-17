"""Credenciales locales protegidas con Windows DPAPI (CurrentUser). Python 3.12."""
from __future__ import annotations

import ctypes
import getpass
import json
import os
import secrets
import sys
from ctypes import wintypes
from pathlib import Path


class DATA_BLOB(ctypes.Structure):
    _fields_ = [('cbData', wintypes.DWORD), ('pbData', ctypes.POINTER(ctypes.c_ubyte))]


def _blob(raw: bytes) -> tuple[DATA_BLOB, object]:
    buf = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
    return DATA_BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte))), buf


def _dpapi(raw: bytes, encrypt: bool) -> bytes:
    if sys.platform != 'win32':
        raise RuntimeError('Windows DPAPI solo funciona en Windows.')
    crypt32 = ctypes.WinDLL('crypt32', use_last_error=True)
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    fn = crypt32.CryptProtectData if encrypt else crypt32.CryptUnprotectData
    fn.argtypes = ([ctypes.POINTER(DATA_BLOB), wintypes.LPCWSTR,
                    ctypes.POINTER(DATA_BLOB), ctypes.c_void_p, ctypes.c_void_p,
                    wintypes.DWORD, ctypes.POINTER(DATA_BLOB)] if encrypt else
                   [ctypes.POINTER(DATA_BLOB), ctypes.POINTER(wintypes.LPWSTR),
                    ctypes.POINTER(DATA_BLOB), ctypes.c_void_p, ctypes.c_void_p,
                    wintypes.DWORD, ctypes.POINTER(DATA_BLOB)])
    fn.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    src, keep = _blob(raw)
    out = DATA_BLOB()
    flags = 0x01  # CRYPTPROTECT_UI_FORBIDDEN
    if not fn(ctypes.byref(src), 'Nathaly credentials' if encrypt else None,
              None, None, None, flags, ctypes.byref(out)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        kernel32.LocalFree(ctypes.cast(out.pbData, ctypes.c_void_p))


def vault_path() -> Path:
    local = os.environ.get('LOCALAPPDATA')
    if not local:
        raise RuntimeError('No se encontró LOCALAPPDATA de Windows.')
    return Path(local) / 'Nathaly' / 'credentials.dpapi'


def save_credentials(username: str, password: str) -> Path:
    if not 2 <= len(username) <= 64 or not password:
        raise ValueError('Usuario o contraseña no válidos.')
    data = {'username': username, 'password': password,
            'session_secret': secrets.token_hex(32)}
    encrypted = _dpapi(json.dumps(data, ensure_ascii=False).encode('utf-8'), True)
    target = vault_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix('.tmp')
    try:
        with temp.open('wb') as stream:
            stream.write(encrypted)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target


def load_credentials() -> dict[str, str]:
    target = vault_path()
    data = json.loads(_dpapi(target.read_bytes(), False).decode('utf-8'))
    if not all(isinstance(data.get(k), str) and data[k] for k in ('username', 'password', 'session_secret')):
        raise ValueError('Credenciales guardadas incompletas.')
    return data


def load_auth_environment() -> None:
    """Preferir las variables explícitas; completar las ausentes desde DPAPI."""
    if all(os.environ.get(k) for k in ('NATHALY_USER', 'NATHALY_PASSWORD', 'NATHALY_SESSION_SECRET')):
        return
    if not vault_path().is_file():
        return
    data = load_credentials()
    for key, value in [('NATHALY_USER', data['username']),
                       ('NATHALY_PASSWORD', data['password']),
                       ('NATHALY_SESSION_SECRET', data['session_secret'])]:
        os.environ.setdefault(key, value)


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in {'setup', 'check'}:
        print('Uso: python -m mi_ia_local.nathaly_dpapi setup|check')
        raise SystemExit(2)
    if sys.argv[1] == 'check':
        try:
            data = load_credentials()
            print('Bóveda DPAPI disponible para el usuario:', data['username'])
        except (OSError, ValueError, RuntimeError) as exc:
            print('No se pudo abrir la bóveda:', exc)
            raise SystemExit(1)
        return
    username = input('Usuario de Nathaly: ').strip()
    password = getpass.getpass('Nueva contraseña (no se mostrará): ')
    again = getpass.getpass('Repite la contraseña: ')
    if password != again:
        raise SystemExit('Las contraseñas no coinciden.')
    path = save_credentials(username, password)
    print('Credenciales cifradas con DPAPI en:', path)
    print('Reinicia Nathaly; no necesitas configurar secretos en iniciar.bat.')


if __name__ == '__main__':
    main()
