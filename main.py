import asyncio
import hmac
import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import db
import llm_manager
import security
from bots.crypto import router as crypto_router
from bots.registry import manager

SESSION_COOKIE = "cerveau_session"
ORCHESTRATOR_SECRET = (
    os.getenv("ORCHESTRATOR_SECRET", "").strip()
    or os.getenv("BRAIN_TOKEN", "").strip()
    or os.getenv("API_SECRET", "").strip()
)

WATCHED_BOTS = ["crypto", "actu", "bmed", "nailsbypam", "assistant_perso"]
LLM_ANALYZED_BOTS = {"assistant_perso", "nailsbypam", "actu", "bmed", "crypto"}


def _should_use_secure_cookie(request: Request) -> bool:
    env_val = os.getenv("COOKIE_SECURE", "").strip().lower()
    if env_val in {"1", "true", "yes"}:
        return True
    if env_val in {"0", "false", "no"}:
        return False
    forwarded_proto = (request.headers.get("x-forwarded-proto") or "").strip().lower()
    return forwarded_proto == "https" or request.url.scheme == "https"


def _extract_secret(
    authorization: Optional[str],
    x_orchestrator_secret: Optional[str],
    x_brain_token: Optional[str],
    x_api_key: Optional[str],
    query_secret: Optional[str],
    query_token: Optional[str],
) -> str:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    if authorization and authorization.strip():
        return authorization.strip()
    for candidate in (
        x_orchestrator_secret,
        x_brain_token,
        x_api_key,
        query_secret,
        query_token,
    ):
        if candidate and candidate.strip():
            return candidate.strip()
    return ""


def _verify_orchestrator_secret(
    authorization: Optional[str] = Header(default=None),
    x_orchestrator_secret: Optional[str] = Header(default=None),
    x_brain_token: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None),
    secret: Optional[str] = Query(default=None),
    token: Optional[str] = Query(default=None),
) -> None:
    if not ORCHESTRATOR_SECRET:
        return
    provided = _extract_secret(
        authorization,
        x_orchestrator_secret,
        x_brain_token,
        x_api_key,
        secret,
        token,
    )
    if not provided or not hmac.compare_digest(provided, ORCHESTRATOR_SECRET):
        raise HTTPException(status_code=401, detail="Secret orchestrateur invalide")


async def _autonomous_watchdog_loop():
    """Surveille les 5 satellites avec un seuil de silence par bot."""
    while True:
        try:
            await asyncio.sleep(300)
            for bot_key in WATCHED_BOTS:
                state = manager.bots_state.get(bot_key, {})
                if not state.get("active"):
                    continue
                last_seen = state.get("last_seen")
                threshold = db.SILENCE_THRESHOLDS_MIN.get(bot_key, 30)
                if not last_seen:
                    cmd = manager.enqueue_command(
                        bot_key, "check_tasks",
                        {"reason": "contrôle périodique Cerveau"},
                        source="cerveau_watchdog",
                    )
                    await manager.broadcast({
                        "type": "bot_command", "bot": bot_key, "command": cmd,
                    })
                else:
                    try:
                        dt = datetime.strptime(last_seen, "%Y-%m-%d %H:%M:%S UTC").replace(
                            tzinfo=timezone.utc
                        )
                        age_min = (datetime.now(timezone.utc) - dt).total_seconds() / 60.0
                        if age_min > threshold:
                            manager.record_brain_audit(
                                bot_key,
                                f"ALERTE : aucune activité de {bot_key} depuis {int(age_min)} min.",
                            )
                            await db.upsert_heartbeat_db(
                                bot_key,
                                status="WARNING_SILENCE",
                                summary=f"Aucune activité depuis {int(age_min)} min",
                                metrics={"age_minutes": int(age_min)},
                                last_error=f"Silence > {threshold} min ({int(age_min)} min)",
                            )
                            cmd = manager.enqueue_command(
                                bot_key, "check_tasks",
                                {"reason": f"inactivité {int(age_min)} min"},
                                source="cerveau_watchdog",
                            )
                            await manager.broadcast({
                                "type": "bot_command", "bot": bot_key, "command": cmd,
                            })
                    except Exception:
                        pass
        except asyncio.CancelledError:
            break
        except Exception:
            continue


@asynccontextmanager
async def lifespan(app):
    await db.init_db()
    security.init_fernet()
    security.init_serializer()
    recent_events = await db.get_recent_bot_events_db(limit_per_bot=25)
    manager.hydrate_from_history(recent_events)
    for bot_key, events in recent_events.items():
        if events:
            latest = events[0]
            await db.upsert_heartbeat_db(
                bot_key,
                status=str(latest.get("status", "OK")).upper(),
                summary=str(latest.get("summary") or latest.get("message") or latest.get("type") or "Événement récent"),
                metrics=latest if isinstance(latest, dict) else {},
            )
    watchdog_task = asyncio.create_task(_autonomous_watchdog_loop())
    try:
        yield
    finally:
        watchdog_task.cancel()


app = FastAPI(title="Cerveau", lifespan=lifespan)

allowed_origins = [
    "https://rahfka.github.io",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

app.include_router(crypto_router, prefix="/api/crypto", tags=["Crypto Bot"])


# ---------- Auth dependency ----------

async def require_auth(request: Request):
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        raise HTTPException(401, "Non authentifié")
    try:
        security.verify_session(token)
    except Exception:
        raise HTTPException(401, "Session invalide")
    return True


# ---------- Pages ----------

@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.head("/")
async def root_head():
    return Response(status_code=200)


@app.get("/manifest.json")
async def manifest():
    return FileResponse("static/manifest.json", media_type="application/manifest+json")


@app.get("/sw.js")
async def service_worker():
    return FileResponse("static/sw.js", media_type="application/javascript")


@app.get("/health")
async def health():
    return {"status": "ok"}


# ---------- Auth ----------

class LoginBody(BaseModel):
    password: str


@app.get("/api/auth/status")
async def auth_status(request: Request):
    token = request.cookies.get(SESSION_COOKIE)
    authenticated = False
    if token:
        try:
            security.verify_session(token)
            authenticated = True
        except Exception:
            pass
    pool = db.get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow("SELECT value FROM app_config WHERE key = 'password_hash'")
    return {"authenticated": authenticated, "password_set": row is not None}


@app.post("/api/auth/setup")
async def auth_setup(body: LoginBody, request: Request, response: Response):
    pool = db.get_pool()
    async with pool.acquire() as conn:
        existing = await conn.fetchrow("SELECT value FROM app_config WHERE key = 'password_hash'")
        if existing:
            raise HTTPException(400, "Mot de passe déjà défini")
        hashed = security.hash_password(body.password)
        await conn.execute("INSERT INTO app_config (key, value) VALUES ('password_hash', $1)", hashed)
    token = security.create_session()
    response.set_cookie(
        SESSION_COOKIE, token,
        httponly=True, samesite="strict",
        secure=_should_use_secure_cookie(request),
        max_age=60 * 60 * 24 * 30,
    )
    return {"ok": True}


@app.post("/api/auth/login")
async def auth_login(body: LoginBody, request: Request, response: Response):
    pool = db.get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow("SELECT value FROM app_config WHERE key = 'password_hash'")
    if not row:
        raise HTTPException(400, "Aucun mot de passe défini")
    if not security.verify_password(body.password, row["value"]):
        raise HTTPException(401, "Mot de passe incorrect")
    token = security.create_session()
    response.set_cookie(
        SESSION_COOKIE, token,
        httponly=True, samesite="strict",
        secure=_should_use_secure_cookie(request),
        max_age=60 * 60 * 24 * 30,
    )
    return {"ok": True}


@app.post("/api/auth/logout")
async def auth_logout(response: Response):
    response.delete_cookie(SESSION_COOKIE)
    return {"ok": True}


# ---------- Gestion des clés API ----------

class KeyBody(BaseModel):
    provider: str
    label: str = ""
    key: str


def _serialize_key(row):
    return {
        "id": row["id"],
        "provider": row["provider"],
        "label": row["label"],
        "created_at": row["created_at"].isoformat(),
    }


@app.get("/api/keys")
async def list_keys(_=Depends(require_auth)):
    pool = db.get_pool()
    if pool is None:
        raise HTTPException(503, "Base de données non initialisée")
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT id, provider, label, created_at FROM api_keys ORDER BY provider, created_at DESC"
        )
    return [_serialize_key(r) for r in rows]


@app.post("/api/keys")
async def add_key(body: KeyBody, _=Depends(require_auth)):
    pool = db.get_pool()
    if pool is None:
        raise HTTPException(503, "Base de données non initialisée")
    provider_clean = (body.provider or "").strip().lower()
    label_clean = (body.label or "").strip()
    raw_key = (body.key or "").strip()
    if not provider_clean or not raw_key:
        raise HTTPException(400, "Le fournisseur et la clé API sont requis.")
    try:
        encrypted = security.encrypt(raw_key)
    except Exception as e:
        raise HTTPException(500, f"Erreur de chiffrement de la clé : {e}")
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "INSERT INTO api_keys (provider, label, encrypted_key) VALUES ($1, $2, $3) "
            "RETURNING id, provider, label, created_at",
            provider_clean, label_clean, encrypted,
        )
    return _serialize_key(row)


@app.delete("/api/keys/{key_id}")
async def delete_key(key_id: int, _=Depends(require_auth)):
    pool = db.get_pool()
    if pool is None:
        raise HTTPException(503, "Base de données non initialisée")
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM api_keys WHERE id = $1", key_id)
    return {"ok": True}


@app.get("/api/keys/{key_id}/reveal")
async def reveal_key(key_id: int, _=Depends(require_auth)):
    pool = db.get_pool()
    if pool is None:
        raise HTTPException(503, "Base de données non initialisée")
    async with pool.acquire() as conn:
        row = await conn.fetchrow("SELECT encrypted_key FROM api_keys WHERE id = $1", key_id)
    if not row:
        raise HTTPException(404, "Clé introuvable")
    return {"key": security.decrypt(row["encrypted_key"])}


# ---------- Capabilities (droits bot -> provider) ----------

class CapabilityBody(BaseModel):
    bot_key: str
    provider: str
    enabled: bool = True


@app.get("/api/vault/capabilities")
async def list_capabilities(_=Depends(require_auth)):
    return await db.get_all_bot_capabilities_db()


@app.post("/api/vault/capabilities")
async def upsert_capability(body: CapabilityBody, _=Depends(require_auth)):
    await db.upsert_bot_capability_db(body.bot_key, body.provider, body.enabled)
    return {"ok": True, "capability": body.model_dump()}


@app.delete("/api/vault/capabilities/{bot_key}/{provider}")
async def delete_capability(bot_key: str, provider: str, _=Depends(require_auth)):
    await db.delete_bot_capability_db(bot_key, provider)
    return {"ok": True}


class DelegateBody(BaseModel):
    provider: str
    ttl_seconds: int = 900
    scope: str = "read"


@app.post("/api/vault/delegate")
async def delegate_key(
    body: DelegateBody,
    bot: str,
    _=Depends(_verify_orchestrator_secret),
):
    provider_clean = (body.provider or "").strip().lower()
    if not provider_clean:
        raise HTTPException(400, "Paramètre 'provider' requis")
    resolved_bot = manager._resolve_key(bot)
    allowed = await db.is_bot_capable_db(resolved_bot, provider_clean)
    if not allowed:
        raise HTTPException(
            403,
            f"Le bot '{resolved_bot}' n'a pas la capability '{provider_clean}'. "
            f"Ajoute-la via POST /api/vault/capabilities.",
        )
    token = security.create_delegation_token(
        bot_key=resolved_bot,
        provider=provider_clean,
        scope=body.scope,
        ttl_seconds=body.ttl_seconds,
    )
    return {
        "status": "ok",
        "bot": resolved_bot,
        "provider": provider_clean,
        "token": token,
        "expires_in": body.ttl_seconds,
        "hint": "Présente ce token à BrainBot qui fera l'appel API à ta place.",
    }


class ProxyCallBody(BaseModel):
    provider: str
    url: str
    method: str = "GET"
    headers: dict = {}
    json_body: Optional[dict] = None


# ---------- Bots & Contrôle Cerveau ----------

@app.get("/api/bots")
async def list_bots():
    return {
        "catalog": manager.bots_catalog,
        "bots_state": manager.bots_state,
    }


@app.get("/api/bots/telemetry")
async def get_bots_telemetry():
    heartbeats = await db.get_all_heartbeats_db()
    caps = await db.get_all_bot_capabilities_db()
    return {
        "heartbeats": heartbeats,
        "bots_state": manager.bots_state,
        "capabilities": caps,
    }


@app.get("/api/bots/{bot_name}/detail")
async def get_bot_detail(bot_name: str):
    key = manager._resolve_key(bot_name)
    spec = next((b for b in manager.bots_catalog if b["key"] == key), None)
    state = manager.bots_state.get(key)
    if not spec and not state:
        raise HTTPException(404, "Bot introuvable")
    caps = await db.get_bot_capabilities_db(key)
    return {
        "key": key,
        "catalog": spec or {},
        "state": state or {},
        "capabilities": caps,
    }


class BotControlBody(BaseModel):
    bot: str
    active: bool


@app.post("/api/bots/control")
async def control_bot(body: BotControlBody, _=Depends(require_auth)):
    updated = manager.set_bot_control(body.bot, body.active)
    await manager.broadcast({
        "type": "brain_bot_control",
        "bot": updated["key"],
        "active": updated["active"],
        "state": updated,
        "bots_state": manager.bots_state,
    })
    return {"status": "ok", "bot": updated}


class BotCommandBody(BaseModel):
    command: str
    params: dict = {}


@app.post("/api/bots/{bot_name}/command")
async def send_bot_command(bot_name: str, body: BotCommandBody, _=Depends(require_auth)):
    resolved_key = manager._resolve_key(bot_name)
    cmd = manager.enqueue_command(resolved_key, body.command, body.params, source="dashboard")
    await manager.broadcast({
        "type": "bot_command", "bot": resolved_key, "command": cmd,
    })
    return {"status": "ok", "bot": resolved_key, "command": cmd}


@app.get("/api/bots/{bot_name}/commands")
async def poll_bot_commands(bot_name: str, _=Depends(_verify_orchestrator_secret)):
    resolved_key = manager._resolve_key(bot_name)
    commands = manager.pop_commands(resolved_key)
    await db.upsert_heartbeat_db(
        resolved_key,
        status="OK",
        summary=f"Poll commandes ({len(commands)} reçue(s))",
        metrics={"polled_commands": len(commands)},
    )
    return {"status": "ok", "bot": resolved_key, "commands": commands}


# ---------- Chat / Test du LLM ----------

class PromptBody(BaseModel):
    prompt: str
    provider: str = "auto"


async def _build_runtime_context() -> dict:
    recent_events = await db.get_recent_bot_events_db(limit_per_bot=5)
    return {
        "bots_state": manager.bots_state,
        "last_crypto_scan": manager.last_scan,
        "last_crypto_balance": manager.last_balance,
        "recent_events": recent_events,
    }


@app.post("/api/test-llm")
async def test_llm(body: PromptBody, _=Depends(require_auth)):
    provider = (body.provider or "auto").strip().lower()
    context = await _build_runtime_context()
    try:
        response = await llm_manager.generate_response(
            body.prompt, provider=provider, context=context,
        )
        return {"response": response, "provider": provider}
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/chat")
async def chat_endpoint(body: PromptBody, _=Depends(require_auth)):
    provider = (body.provider or "auto").strip().lower()
    context = await _build_runtime_context()
    try:
        response = await llm_manager.generate_response(
            body.prompt, provider=provider, context=context,
        )
        return {"response": response, "provider": provider}
    except Exception as e:
        return {"response": f"⚠️ Erreur du Cerveau : {str(e)}", "provider": provider}


# ---------- AssistantPerso (route dédiée sans forcer Groq) ----------

class AssistantPersoAskBody(BaseModel):
    prompt: str
    system_instruction: Optional[str] = None
    provider: str = "auto"


@app.post("/api/assistant-perso/ask")
async def assistant_perso_ask(body: AssistantPersoAskBody):
    clean_prompt = (body.prompt or "").strip()
    if not clean_prompt:
        raise HTTPException(400, "Le champ 'prompt' est requis.")

    provider = (body.provider or "auto").strip().lower()
    full_prompt = (
        f"{body.system_instruction.strip()}\n\nQuestion de l'élève :\n{clean_prompt}"
        if body.system_instruction and body.system_instruction.strip()
        else clean_prompt
    )

    try:
        reply = await llm_manager.generate_response(
            full_prompt,
            provider=provider,
            context={"bot": "assistant_perso"},
            use_chat_history=False,
        )
        await _ingest_bot_report(
            "assistant_perso",
            {
                "bot": "assistant_perso",
                "status": "ok",
                "type": "homework_help",
                "summary": "Réponse générée via BrainBot",
                "message": "Réponse générée via BrainBot",
            },
        )
        return {"status": "ok", "response": reply, "provider": provider}
    except Exception as e:
        await _ingest_bot_report(
            "assistant_perso",
            {
                "bot": "assistant_perso",
                "status": "error",
                "type": "ask_error",
                "summary": f"Erreur BrainBot : {e}",
                "message": f"Erreur BrainBot : {e}",
                "error": str(e),
            },
        )
        raise HTTPException(500, str(e))


# ---------- Requête de clé (GET & POST + capabilities + fallback) ----------

class BotRequestKeyBody(BaseModel):
    provider: Optional[str] = None
    bot: Optional[str] = None
    bot_key: Optional[str] = None


async def _resolve_requested_key(provider: Optional[str], bot: Optional[str]) -> dict:
    pool = db.get_pool()
    if pool is None:
        return {"status": "error", "message": "Base de données non initialisée."}

    provider_clean = (provider or "").strip().lower()
    raw_bot = (bot or "").strip()
    resolved_bot = manager._resolve_key(raw_bot) if raw_bot else ""

    if provider_clean and provider_clean != "auto":
        if resolved_bot:
            allowed = await db.is_bot_capable_db(resolved_bot, provider_clean)
            if not allowed:
                return {
                    "status": "error",
                    "message": f"Le bot '{resolved_bot}' n'a pas la capability '{provider_clean}'.",
                }
        providers_to_try = [provider_clean]
    else:
        if resolved_bot:
            caps = await db.get_bot_capabilities_db(resolved_bot)
            providers_to_try = caps if caps else llm_manager.AUTO_PROVIDER_PRIORITY
        else:
            providers_to_try = llm_manager.AUTO_PROVIDER_PRIORITY

    async with pool.acquire() as conn:
        for prov in providers_to_try:
            row = await conn.fetchrow(
                "SELECT encrypted_key FROM api_keys WHERE TRIM(LOWER(provider)) = $1 ORDER BY RANDOM() LIMIT 1",
                prov.strip().lower(),
            )
            if row and row["encrypted_key"]:
                try:
                    decrypted = security.decrypt(row["encrypted_key"])
                except Exception:
                    continue
                if resolved_bot:
                    await db.upsert_heartbeat_db(
                        resolved_bot,
                        status="OK",
                        summary=f"Clé API fournie ({prov})",
                        metrics={"provider": prov},
                    )
                return {
                    "status": "ok",
                    "bot": resolved_bot or None,
                    "provider": prov,
                    "key": decrypted,
                    "api_key": decrypted,
                }

    target_label = provider_clean or ", ".join(providers_to_try)
    return {
        "status": "error",
        "message": f"Aucune clé disponible pour '{target_label}'.",
    }


@app.get("/api/bots/request-key")
async def request_key_get(
    provider: Optional[str] = Query(default=None),
    bot: Optional[str] = Query(default=None),
    bot_key: Optional[str] = Query(default=None),
    _=Depends(_verify_orchestrator_secret),
):
    return await _resolve_requested_key(provider, bot or bot_key)


@app.post("/api/bots/request-key")
async def request_key_post(
    body: Optional[BotRequestKeyBody] = None,
    provider: Optional[str] = Query(default=None),
    bot: Optional[str] = Query(default=None),
    bot_key: Optional[str] = Query(default=None),
    _=Depends(_verify_orchestrator_secret),
):
    eff_provider = (body.provider if body and body.provider else provider)
    eff_bot = (body.bot if body and body.bot else None) or (body.bot_key if body and body.bot_key else None) or bot or bot_key
    return await _resolve_requested_key(eff_provider, eff_bot)


# ---------- Réception des pronostics BMED ----------

BMED_PREDICTIONS_FILE = "bmed_predictions.json"


@app.post("/api/predictions")
async def receive_bmed_predictions(
    request: Request,
    _=Depends(_verify_orchestrator_secret),
):
    raw_body = await request.json()
    payload = raw_body if isinstance(raw_body, dict) else {"predictions": raw_body}
    predictions = payload.get("predictions", [])
    count = payload.get("count", len(predictions) if isinstance(predictions, list) else 0)

    with open(BMED_PREDICTIONS_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    event_payload = {
        "bot": "bmed",
        "status": "ok",
        "type": "predictions_update",
        "summary": f"{count} pronostic(s) reçu(s) depuis BMED",
        "message": f"{count} pronostic(s) reçu(s) depuis BMED",
        "count": count,
        "generated_at": payload.get("generated_at"),
    }
    await _ingest_bot_report("bmed", event_payload)
    return {"status": "ok", "bot": "bmed", "received": count}


@app.get("/api/predictions")
async def get_bmed_predictions():
    try:
        with open(BMED_PREDICTIONS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"source": "BMED", "count": 0, "predictions": []}


# ---------- Réception des rapports satellite ----------

class BotReportBody(BaseModel):
    bot: str
    status: str = "ok"
    active: Optional[bool] = None
    message: str = ""
    details: dict = {}
    timestamp: Optional[str] = None


async def _ingest_bot_report(bot_name: str, payload: dict) -> str:
    resolved_key = manager._resolve_key(bot_name)
    normalized_payload = dict(payload)
    if normalized_payload.get("message") and not normalized_payload.get("summary"):
        normalized_payload["summary"] = normalized_payload["message"]
    if str(normalized_payload.get("status", "")).lower() == "error" and not normalized_payload.get("error"):
        normalized_payload["error"] = normalized_payload.get("message") or "Erreur signalée par le bot"

    manager.record_bot_event(resolved_key, normalized_payload)
    await db.record_bot_event_db(resolved_key, normalized_payload)

    hb_status = str(
        normalized_payload.get("status")
        or ("ERROR" if normalized_payload.get("error") else "OK")
    ).upper()
    hb_summary = str(
        normalized_payload.get("message")
        or normalized_payload.get("summary")
        or normalized_payload.get("type")
        or f"Rapport reçu ({resolved_key})"
    )
    hb_error = normalized_payload.get("error") or normalized_payload.get("last_error")
    await db.upsert_heartbeat_db(
        resolved_key,
        status=hb_status,
        summary=hb_summary[:300],
        metrics=normalized_payload,
        last_error=str(hb_error) if hb_error else None,
    )

    if resolved_key in LLM_ANALYZED_BOTS:
        asyncio.create_task(llm_manager.analyze_bot_event_autonomously(resolved_key, normalized_payload))

    await manager.broadcast({
        "type": "bot_event",
        "bot": resolved_key,
        "data": normalized_payload,
        "bot_state": manager.bots_state.get(resolved_key, {}),
        "bots_state": manager.bots_state,
    })
    return resolved_key


@app.post("/api/report")
async def receive_bot_report(
    body: BotReportBody,
    _=Depends(_verify_orchestrator_secret),
):
    payload = body.model_dump()
    resolved_key = await _ingest_bot_report(body.bot, payload)
    return {"ok": True, "status": "ok", "bot": resolved_key}


@app.post("/api/bots/{bot_name}/event")
async def bot_generic_event(
    bot_name: str,
    request: Request,
    _=Depends(_verify_orchestrator_secret),
):
    raw_body = await request.json()
    payload = raw_body if isinstance(raw_body, dict) else {"value": raw_body}
    resolved_key = await _ingest_bot_report(bot_name, payload)
    return {"status": "ok", "bot": resolved_key}


# ---------- Gestion de la Mémoire des Bots ----------

class BotMemoryBody(BaseModel):
    bot_name: str
    role: str
    details: str


@app.get("/api/memory")
async def list_bot_memory(_=Depends(require_auth)):
    pool = db.get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT bot_name, role, details, updated_at FROM bots_memory ORDER BY bot_name"
        )
    return [
        {
            "bot_name": r["bot_name"],
            "role": r["role"],
            "details": r["details"],
            "updated_at": r["updated_at"].isoformat(),
        }
        for r in rows
    ]


@app.post("/api/memory")
async def save_bot_memory(body: BotMemoryBody, _=Depends(require_auth)):
    await db.upsert_bot_memory(body.bot_name, body.role, body.details)
    return {"ok": True}


@app.delete("/api/memory/{bot_name}")
async def delete_bot_memory(bot_name: str, _=Depends(require_auth)):
    pool = db.get_pool()
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM bots_memory WHERE bot_name = $1", bot_name.strip())
    return {"ok": True}


# ---------- WebSocket (Temps réel global) ----------

async def _ws_handler(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            raw_text = await websocket.receive_text()
            try:
                msg = json.loads(raw_text)
            except Exception:
                continue
            if isinstance(msg, dict) and msg.get("type") == "brain_bot_control":
                bot_key = str(msg.get("bot", "")).strip()
                active = bool(msg.get("active", False))
                if bot_key:
                    updated = manager.set_bot_control(bot_key, active)
                    await manager.broadcast({
                        "type": "brain_bot_control",
                        "bot": updated["key"],
                        "active": updated["active"],
                        "state": updated,
                        "bots_state": manager.bots_state,
                    })
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception:
        manager.disconnect(websocket)


@app.websocket("/ws/crypto")
async def websocket_crypto(websocket: WebSocket):
    await _ws_handler(websocket)


@app.websocket("/ws/planets")
async def websocket_planets(websocket: WebSocket):
    await _ws_handler(websocket)
