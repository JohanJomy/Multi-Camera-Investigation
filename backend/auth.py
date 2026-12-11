import hmac
from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel

import config
import db

router = APIRouter(prefix="/api", tags=["auth"])


class LoginRequest(BaseModel):
    username: str
    password: str


def require_user(request: Request) -> str:
    user = request.session.get("user")
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
        )
    return user


@router.post("/login")
def login(body: LoginRequest, request: Request):
    valid_user = hmac.compare_digest(body.username, config.APP_USER)
    valid_pass = hmac.compare_digest(body.password, config.APP_PASSWORD)
    if not (valid_user and valid_pass):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )

    request.session["user"] = body.username
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            db.write_audit(cur, body.username, "login", "user", body.username)
        conn.commit()
    return {"username": body.username}


@router.post("/logout")
def logout(request: Request):
    user = request.session.get("user")
    request.session.clear()
    if user:
        with db.get_conn() as conn:
            with conn.cursor() as cur:
                db.write_audit(cur, user, "logout", "user", user)
            conn.commit()
    return {"ok": True}


@router.get("/me")
def me(request: Request):
    user = require_user(request)
    return {"username": user}

