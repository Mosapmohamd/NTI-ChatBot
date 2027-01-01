"""What a visitor may see when a request fails.

Every error response body is {"detail": "<a sentence for the visitor>"}. Details come from two places:

- ``PublicHTTPException``: a route raises it with text written for the visitor (session expired,
  recording too quiet, ...). That text is returned as is.
- Anything else (a plain ``HTTPException``, FastAPI's request validation, Starlette's 404/405, an
  unhandled exception): the body is the generic sentence for its status code. The original
  detail, validation errors and tracebacks are logged on the server, never returned.

So a new route cannot leak an exception message, a file path or a provider URL by accident; it has
to opt in by raising ``PublicHTTPException``.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)

GENERIC_DETAIL = "Something went wrong. Please try again shortly."

PUBLIC_DETAILS: dict[int, str] = {
    400: "The request could not be processed. Please try again.",
    401: "You are not allowed to do this.",
    403: "You are not allowed to do this.",
    404: "The page or resource you asked for was not found.",
    405: "This action is not supported.",
    408: "The request took too long. Please try again.",
    409: "This was already done.",
    410: "This chat session has expired. Please start a new conversation.",
    413: "The upload is too large.",
    415: "This file type is not supported.",
    422: "The request could not be processed. Please check your input and try again.",
    429: "Too many requests. Please try again later.",
    500: GENERIC_DETAIL,
    502: GENERIC_DETAIL,
    503: "The service is temporarily busy. Please try again in a moment.",
    504: "The request took too long. Please try again.",
}


def public_detail(status_code: int) -> str:
    """The generic visitor sentence for a status code."""
    if status_code in PUBLIC_DETAILS:
        return PUBLIC_DETAILS[status_code]
    if 400 <= status_code < 500:
        return PUBLIC_DETAILS[400]
    return GENERIC_DETAIL


class PublicHTTPException(HTTPException):
    """An HTTP error whose ``detail`` was written for the visitor and may be shown to them."""

    def __init__(self, status_code: int, detail: str, headers: dict[str, str] | None = None) -> None:
        super().__init__(status_code=status_code, detail=detail, headers=headers)


def _response(status_code: int, detail: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": detail}, headers=headers)


def install_error_handlers(app: FastAPI) -> None:
    """Register the handlers that keep technical details out of every error response."""

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException):
        headers = getattr(exc, "headers", None)
        if isinstance(exc, PublicHTTPException) and isinstance(exc.detail, str):
            return _response(exc.status_code, exc.detail, headers)
        if exc.status_code >= 500:
            logger.error("HTTP %s on %s %s: %s", exc.status_code, request.method, request.url.path, exc.detail)
        else:
            logger.info("HTTP %s on %s %s: %s", exc.status_code, request.method, request.url.path, exc.detail)
        return _response(exc.status_code, public_detail(exc.status_code), headers)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        # Only where and why: the rejected input itself may carry the visitor's text.
        problems = [(".".join(str(p) for p in err.get("loc", ())), err.get("type")) for err in exc.errors()]
        logger.info("422 on %s %s: %s", request.method, request.url.path, problems)
        return _response(422, public_detail(422))

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return _response(500, GENERIC_DETAIL)
