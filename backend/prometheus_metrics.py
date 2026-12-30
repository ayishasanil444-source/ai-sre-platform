
import time

from fastapi import FastAPI
from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    make_asgi_app,
)


# ==================================================
# 1. HTTP METRICS
# ==================================================

REQUEST_COUNT = Counter(
    "ai_sre_http_requests_total",
    "Total number of HTTP requests",
    ["method", "path", "status_code"],
)

REQUEST_DURATION = Histogram(
    "ai_sre_http_request_duration_seconds",
    "HTTP request processing duration in seconds",
    ["method", "path"],
)

ACTIVE_REQUESTS = Gauge(
    "ai_sre_http_active_requests",
    "Number of HTTP requests currently being processed",
)


# ==================================================
# 2. INCIDENT AND ANOMALY METRICS
# ==================================================

INCIDENTS_CREATED = Counter(
    "ai_sre_incidents_created_total",
    "Total number of successfully created incidents",
    ["source", "severity"],
)

ANOMALY_OBSERVATIONS = Counter(
    "ai_sre_anomaly_observations_total",
    "Total number of anomalous observations detected",
    ["source"],
)

INCIDENT_STATUS_TRANSITIONS = Counter(
    "ai_sre_incident_status_transitions_total",
    "Total number of incident status transitions",
    ["from_status", "to_status"],
)


def record_incident_created(source: str, severity: str):
    """Record an incident after its database transaction succeeds."""
    INCIDENTS_CREATED.labels(
        source=source,
        severity=severity.lower(),
    ).inc()


def record_anomaly_observations(source: str, count: int):
    """Record the number of anomalous observations successfully saved."""
    if count > 0:
        ANOMALY_OBSERVATIONS.labels(
            source=source,
        ).inc(count)


def record_incident_status_transition(
    previous_status: str,
    new_status: str,
):
    """Record a successfully committed incident status change."""
    INCIDENT_STATUS_TRANSITIONS.labels(
        from_status=previous_status.lower(),
        to_status=new_status.lower(),
    ).inc()


# ==================================================
# 3. AI INVESTIGATION METRICS
# ==================================================

INVESTIGATIONS_TOTAL = Counter(
    "ai_sre_investigations_total",
    "Total number of AI incident investigations",
    ["outcome"],
)

INVESTIGATION_DURATION = Histogram(
    "ai_sre_investigation_duration_seconds",
    "Time taken to complete an AI incident investigation",
    buckets=(1, 2, 5, 10, 20, 30, 60, 120, 300),
)

ACTIVE_INVESTIGATIONS = Gauge(
    "ai_sre_active_investigations",
    "Number of AI investigations currently running",
)


def start_investigation():
    """Mark an investigation as active and return its start time."""
    ACTIVE_INVESTIGATIONS.inc()
    return time.perf_counter()


def finish_investigation(start_time: float, outcome: str):
    """Record the outcome and duration of an investigation."""
    INVESTIGATIONS_TOTAL.labels(
        outcome=outcome,
    ).inc()

    INVESTIGATION_DURATION.observe(
        time.perf_counter() - start_time
    )

    ACTIVE_INVESTIGATIONS.dec()


# ==================================================
# 4. HTTP METRICS MIDDLEWARE
# ==================================================

class PrometheusMiddleware:

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Avoid counting Prometheus scrape requests.
        if scope.get("path", "").rstrip("/") == "/metrics":
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "UNKNOWN")
        start_time = time.perf_counter()

        ACTIVE_REQUESTS.inc()

        async def send_wrapper(message):

            if message["type"] == "http.response.start":

                status_code = str(message["status"])

                route = scope.get("route")
                path = getattr(route, "path", "unmatched")

                REQUEST_COUNT.labels(
                    method=method,
                    path=path,
                    status_code=status_code,
                ).inc()

                REQUEST_DURATION.labels(
                    method=method,
                    path=path,
                ).observe(
                    time.perf_counter() - start_time
                )

            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)

        finally:
            ACTIVE_REQUESTS.dec()


# ==================================================
# 5. PROMETHEUS SETUP
# ==================================================

def setup_prometheus(app: FastAPI):

    app.add_middleware(PrometheusMiddleware)

    app.mount(
        "/metrics",
        make_asgi_app(),
    )
