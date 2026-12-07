"""Frozen collection, materialization, and validation for the real-page lot."""

import argparse
import datetime
import hashlib
import json
import time
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from .collect_real import USER_AGENT, _minimal_product
from .fiche_prouvee.data import canonical
from .real_draw import CHAIN_HASH, ROUND, draw

COLLECTION_START_UTC = "2026-12-06T16:35:14Z"
COLLECTION_END_UTC = "2026-12-07T20:00:00Z"
RETRY_DELAYS_SECONDS = (0, 5, 20)
RATE_LIMIT_DELAYS_SECONDS = (60, 120, 240)
PACING_SECONDS = 3
REQUEST_TIMEOUT_SECONDS = 20
COLLECTION_POLICY = "paced-3s; retry 0-5-20; HTTP 429 backoff 60-120-240"
# P2J network guard: two independent third parties, each tried twice with a 5-second timeout.
PROBE_URLS = ("https://www.google.com/generate_204", "https://cp.cloudflare.com/generate_204")
PROBE_ATTEMPTS = 2
PROBE_TIMEOUT_SECONDS = 5
PROBE_EVERY_REQUESTS = 20
PROBE_AFTER_CONSECUTIVE_URLERRORS = 3
_sleep = time.sleep


class _JsonLdParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.reading = False
        self.blocks = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        self.reading = tag == "script" and values.get("type", "").casefold() == "application/ld+json"
        if self.reading:
            self.blocks.append("")

    def handle_endtag(self, tag):
        if tag == "script":
            self.reading = False

    def handle_data(self, data):
        if self.reading:
            self.blocks[-1] += data


def _request(url, accept):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return response.read(), response.headers.get_content_type()


class CollectionFailure(RuntimeError):
    """A catalog fetch that exhausted its retries, with the HTTP status or error type of every attempt."""

    def __init__(self, attempts):
        super().__init__(f"collection failed after {len(attempts)} attempts: {attempts}")
        self.attempts = attempts


def _attempt_label(error):
    code = getattr(error, "code", None)
    return code if isinstance(code, int) else type(error).__name__


def _fetch_with_retries(url, accept, sleeper=None):
    """Fetch once, retry other errors after 5 and 20 s, and back off 60, 120 and 240 s on HTTP 429."""
    sleeper = sleeper or _sleep
    ordinary = iter(RETRY_DELAYS_SECONDS[1:])
    rate_limited = iter(RATE_LIMIT_DELAYS_SECONDS)
    attempts = []
    while True:
        try:
            body, content_type = _request(url, accept)
        except Exception as error:
            attempts.append(_attempt_label(error))
            delay = next(rate_limited if attempts[-1] == 429 else ordinary, None)
            if delay is None:
                raise CollectionFailure(attempts) from error
            sleeper(delay)
            continue
        attempts.append(200)
        return body, content_type, attempts


class NetworkGuardFailure(RuntimeError):
    """Both independent third parties failed: the collection stops and writes no archive."""

    def __init__(self, entry):
        super().__init__(f"network guard failed at {entry['at_utc']} ({entry['reason']}); no archive is written")
        self.entry = entry


def _probe_request(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=PROBE_TIMEOUT_SECONDS) as response:
        return response.status


def _probe_third_party(url):
    attempts = []
    for _ in range(PROBE_ATTEMPTS):
        try:
            status = _probe_request(url)
        except Exception as error:
            attempts.append(_attempt_label(error))
            continue
        attempts.append(status)
        if 200 <= status < 300:
            return {"url": url, "ok": True, "attempts": attempts}
    return {"url": url, "ok": False, "attempts": attempts}


def network_probe(reason, log):
    """Probe both third parties; fail only when both fail, after logging the time and every result."""
    results = [_probe_third_party(url) for url in PROBE_URLS]
    entry = {"at_utc": _utc_now(), "reason": reason, "ok": any(row["ok"] for row in results), "third_parties": results}
    log(entry)
    if not entry["ok"]:
        raise NetworkGuardFailure(entry)
    return entry


def _utc_now():
    """Read the system clock; collection never accepts a caller-supplied timestamp."""
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def collect_catalogs(pool, probe_log_path=None):
    """Collect every preregistered catalog once under the frozen retry policy and network guard.

    The guard probes at start, before the next catalog once 20 catalog requests have been made since the last
    probe, and after 3 consecutive URLError attempts. If both third parties fail, NetworkGuardFailure stops the
    collection and no archive is returned. Every probe's time and result is appended to probe_log_path.
    """
    retrieved_at_utc = _utc_now()
    if not COLLECTION_START_UTC <= retrieved_at_utc <= COLLECTION_END_UTC:
        raise ValueError("catalog collection is outside the preregistered UTC window")
    probes = []

    def log(entry):
        probes.append(entry)
        if probe_log_path is not None:
            with Path(probe_log_path).open("a") as stream:
                stream.write(json.dumps(entry, sort_keys=True) + "\n")

    network_probe("start", log)
    rows = []
    requests_since_probe = 0
    urlerror_streak = 0
    for position, domain in enumerate(pool["domains"]):
        if position:
            _sleep(PACING_SECONDS)
        if requests_since_probe >= PROBE_EVERY_REQUESTS:
            network_probe(f"every {PROBE_EVERY_REQUESTS} requests", log)
            requests_since_probe = 0
        attempts = None
        try:
            body, content_type, attempts = _fetch_with_retries(
                f"https://{domain}/products.json?limit=250", "application/json,*/*"
            )
            payload = json.loads(body)
            products = payload.get("products") if isinstance(payload, dict) else None
            if not isinstance(products, list):
                raise ValueError("catalog response has no products list")
            rows.append(
                {
                    "domain": domain,
                    "status": "ok",
                    "raw_sha256": hashlib.sha256(body).hexdigest(),
                    "content_type": content_type,
                    "http_attempts": attempts,
                    "products": [_minimal_product(product) for product in products if isinstance(product, dict)],
                }
            )
        except Exception as error:
            if isinstance(error, CollectionFailure):
                attempts = error.attempts
            rows.append(
                {
                    "domain": domain,
                    "status": "fetch_failure",
                    "error_type": type(error).__name__,
                    "http_attempts": attempts,
                    "products": [],
                }
            )
        labels = attempts or ["unrecorded"]
        requests_since_probe += len(labels)
        for label in labels:
            urlerror_streak = urlerror_streak + 1 if label == "URLError" else 0
        if urlerror_streak >= PROBE_AFTER_CONSECUTIVE_URLERRORS:
            network_probe(f"{PROBE_AFTER_CONSECUTIVE_URLERRORS} consecutive URLError", log)
            urlerror_streak = 0
    completed_at_utc = _utc_now()
    if completed_at_utc > COLLECTION_END_UTC:
        raise ValueError("catalog collection finished after the preregistered UTC window")
    return {
        "schema_version": 1,
        "retrieved_at_utc": retrieved_at_utc,
        "completed_at_utc": completed_at_utc,
        "timestamp_source": "system UTC clock at execution",
        "policy": COLLECTION_POLICY,
        "network_guard": {"probe_urls": list(PROBE_URLS), "probes": probes},
        "catalogs": rows,
    }


def _currency_from_html(body):
    parser = _JsonLdParser()
    parser.feed(body.decode("utf-8", errors="replace"))
    currencies = set()

    def visit(value):
        if isinstance(value, dict):
            currency = value.get("priceCurrency")
            if isinstance(currency, str) and currency:
                currencies.add(currency)
            for nested in value.values():
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    for block in parser.blocks:
        try:
            visit(json.loads(block))
        except json.JSONDecodeError:
            continue
    return next(iter(currencies)) if len(currencies) == 1 else None, sorted(currencies)


def build_bundle(pool, archive, beacon, fetch_html=_request):
    """Materialize exactly the drawn shops and handles, preserving every failure."""
    if beacon.get("round") != ROUND or beacon.get("chain_hash") != CHAIN_HASH or beacon.get("simulation"):
        raise ValueError("beacon does not identify the preregistered production round")
    signature = beacon.get("signature")
    randomness = beacon.get("randomness")
    if not isinstance(signature, str) or hashlib.sha256(bytes.fromhex(signature)).hexdigest() != randomness:
        raise ValueError("beacon signature does not hash to randomness")
    catalogs = archive.get("catalogs", [])
    if len(catalogs) != len(pool["domains"]):
        raise ValueError("archive cardinality differs from the frozen pool")
    by_domain = {row.get("domain"): row for row in catalogs}
    if set(by_domain) != set(pool["domains"]):
        raise ValueError("archive domains differ from the frozen pool")
    products = {domain: by_domain[domain].get("products", []) for domain in pool["domains"]}
    selection = draw(randomness, pool, products)
    snapshots = []
    for row in selection:
        catalog = by_domain[row["domain"]]
        if row["handle"] is None:
            snapshots.append({"domain": row["domain"], "handle": None, "status": "catalog_failure"})
            continue
        matches = [product for product in catalog["products"] if product.get("handle") == row["handle"]]
        if len(matches) != 1:
            snapshots.append({"domain": row["domain"], "handle": row["handle"], "status": "handle_failure"})
            continue
        product = matches[0]
        flags = []
        try:
            body, _ = fetch_html(
                f"https://{row['domain']}/products/{row['handle']}", "text/html,application/xhtml+xml"
            )
            currency, currencies = _currency_from_html(body)
            product = dict(product)
            product["jsonld_currency"] = currency
            if len(currencies) > 1:
                flags.append("multiple_jsonld_currencies")
        except Exception:
            flags.append("jsonld_fetch_failure")
        snapshots.append(
            {
                "schema_version": 1,
                "domain": row["domain"],
                "handle": row["handle"],
                "status": "ok",
                "raw_sha256": catalog.get("raw_sha256"),
                "structured_product": product,
                "indeterminate": flags,
            }
        )
    bundle = {
        "schema_version": 1,
        "round": ROUND,
        "chain_hash": CHAIN_HASH,
        "randomness": randomness,
        "beacon": beacon,
        "catalog_archive": archive,
        "archive_sha256": hashlib.sha256((canonical(archive) + "\n").encode()).hexdigest(),
        "draw": selection,
        "snapshots": snapshots,
    }
    validate_bundle(bundle, pool, archive)
    return bundle


def validate_bundle(bundle, pool, archive):
    """Refuse any bundle that differs from its beacon, archive, or deterministic draw."""
    if bundle.get("round") != ROUND or bundle.get("chain_hash") != CHAIN_HASH:
        raise ValueError("bundle beacon identity differs from preregistration")
    beacon = bundle.get("beacon", {})
    signature = beacon.get("signature")
    if (
        beacon.get("round") != ROUND
        or beacon.get("chain_hash") != CHAIN_HASH
        or beacon.get("randomness") != bundle.get("randomness")
        or beacon.get("simulation")
        or not isinstance(signature, str)
        or hashlib.sha256(bytes.fromhex(signature)).hexdigest() != bundle.get("randomness")
    ):
        raise ValueError("bundle does not carry the exact production beacon")
    if len(bundle.get("snapshots", [])) != 60 or len(bundle.get("draw", [])) != 60:
        raise ValueError("bundle must contain exactly 60 drawn shops and snapshots")
    if len({row.get("domain") for row in bundle["draw"]}) != 60:
        raise ValueError("bundle draw contains duplicate shops")
    by_domain = {row["domain"]: row.get("products", []) for row in archive["catalogs"]}
    expected = draw(bundle["randomness"], pool, by_domain)
    if bundle["draw"] != expected:
        raise ValueError("bundle draw differs from beacon-derived selection")
    observed = [(row.get("domain"), row.get("handle")) for row in bundle["snapshots"]]
    wanted = [(row["domain"], row["handle"]) for row in expected]
    if observed != wanted:
        raise ValueError("bundle snapshots differ from drawn shops or handles")
    expected_archive_sha = hashlib.sha256((canonical(archive) + "\n").encode()).hexdigest()
    if bundle.get("archive_sha256") != expected_archive_sha:
        raise ValueError("bundle archive fingerprint differs")
    return bundle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", required=True)
    parser.add_argument("--archive")
    parser.add_argument("--beacon")
    parser.add_argument("--collect-catalogs", action="store_true")
    parser.add_argument("--probe-log")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    pool = json.loads(Path(args.pool).read_text())
    if args.collect_catalogs:
        if args.archive or args.beacon:
            raise ValueError("catalog collection does not accept archive or beacon inputs")
        if not args.probe_log:
            raise ValueError("catalog collection requires --probe-log for the network guard")
        archive = collect_catalogs(pool, probe_log_path=args.probe_log)
        Path(args.output).write_text(canonical(archive) + "\n")
        return
    if not args.archive or not args.beacon:
        raise ValueError("materialization requires --archive and --beacon")
    archive = json.loads(Path(args.archive).read_text())
    beacon = json.loads(Path(args.beacon).read_text())
    Path(args.output).write_text(canonical(build_bundle(pool, archive, beacon)) + "\n")


if __name__ == "__main__":
    main()
