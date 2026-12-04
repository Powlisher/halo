"""Build the public-store pool and minimal development snapshots."""

import argparse
import csv
import gzip
import hashlib
import json
import time
import urllib.parse
import urllib.request
import urllib.robotparser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .fiche_prouvee.data import canonical

USER_AGENT = "HaloFicheProuveeResearch/1.0 (public benchmark; contact Powlisher@users.noreply.github.com)"
SOURCE_SHA256 = "f792d3d02681a318609c2093dcf8ae380b4e01cb20005dc7c5e44e9b1d5da818"
SOURCE_URL = (
    "https://raw.githubusercontent.com/growthenginenowoslawski/shopify-master-list/"
    "main/shopify_master_list.csv.gz"
)
POOL_SALT = "halo-real-pool-v1"


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def source_candidates(path, limit):
    """Select source rows without using merchant names or estimated attributes."""
    if _sha256(path) != SOURCE_SHA256:
        raise ValueError("candidate source digest does not match the frozen source")
    domains = []
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            try:
                products = int(row["products_sold"])
            except (TypeError, ValueError):
                continue
            if row["platform"] == "Shopify" and row["status"] == "Active" and products > 0:
                domain = row["domain"].strip().lower()
                if domain and "/" not in domain:
                    key = hashlib.sha256(f"{POOL_SALT}\0{domain}".encode()).hexdigest()
                    domains.append((key, domain))
    return [domain for _, domain in sorted(domains)[:limit]]


def _request(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json,*/*"})
    with urllib.request.urlopen(request, timeout=20) as response:
        return response.read(), response.headers.get_content_type()


def fetch_domain(domain):
    """Fetch robots.txt, then one bounded public catalog request for a domain."""
    base = f"https://{domain}"
    parser = urllib.robotparser.RobotFileParser()
    parser.set_url(f"{base}/robots.txt")
    try:
        robots, _ = _request(parser.url)
        parser.parse(robots.decode("utf-8", errors="replace").splitlines())
    except Exception:
        return None
    target = f"{base}/products.json?limit=250"
    if not parser.can_fetch(USER_AGENT, target):
        return None
    time.sleep(1.05)
    try:
        body, content_type = _request(target)
        payload = json.loads(body)
    except Exception:
        return None
    products = payload.get("products") if isinstance(payload, dict) else None
    if not isinstance(products, list) or not products:
        return None
    return {
        "domain": domain,
        "products_url_path": "/products.json?limit=250",
        "raw_sha256": hashlib.sha256(body).hexdigest(),
        "content_type": content_type,
        "products": products,
    }


def _minimal_product(product):
    variant_keys = ("title", "price", "available", "sku", "grams", "option1", "option2", "option3")
    variants = [
        {key: variant.get(key) for key in variant_keys}
        for variant in product.get("variants", [])
        if isinstance(variant, dict)
    ]
    options = [
        {"name": option.get("name"), "position": option.get("position")}
        for option in product.get("options", [])
        if isinstance(option, dict)
    ]
    return {
        "handle": product.get("handle"),
        "title": product.get("title"),
        "vendor": product.get("vendor"),
        "product_type": product.get("product_type"),
        "variants": variants,
        "options": options,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--candidate-limit", type=int, default=600)
    parser.add_argument("--pool-size", type=int, default=180)
    parser.add_argument("--dev-size", type=int, default=20)
    args = parser.parse_args()
    candidates = source_candidates(args.source, args.candidate_limit)
    with ThreadPoolExecutor(max_workers=24) as executor:
        fetched = [value for value in executor.map(fetch_domain, candidates) if value is not None]
    if len(fetched) < args.pool_size + args.dev_size:
        raise RuntimeError(f"only {len(fetched)} eligible stores; need {args.pool_size + args.dev_size}")
    fetched.sort(key=lambda row: hashlib.sha256(f"{POOL_SALT}\0{row['domain']}".encode()).hexdigest())
    dev_rows = fetched[: args.dev_size]
    pool_rows = fetched[args.dev_size : args.dev_size + args.pool_size]
    output = Path(args.output)
    dev_directory = output / "dev"
    dev_directory.mkdir(parents=True, exist_ok=True)
    retrieved_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for index, row in enumerate(dev_rows):
        product = sorted(row["products"], key=lambda item: (str(item.get("handle", "")), canonical(item)))[0]
        snapshot = {
            "schema_version": 1,
            "domain": row["domain"],
            "status": "ok",
            "retrieved_at": retrieved_at,
            "raw_sha256": row["raw_sha256"],
            "source_path": row["products_url_path"],
            "structured_product": _minimal_product(product),
            "indeterminate": [],
        }
        (dev_directory / f"{index:02d}.json").write_text(canonical(snapshot) + "\n")
    pool = {
        "schema_version": 1,
        "source_url": SOURCE_URL,
        "source_sha256": SOURCE_SHA256,
        "selection_salt": POOL_SALT,
        "procedure": "Shopify AND Active AND products_sold>0; sha256(salt\\0domain); robots-allowed products.json; first eligible after dev exclusion",
        "dev_exclusions": [row["domain"] for row in dev_rows],
        "domains": [row["domain"] for row in pool_rows],
    }
    (output / "pool.json").write_text(canonical(pool) + "\n")


if __name__ == "__main__":
    main()
