"""Deterministic drand-to-shop-and-product sampling for the real-page lot."""

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

from .fiche_prouvee.data import canonical

CHAIN_HASH = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
ROUND = 34_609_012
ROUND_TIME = 1_796_630_400
FALLBACK_ROUND = 34_637_812
FALLBACK_ROUND_TIME = 1_796_716_800
USER_AGENT = "HaloFicheProuveeResearch/1.0 (public benchmark; contact Powlisher@users.noreply.github.com)"


class HashStream:
    def __init__(self, randomness):
        self.randomness = bytes.fromhex(randomness)
        self.counter = 0

    def integer(self, upper):
        if upper <= 0:
            raise ValueError("upper bound must be positive")
        while True:
            block = hashlib.sha256(self.randomness + self.counter.to_bytes(8, "big")).digest()
            self.counter += 1
            value = int.from_bytes(block, "big")
            ceiling = (1 << 256) - ((1 << 256) % upper)
            if value < ceiling:
                return value % upper


def sample_indices(randomness, population, count):
    """Sample without replacement using a SHA-256 counter stream."""
    if count > population:
        raise ValueError("sample exceeds population")
    values = list(range(population))
    stream = HashStream(randomness)
    for index in range(count):
        swap = index + stream.integer(population - index)
        values[index], values[swap] = values[swap], values[index]
    return values[:count], stream


def draw(randomness, pool, products_by_domain, count=60):
    """Select shops then one canonical handle-sorted product per shop."""
    indices, _ = sample_indices(randomness, len(pool["domains"]), count)
    rows = []
    for pool_index in indices:
        domain = pool["domains"][pool_index]
        products = products_by_domain.get(domain, [])
        products = sorted(products, key=lambda row: (str(row.get("handle", "")), canonical(row)))
        if products:
            product_stream = HashStream(hashlib.sha256(bytes.fromhex(randomness) + b"\0product\0" + domain.encode()).hexdigest())
            product_index = product_stream.integer(len(products))
            handle = products[product_index].get("handle")
        else:
            product_index = None
            handle = None
        rows.append({"pool_index": pool_index, "domain": domain, "product_index": product_index, "handle": handle})
    return rows


def fetch_beacon(now=None):
    """Fetch and retain the complete preregistered beacon response after its expected time."""
    if (time.time() if now is None else now) < ROUND_TIME:
        raise RuntimeError("registered drand round is still in the future")
    url = f"https://api.drand.sh/{CHAIN_HASH}/public/{ROUND}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=20) as response:
        payload = json.load(response)
    if (
        payload.get("round") != ROUND
        or not isinstance(payload.get("randomness"), str)
        or not isinstance(payload.get("signature"), str)
    ):
        raise ValueError("drand response does not match the registered round")
    return {**payload, "chain_hash": CHAIN_HASH, "simulation": False}


def fetch_round(now=None):
    """Return randomness from the complete preregistered beacon response."""
    return fetch_beacon(now)["randomness"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool")
    parser.add_argument("--products")
    parser.add_argument("--output")
    parser.add_argument("--beacon-output")
    parser.add_argument("--fake-randomness", help="64 lowercase hex characters; tests only")
    args = parser.parse_args()
    if args.beacon_output:
        if args.pool or args.products or args.output or args.fake_randomness:
            raise ValueError("beacon fetch does not accept draw or simulation arguments")
        Path(args.beacon_output).write_text(canonical(fetch_beacon()) + "\n")
        return
    if not args.pool or not args.products or not args.output:
        raise ValueError("draw requires --pool, --products, and --output")
    simulated = args.fake_randomness is not None
    randomness = args.fake_randomness or fetch_round()
    if len(randomness) != 64 or any(character not in "0123456789abcdef" for character in randomness):
        raise ValueError("randomness must be 32 lowercase hex bytes")
    pool = json.loads(Path(args.pool).read_text())
    products = json.loads(Path(args.products).read_text())
    artifact = {
        "round": None if simulated else ROUND,
        "simulation": simulated,
        "randomness": randomness,
        "rows": draw(randomness, pool, products),
    }
    Path(args.output).write_text(canonical(artifact) + "\n")


if __name__ == "__main__":
    main()
