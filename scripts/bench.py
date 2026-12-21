#!/usr/bin/env python3
"""Mesure le débit d'un modèle Ollama.

Stdlib uniquement, aucune dépendance à installer.

    python3 scripts/bench.py
    MODEL=qwen4:35b-a3b RUNS=5 python3 scripts/bench.py
"""

import json
import os
import statistics
import sys
import urllib.error
import urllib.request

HOST = os.environ.get("BENCH_HOST", "http://localhost:11434")
MODEL = os.environ.get("MODEL", "qwen4:35b-a3b")
RUNS = int(os.environ.get("RUNS", "3"))
NUM_PREDICT = int(os.environ.get("NUM_PREDICT", "256"))
PROMPT = os.environ.get(
    "PROMPT", "Explique en détail le fonctionnement d'un cache LRU."
)

NS = 1_000_000_000


def generate():
    payload = {
        "model": MODEL,
        "prompt": PROMPT,
        "stream": False,
        # temperature=0 pour que les runs soient comparables entre eux.
        "options": {"num_predict": NUM_PREDICT, "temperature": 0},
    }
    req = urllib.request.Request(
        f"{HOST}/api/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        return json.load(resp)


def rate(count, duration_ns):
    if not count or not duration_ns:
        return 0.0
    return count / (duration_ns / NS)


def processor_split():
    """Répartition GPU/CPU telle que rapportée par Ollama pour ce modèle."""
    try:
        with urllib.request.urlopen(f"{HOST}/api/ps", timeout=10) as resp:
            for m in json.load(resp).get("models", []):
                if m.get("name") != MODEL:
                    continue
                total = m.get("size", 0)
                gpu = m.get("size_vram", 0)
                if not total:
                    return None
                pct = round(100 * gpu / total)
                return f"{pct}% GPU / {100 - pct}% CPU ({gpu / 2**30:.1f} Gio en VRAM)"
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        pass
    return None


def main():
    print(f"modèle    : {MODEL}")
    print(f"hôte      : {HOST}")
    print(f"runs      : {RUNS} × {NUM_PREDICT} tokens max, temperature=0")
    print()

    # Run de chauffe : absorbe le chargement des poids depuis le disque, qui
    # se compte en dizaines de secondes pour un modèle de 24 Go et n'a rien à
    # voir avec le débit en régime stable.
    print("chauffe (chargement du modèle)…", end=" ", flush=True)
    try:
        warm = generate()
    except urllib.error.URLError as e:
        sys.exit(f"\nERREUR: {HOST} injoignable ({e.reason}). `docker compose up -d` ?")
    print(f"{warm.get('load_duration', 0) / NS:.1f} s de chargement")

    split = processor_split()
    if split:
        print(f"placement : {split}")
    print()

    header = f"{'run':>4}  {'prefill tok/s':>14}  {'génération tok/s':>17}  {'TTFT s':>7}"
    print(header)
    print("-" * len(header))

    decode, prefill = [], []
    for i in range(1, RUNS + 1):
        r = generate()
        p = rate(r.get("prompt_eval_count"), r.get("prompt_eval_duration"))
        d = rate(r.get("eval_count"), r.get("eval_duration"))
        # Approximation du time-to-first-token : le modèle est déjà chargé,
        # donc seul le prefill du prompt précède le premier token.
        ttft = r.get("prompt_eval_duration", 0) / NS
        prefill.append(p)
        decode.append(d)
        print(f"{i:>4}  {p:>14.1f}  {d:>17.1f}  {ttft:>7.2f}")

    print("-" * len(header))
    print(f"{'méd.':>4}  {statistics.median(prefill):>14.1f}  "
          f"{statistics.median(decode):>17.1f}")
    print()
    print("prefill    = traitement du prompt (compute-bound, profite du GPU)")
    print("génération = production des tokens (bandwidth-bound, c'est le chiffre à suivre)")


if __name__ == "__main__":
    main()
