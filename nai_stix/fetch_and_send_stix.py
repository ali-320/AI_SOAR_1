"""Fetch the MITRE ATT&CK STIX bundle and push it to Logstash in chunks.

The first version used ``requests.get`` without a timeout, printed failures and
still exited 0, so a dead Logstash looked like a successful run. It also never
retried, which turned one dropped connection into 200 missing objects.
"""
import json
import sys
import time

import requests

LOGSTASH_URL = "http://localhost:5044"
MITRE_STIX_URL = "https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json"

CHUNK_SIZE = 200  # STIX objects per request
DOWNLOAD_TIMEOUT = (10, 180)  # connect, read (the bundle is ~49 MB)
SEND_TIMEOUT = (5, 120)
RETRIES = 3
BACKOFF_SECONDS = 2


def fetch_stix(url=MITRE_STIX_URL, retries=RETRIES):
    """Download the bundle, retrying transient failures with exponential backoff."""
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            print(f"[*] Fetching STIX 2.1 data from MITRE (attempt {attempt}/{retries})...")
            response = requests.get(url, timeout=DOWNLOAD_TIMEOUT)
            response.raise_for_status()
            bundle = response.json()
            if not isinstance(bundle.get("objects"), list) or not bundle["objects"]:
                raise ValueError("bundle has no objects")
            print(f"[+] Data fetched: {len(bundle['objects'])} objects.")
            return bundle
        except Exception as exc:  # noqa: BLE001 - retried, then reported
            last_error = exc
            if attempt < retries:
                time.sleep(BACKOFF_SECONDS * 2 ** (attempt - 1))
    raise RuntimeError(f"could not fetch {url}: {last_error}")


def split_bundle(bundle, chunk_size=CHUNK_SIZE):
    objects = bundle["objects"]
    for i in range(0, len(objects), chunk_size):
        yield {
            "type": "bundle",
            "id": f"{bundle.get('id', 'bundle')}--chunk-{i}",
            "objects": objects[i:i + chunk_size],
        }
    print(f"[*] Bundle split into {-(len(objects) // -chunk_size)} chunks of {chunk_size}")


def send_to_logstash(bundle_chunk, index, url=LOGSTASH_URL, retries=RETRIES):
    """POST one chunk; return True when Logstash accepted it."""
    for attempt in range(1, retries + 1):
        try:
            response = requests.post(
                url, headers={"Content-Type": "application/json"},
                data=json.dumps(bundle_chunk), timeout=SEND_TIMEOUT,
            )
            if response.status_code in (200, 202):
                return True
            last_status = f"HTTP {response.status_code}: {response.text[:200]}"
        except requests.RequestException as exc:
            last_status = str(exc)
        if attempt < retries:
            time.sleep(BACKOFF_SECONDS * attempt)
    print(f"[!] Chunk {index} failed after {retries} attempts: {last_status}")
    return False


def send_bundle(bundle=None, url=LOGSTASH_URL, chunk_size=CHUNK_SIZE):
    """Send a bundle (fetching it when none is given) and report what happened.

    Logstash answers 200/202 before it indexes anything, so the caller cannot
    infer progress from the response. Returning the counts lets
    ``pipeline.run`` wait for the documents instead of guessing.
    """
    bundle = bundle or fetch_stix()
    total_sent = total_failed = 0
    for index, chunk in enumerate(split_bundle(bundle, chunk_size=chunk_size), start=1):
        if send_to_logstash(chunk, index, url=url):
            total_sent += len(chunk["objects"])
            print(f"[+] Chunk {index} sent ({len(chunk['objects'])} objects, {total_sent} total).")
        else:
            total_failed += len(chunk["objects"])
    return {"objects": len(bundle["objects"]), "sent": total_sent, "failed": total_failed}


def main(argv=None):
    argv = argv or sys.argv[1:]
    url = argv[0] if argv else LOGSTASH_URL
    try:
        stats = send_bundle(url=url)
    except Exception as exc:  # noqa: BLE001 - surfaced as a non-zero exit
        print(f"[!] Error: {exc}")
        print("[=] Summary: sent=0 failed=0")
        return 1

    print(f"[=] Summary: sent={stats['sent']} failed={stats['failed']}")
    return 0 if stats["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
