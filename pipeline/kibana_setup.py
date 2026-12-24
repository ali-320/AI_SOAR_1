"""Create the Kibana objects the analyst needs, through the saved-objects API.

Idempotent: every object is written with an explicit id and ``overwrite=true``.
Time fields differ on purpose:

* ``events*`` / ``stix_objects*`` use ``timestamp`` (the event time).
* ``alerts*`` uses ``analyzed_at`` so the default "last 15 minutes" range shows
  the latest run. BETH timestamps start at the Unix epoch (they are offsets), so
  a ``timestamp``-based alert view would look empty under a relative range.
"""
import argparse
import json
import time
import urllib.error
import urllib.request

from . import config
from .visualizations import VISUALIZATIONS, ui_state, vis_state

DASHBOARD_TITLE = "AI-SOAR Overview"

SEARCH_OBJECTS = [
    {
        "id": "ai-soar-alerts",
        "title": "AI-SOAR Alerts",
        "data_view": "alerts",
        "columns": ["event_id", "score", "verdict", "process_name", "event_name", "attack_ids", "stix_matched"],
        "sort": [["analyzed_at", "desc"]],
    },
    {
        "id": "ai-soar-events",
        "title": "AI-SOAR Events",
        "data_view": "events",
        "columns": ["timestamp", "source_ip", "threat_type", "details.eventName", "details.processName",
                    "details.evil"],
        "sort": [["timestamp", "desc"]],
    },
    {
        "id": "ai-soar-stix",
        "title": "STIX Objects",
        "data_view": "stix",
        "columns": ["type", "name", "external_references.external_id"],
        "sort": [["ingested_at", "desc"]],
    },
]


class Kibana:
    def __init__(self, url="http://localhost:5601", timeout=30):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def request(self, method, path, body=None):
        headers = {"kbn-xsrf": "true", "Content-Type": "application/json"}
        if path.startswith("/internal/"):
            # Kibana's internal routes (the ones its panels use) are versioned;
            # the public saved-objects routes are not.
            headers["elastic-api-version"] = "1"
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(
            f"{self.url}{path}", data=data, method=method, headers=headers,
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            payload = response.read().decode()
        return json.loads(payload) if payload else {}

    def wait_until_ready(self, attempts=60, delay=3):
        for attempt in range(attempts):
            try:
                status = self.request("GET", "/api/status")
                if status.get("status", {}).get("overall", {}).get("level") == "available":
                    return True
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
                pass
            time.sleep(delay)
        raise RuntimeError(f"Kibana at {self.url} did not become ready")


def ensure_data_view(kibana, title, time_field, name=None):
    """Create or update the data view, and drop duplicates with the same title.

    A data view created by an older run survives in Kibana, so re-running the
    setup used to leave two ``stix_objects*`` entries in the data view picker.
    The first match is kept (and re-pointed by the saved searches below); the
    rest are deleted.
    """
    existing = kibana.request("GET", "/api/data_views")["data_view"]
    matches = [view for view in existing if view["title"] == title]
    if matches:
        keep = matches[0]
        for duplicate in matches[1:]:
            kibana.request("DELETE", f"/api/data_views/data_view/{duplicate['id']}")
        kibana.request("POST", f"/api/data_views/data_view/{keep['id']}", {
            "data_view": {
                "title": title,
                "timeFieldName": time_field,
                "name": name or keep.get("name"),
                # Allowed because setup can run before the first document is
                # indexed (fresh stack, --setup-kibana without --fetch-stix).
                "allowNoIndex": True,
            }
        })
        return keep["id"]
    created = kibana.request("POST", "/api/data_views/data_view", {
        "data_view": {
            "title": title,
            "timeFieldName": time_field,
            "name": name or title,
            "allowNoIndex": True,
        },
        "override": True,
    })
    return created["data_view"]["id"]


def create_searches(kibana, data_view_ids):
    for search in SEARCH_OBJECTS:
        reference_name = "kibanaSavedObjectMeta.searchSourceJSON.index"
        kibana.request("POST", f"/api/saved_objects/search/{search['id']}?overwrite=true", {
            "attributes": {
                "title": search["title"],
                "description": "",
                "columns": search["columns"],
                "sort": search["sort"],
                "kibanaSavedObjectMeta": {
                    "searchSourceJSON": json.dumps({
                        "query": {"query": "", "language": "kuery"},
                        "filter": [],
                        "indexRefName": reference_name,
                    })
                },
            },
            "references": [{
                "name": reference_name,
                "type": "index-pattern",
                "id": data_view_ids[search["data_view"]],
            }],
        })


def create_visualizations(kibana, data_view_ids):
    """Create the chart objects the dashboard embeds."""
    created = []
    for visualization in VISUALIZATIONS:
        reference_name = "kibanaSavedObjectMeta.searchSourceJSON.index"
        kibana.request("POST", f"/api/saved_objects/visualization/{visualization['id']}?overwrite=true", {
            "attributes": {
                "title": visualization["title"],
                "description": "",
                "visState": vis_state(visualization),
                "uiStateJSON": ui_state(visualization),
                "version": 1,
                "kibanaSavedObjectMeta": {
                    "searchSourceJSON": json.dumps({
                        "query": {"query": "", "language": "kuery"},
                        "filter": [],
                        "indexRefName": reference_name,
                    })
                },
            },
            "references": [{
                "name": reference_name,
                "type": "index-pattern",
                "id": data_view_ids[visualization["data_view"]],
            }],
        })
        created.append(visualization["id"])
    return created


def create_dashboard(kibana):
    panels, references = [], []
    # 24-column grid. Metrics on top, then charts, then the raw tables.
    layout = [
        ("visualization", "ai-soar-metric-alerts", 0, 0, 8, 6),
        ("visualization", "ai-soar-metric-events", 8, 0, 8, 6),
        ("visualization", "ai-soar-metric-stix", 16, 0, 8, 6),
        ("visualization", "ai-soar-chart-verdict", 0, 6, 8, 12),
        ("visualization", "ai-soar-chart-threat-types", 8, 6, 8, 12),
        ("visualization", "ai-soar-chart-techniques", 16, 6, 8, 12),
        ("visualization", "ai-soar-chart-processes", 0, 18, 12, 12),
        ("search", "ai-soar-alerts", 12, 18, 12, 12),
        ("search", "ai-soar-events", 0, 30, 12, 12),
        ("search", "ai-soar-stix", 12, 30, 12, 12),
    ]
    for index, (panel_type, object_id, x, y, w, h) in enumerate(layout):
        panels.append({
            "version": "8.13.0",
            "type": panel_type,
            "gridData": {"x": x, "y": y, "w": w, "h": h, "i": str(index + 1)},
            "panelIndex": str(index + 1),
            "embeddableConfig": {"enhancements": {}},
            "panelRefName": f"panel_{index + 1}",
        })
        references.append({"name": f"panel_{index + 1}", "type": panel_type, "id": object_id})

    kibana.request("POST", f"/api/saved_objects/dashboard/ai-soar-overview?overwrite=true", {
        "attributes": {
            "title": DASHBOARD_TITLE,
            "description": "STIX ingestion, scored events and alerts in one place.",
            "panelsJSON": json.dumps(panels),
            "optionsJSON": json.dumps({"useMargins": True, "syncColors": False, "hidePanelTitles": False}),
            # BETH timestamps are epoch-rebased offsets, so the default "last 15
            # minutes" range would hide every event and STIX object.
            "timeRestore": True,
            "timeFrom": "1970-01-01T00:00:00.000Z",
            "timeTo": "now",
            "version": 1,
            "kibanaSavedObjectMeta": {
                "searchSourceJSON": json.dumps({"query": {"query": "", "language": "kuery"}, "filter": []})
            },
        },
        "references": references,
    })


def setup(kibana_url="http://localhost:5601"):
    kibana = Kibana(kibana_url)
    kibana.wait_until_ready()
    data_view_ids = {
        "alerts": ensure_data_view(kibana, f"{config.ALERTS_INDEX}*", "analyzed_at", "AI-SOAR Alerts"),
        "events": ensure_data_view(kibana, f"{config.EVENTS_INDEX}*", "timestamp", "AI-SOAR Events"),
        "stix": ensure_data_view(kibana, f"{config.STIX_INDEX}*", "created", "STIX Objects"),
    }
    create_searches(kibana, data_view_ids)
    visualizations = create_visualizations(kibana, data_view_ids)
    create_dashboard(kibana)
    return {
        "data_view_ids": data_view_ids,
        "searches": [search["id"] for search in SEARCH_OBJECTS],
        "visualizations": visualizations,
        "dashboard": f"{kibana.url}/app/dashboards#/view/ai-soar-overview",
        "discover_alerts": f"{kibana.url}/app/discover#/?_a=(dataSource:(dataViewId:'{data_view_ids['alerts']}'))",
    }


def main():
    parser = argparse.ArgumentParser(description="Create Kibana data views and the overview dashboard.")
    parser.add_argument("--kibana-url", default="http://localhost:5601")
    args = parser.parse_args()
    print(json.dumps(setup(args.kibana_url), indent=2))


if __name__ == "__main__":
    main()
