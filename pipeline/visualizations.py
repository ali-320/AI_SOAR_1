"""Chart definitions for the Kibana dashboard.

These are legacy ``visualization`` saved objects: the ``visState`` format is
stable across Kibana 8.x, unlike the Lens state format, and the charts render
without a plugin. Each entry names the data view it reads and the aggregation
it runs, so ``pipeline/kibana_setup.py`` can create the objects and the tests
can check the definitions against the real index mappings.
"""
import json

METRIC_PARAMS = {
    "addTooltip": True,
    "addLegend": False,
    "legendPosition": "right",
    "type": "count",
    "id": "1",
}

BAR_PARAMS = {
    "addTooltip": True,
    "addLegend": False,
    "legendPosition": "right",
    "scale": {"type": "linear"},
    "interpolate": "linear",
    "mode": "stacked",
    "showCircles": True,
    "showCirclesOnMaxVal": True,
    "addMetric": False,
    "grid": {"categoryLines": False, "style": {"color": "#eee"}},
    "categoryAxes": [{
        "id": "CategoryAxis-1", "type": "category", "position": "left", "show": True,
        "labels": {"show": True, "truncate": 100}, "title": {},
    }],
    "valueAxes": [{
        "id": "ValueAxis-1", "name": "LeftAxis-1", "type": "value", "position": "bottom", "show": True,
        "labels": {"show": True, "rotate": 0, "filter": False, "truncate": 100},
        "title": {"text": "Count"},
    }],
}

PIE_PARAMS = {
    "addTooltip": True,
    "addLegend": True,
    "legendPosition": "right",
    "isDonut": True,
    "labels": {"show": True, "values": True, "truncate": 100},
}


def _count_agg():
    return {"id": "1", "enabled": True, "type": "count", "schema": "metric", "params": {}}


def _terms_agg(field, size=10):
    return {
        "id": "2", "enabled": True, "type": "terms", "schema": "segment",
        "params": {
            "field": field,
            "orderBy": "1",
            "size": size,
            "otherBucket": False,
            "missingBucket": False,
        },
    }


VISUALIZATIONS = [
    {
        "id": "ai-soar-metric-alerts",
        "title": "Alerts",
        "data_view": "alerts",
        "vis": {
            "title": "Alerts",
            "type": "metric",
            "params": METRIC_PARAMS,
            "aggs": [_count_agg()],
        },
    },
    {
        "id": "ai-soar-metric-events",
        "title": "Events",
        "data_view": "events",
        "vis": {
            "title": "Events",
            "type": "metric",
            "params": METRIC_PARAMS,
            "aggs": [_count_agg()],
        },
    },
    {
        "id": "ai-soar-metric-stix",
        "title": "STIX objects",
        "data_view": "stix",
        "vis": {
            "title": "STIX objects",
            "type": "metric",
            "params": METRIC_PARAMS,
            "aggs": [_count_agg()],
        },
    },
    {
        "id": "ai-soar-chart-verdict",
        "title": "Alerts by verdict",
        "data_view": "alerts",
        "vis": {
            "title": "Alerts by verdict",
            "type": "pie",
            "params": PIE_PARAMS,
            "aggs": [_count_agg(), _terms_agg("verdict")],
        },
    },
    {
        "id": "ai-soar-chart-threat-types",
        "title": "Top threat types",
        "data_view": "alerts",
        "vis": {
            "title": "Top threat types",
            "type": "histogram",
            "params": BAR_PARAMS,
            "aggs": [_count_agg(), _terms_agg("threat_type")],
        },
    },
    {
        "id": "ai-soar-chart-techniques",
        "title": "Top ATT&CK techniques",
        "data_view": "alerts",
        "vis": {
            "title": "Top ATT&CK techniques",
            "type": "histogram",
            "params": BAR_PARAMS,
            "aggs": [_count_agg(), _terms_agg("attack_ids")],
        },
    },
    {
        "id": "ai-soar-chart-processes",
        "title": "Top processes",
        "data_view": "events",
        "vis": {
            "title": "Top processes",
            "type": "histogram",
            "params": BAR_PARAMS,
            "aggs": [_count_agg(), _terms_agg("details.processName")],
        },
    },
]


def vis_state(visualization):
    """The ``visState`` attribute Kibana stores for a legacy visualization."""
    return json.dumps(visualization["vis"], sort_keys=True)


def ui_state(visualization):
    """The ``uiStateJSON`` attribute (legend/labels toggles)."""
    if visualization["vis"]["type"] == "pie":
        return json.dumps({
            "vis": {
                "params": {
                    "legend": {"isVisible": True, "position": "right"},
                    "labels": {"show": True, "values": True},
                }
            }
        }, sort_keys=True)
    return "{}"
