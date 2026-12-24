"""Integration tests for the Kibana objects the dashboard is made of.

They run against a live Kibana (``docker compose up -d`` in ``nai_stix/``) and
fail loudly if the dashboard would render empty panels.
"""
import json
import urllib.error
import urllib.request

import pytest

from pipeline import config
from pipeline.kibana_setup import Kibana, setup
from pipeline.visualizations import VISUALIZATIONS

pytestmark = [pytest.mark.integration]


@pytest.fixture(scope="module")
def kibana():
    client = Kibana()
    try:
        client.wait_until_ready(attempts=3, delay=1)
    except Exception as exc:  # noqa: BLE001 - the stack is simply not running
        pytest.skip(f"Kibana not reachable: {exc}")
    return client


@pytest.fixture(scope="module")
def created(kibana):
    return setup(kibana.url)


def _get(kibana, path):
    return kibana.request("GET", path)


def test_dashboard_exists_with_every_panel_resolving(kibana, created):
    dashboard = _get(kibana, "/api/saved_objects/dashboard/ai-soar-overview")
    attributes = dashboard["attributes"]
    panels = json.loads(attributes["panelsJSON"])
    references = {reference["name"]: reference for reference in dashboard["references"]}

    assert len(panels) >= 3
    for panel in panels:
        assert panel["panelRefName"] in references, f"panel {panel['panelIndex']} has no reference"
        reference = references[panel["panelRefName"]]
        obj = _get(kibana, f"/api/saved_objects/{reference['type']}/{reference['id']}")
        assert "error" not in obj, f"{reference['id']} does not exist"
        assert obj["references"], f"{reference['id']} is not bound to a data view"


def test_dashboard_time_range_covers_epoch_rebased_events(kibana, created):
    attributes = _get(kibana, "/api/saved_objects/dashboard/ai-soar-overview")["attributes"]
    assert attributes.get("timeRestore") is True
    assert attributes.get("timeFrom", "").startswith("1970")


def test_data_views_use_the_right_time_fields(kibana, created):
    views = _get(kibana, "/api/data_views")["data_view"]
    titles = [view["title"] for view in views]
    # A duplicate data view shows up twice in the picker and breaks the panels.
    assert len(titles) == len(set(titles)), f"duplicate data views: {titles}"

    time_fields = {}
    for view in views:
        full = _get(kibana, f"/api/data_views/data_view/{view['id']}")["data_view"]
        time_fields[full["title"]] = full.get("timeFieldName")
    assert time_fields[f"{config.ALERTS_INDEX}*"] == "analyzed_at"
    assert time_fields[f"{config.EVENTS_INDEX}*"] == "timestamp"
    assert time_fields[f"{config.STIX_INDEX}*"] == "created"


def test_every_chart_field_is_aggregatable(es, kibana, created):
    """A chart on a non-aggregatable field renders an empty panel."""
    mapping = es.indices.get_mapping(index=f"{config.EVENTS_INDEX},{config.ALERTS_INDEX}")
    for visualization in VISUALIZATIONS:
        terms = [agg for agg in visualization["vis"]["aggs"] if agg["type"] == "terms"]
        for agg in terms:
            field = agg["params"]["field"]
            assert _field_type(mapping, field) in (
                "keyword", "text", "long", "integer", "double", "date",
            ), f"{visualization['id']}: field {field!r} is not aggregatable"


def _field_type(mapping, field):
    """Find a field's type across the given indices, or None."""
    for index in mapping:
        properties = mapping[index]["mappings"].get("properties", {})
        node = properties
        for part in field.split("."):
            if not isinstance(node, dict) or part not in node:
                node = None
                break
            node = node[part]
            if isinstance(node, dict) and "properties" in node:
                node = node["properties"]
        if isinstance(node, dict):
            if "type" in node:
                return node["type"]
            if "fields" in node:
                return list(node["fields"].values())[0].get("type")
    return None


def test_charts_are_saved_and_bound_to_data_views(kibana, created):
    for visualization in VISUALIZATIONS:
        saved = _get(kibana, f"/api/saved_objects/visualization/{visualization['id']}")
        assert "error" not in saved, f"{visualization['id']} was not created"
        attributes = saved["attributes"]
        state = json.loads(attributes["visState"])
        assert state["type"] == visualization["vis"]["type"]
        assert state["aggs"], f"{visualization['id']} has no aggregation"
        assert saved["references"][0]["type"] == "index-pattern"


def test_every_panel_returns_data(kibana, created, es):
    """Run each panel's own aggregation through Kibana, like the panel does.

    The structural tests above prove the dashboard is wired up; this one proves
    it renders. It needs a pipeline run, so it skips on an empty cluster.
    """
    if not es.indices.exists(index=config.ALERTS_INDEX) or es.count(index=config.ALERTS_INDEX)["count"] == 0:
        pytest.skip("no alerts indexed yet — run `python -m pipeline.run --input ...`")

    dashboard = _get(kibana, "/api/saved_objects/dashboard/ai-soar-overview")
    references = {reference["name"]: reference for reference in dashboard["references"]}
    time_from = dashboard["attributes"].get("timeFrom", "1970-01-01T00:00:00.000Z")
    time_to = dashboard["attributes"].get("timeTo", "now")

    empty = []
    for panel in json.loads(dashboard["attributes"]["panelsJSON"]):
        reference = references[panel["panelRefName"]]
        obj = _get(kibana, f"/api/saved_objects/{reference['type']}/{reference['id']}")
        data_view = _get(kibana, f"/api/data_views/data_view/{obj['references'][0]['id']}")["data_view"]
        window = {"range": {data_view["timeFieldName"]: {"gte": time_from, "lte": time_to}}}

        if reference["type"] == "visualization":
            vis_state = json.loads(obj["attributes"]["visState"])
            body = {"size": 0, "query": window, "aggs": _panel_aggs(vis_state)}
        else:
            body = {
                "size": 1,
                "query": window,
                "sort": [{field: direction} for field, direction in obj["attributes"]["sort"]],
            }

        response = kibana.request("POST", "/internal/search/es", {
            "params": {"index": data_view["title"], "body": body},
        })["rawResponse"]

        if reference["type"] == "visualization":
            results = list(response.get("aggregations", {}).values())
            has_data = any(
                (result.get("buckets") if "buckets" in result else result.get("value"))
                for result in results
            )
        else:
            total = response["hits"]["total"]
            has_data = (total.get("value") if isinstance(total, dict) else total) > 0
        if not has_data:
            empty.append(obj["attributes"]["title"])

    assert not empty, f"panels render empty: {empty}"


def _panel_aggs(vis_state):
    """Translate a legacy visState into the aggregation body its panel sends."""
    aggs = {}
    for agg in vis_state["aggs"]:
        if agg["type"] == "count":
            aggs[agg["id"]] = {"value_count": {"field": "_index"}}
        elif agg["type"] == "terms":
            aggs[agg["id"]] = {
                "terms": {
                    "field": agg["params"]["field"],
                    "size": agg["params"].get("size", 10),
                    "order": {"1": "desc"},
                },
                "aggs": {"1": {"value_count": {"field": "_index"}}},
            }
    return aggs


def test_alerts_panel_columns_exist_in_the_alerts_data_view(kibana, created):
    views = {view["title"]: view for view in _get(kibana, "/api/data_views")["data_view"]}
    view_id = views[f"{config.ALERTS_INDEX}*"]["id"]
    fields = _get(kibana, f"/api/data_views/data_view/{view_id}")["data_view"]["fields"]
    names = {field["name"] if isinstance(field, dict) else field for field in fields}
    search = _get(kibana, "/api/saved_objects/search/ai-soar-alerts")
    for column in search["attributes"]["columns"]:
        assert column in names, f"dashboard column {column!r} is not in the data view"
