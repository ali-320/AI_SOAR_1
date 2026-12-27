from soar import config


def compute_risk_score(
    event: dict,
    ml_probability: float,
    enrichment: dict,
    repeat_count: int = 1,
) -> dict:
    """Transparent 0-100 risk score combining AI probability, IOC hits, privilege & burst context."""
    details = event.get("details", {})
    prob = max(0.0, min(1.0, float(ml_probability)))
    ai_points = round(60.0 * prob, 2)

    ioc_points = 20.0 if enrichment.get("ioc_hit") else 0.0

    uid = int(details.get("userId", -1) or -1)
    ret_val = int(details.get("returnValue", 0) or 0)
    event_name = str(details.get("eventName", "")).lower()
    priv_points = 0.0
    if uid == 0 or event_name in {"setuid", "setgid", "cap_capable", "setreuid"}:
        priv_points += 7.0
    if ret_val < 0:
        priv_points += 3.0

    burst_points = min(10.0, max(0, repeat_count - 1) * 2.5)

    total = round(min(100.0, ai_points + ioc_points + priv_points + burst_points), 2)

    if total >= config.SEVERITY_THRESHOLDS["CRITICAL"]:
        severity = "CRITICAL"
    elif total >= config.SEVERITY_THRESHOLDS["HIGH"]:
        severity = "HIGH"
    elif total >= config.SEVERITY_THRESHOLDS["MEDIUM"]:
        severity = "MEDIUM"
    else:
        severity = "LOW"

    return {
        "risk_score": total,
        "severity": severity,
        "factors": {
            "ai_score": ai_points,
            "ioc_hit": ioc_points,
            "privilege_and_errno": priv_points,
            "burst_activity": burst_points,
        },
    }
