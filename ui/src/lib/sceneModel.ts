import type { CategoryInfo, LinkInfo, SystemView } from "./api";
import { formatNumber, formatPercent, formatUptime, SEVERITY_ORDER } from "./format";

export type SceneNodeKind = "system" | "ai-soar" | "category" | "app" | "ip" | "file";

export interface HoverRow {
  label: string;
  value: string;
}

export interface HoverInfo {
  title: string;
  subtitle?: string;
  status?: string;
  tone?: "ok" | "alert" | "info" | "scan";
  rows: HoverRow[];
  hint?: string;
}

export interface SceneNodeModel {
  id: string;
  kind: SceneNodeKind;
  label: string;
  sublabel?: string;
  position: [number, number, number];
  color: string;
  alert: boolean;
  harmless: boolean;
  info: HoverInfo;
  dataId?: string;
}

export interface SceneLinkModel {
  id: string;
  kind: "app-system" | "app-ip" | "scan" | "file-cat";
  source: string;
  target: string;
  color: string;
  alert: boolean;
  animated: boolean;
  info: HoverInfo;
  dataId?: string;
  description: string;
}

export interface SceneModel {
  nodes: SceneNodeModel[];
  links: SceneLinkModel[];
  positions: Record<string, [number, number, number]>;
}

const CATEGORY_COLORS: Record<string, string> = {
  "cat-network": "#06b6d4",
  "cat-apps": "#3b82f6",
  "cat-files": "#f59e0b",
};

const TONE_OK = "ok";
const TONE_ALERT = "alert";

export function buildSceneModel(view: SystemView): SceneModel {
  const nodes: SceneNodeModel[] = [];
  const links: SceneLinkModel[] = [];
  const positions: Record<string, [number, number, number]> = {};

  const sys = view.system;
  const ai = view.ai_soar;

  // --- System core -------------------------------------------------------
  const sysPos: [number, number, number] = [0, 1.5, 0];
  positions["system-core"] = sysPos;
  nodes.push({
    id: "system-core",
    kind: "system",
    label: "Protected System",
    sublabel: sys.hostname,
    position: sysPos,
    color: sys.harmless ? "#6366f1" : "#ef4444",
    alert: !sys.harmless,
    harmless: sys.harmless,
    info: {
      title: sys.label,
      subtitle: `${sys.hostname} · ${sys.os}`,
      status: sys.harmless ? "No harmful activity" : `${sys.alert_count} harmful event(s)`,
      tone: sys.harmless ? TONE_OK : TONE_ALERT,
      rows: [
        { label: "CPU usage", value: formatPercent(sys.cpu_percent) },
        { label: "Memory usage", value: formatPercent(sys.memory_percent) },
        { label: "Disk usage", value: formatPercent(sys.disk_percent) },
        { label: "Uptime", value: formatUptime(sys.uptime_seconds) },
        { label: "OS processes", value: formatNumber(sys.process_count) },
        { label: "Monitored hosts", value: sys.monitored_hosts.join(", ") || "-" },
        { label: "Applications seen", value: String(sys.app_count) },
        { label: "Events analyzed", value: String(sys.event_count) },
      ],
      hint: "Click the system to zoom into live usage and details",
    },
  });

  // --- AI-SOAR agent -----------------------------------------------------
  const aiPos: [number, number, number] = [0, 5.7, 0];
  positions["ai-soar"] = aiPos;
  nodes.push({
    id: "ai-soar",
    kind: "ai-soar",
    label: "AI-SOAR",
    sublabel: ai.status,
    position: aiPos,
    color: "#8b5cf6",
    alert: ai.harmful_events > 0,
    harmless: ai.harmful_events === 0,
    info: {
      title: "AI-SOAR Agent",
      subtitle: ai.verdict,
      status: ai.dry_run ? "DRY_RUN (safe simulation)" : "ENFORCE",
      tone: ai.harmful_events === 0 ? TONE_OK : TONE_ALERT,
      rows: [
        { label: "Events analyzed", value: String(ai.events_analyzed) },
        { label: "Harmful events", value: String(ai.harmful_events) },
        { label: "Alerts raised", value: String(ai.alerts_total) },
        { label: "Pending approvals", value: String(ai.pending_approvals) },
        { label: "Detector", value: ai.detector_engine },
        { label: "LLM triage", value: ai.llm_backend },
        { label: "Playbooks loaded", value: String(ai.playbooks_loaded) },
        { label: "IOCs loaded", value: String(ai.iocs_loaded) },
      ],
      hint: "Click AI-SOAR to zoom into its analysis view",
    },
  });

  // --- Category nodes ----------------------------------------------------
  const catPositions: Record<string, [number, number, number]> = {
    "cat-network": [5.8, 2.7, 1.0],
    "cat-apps": [-5.8, 2.7, 1.0],
    "cat-files": [0, 1.2, 5.7],
  };
  const categoryById: Record<string, CategoryInfo> = {};
  for (const cat of view.categories) {
    categoryById[cat.id] = cat;
    const pos = catPositions[cat.id] || [0, 2, 0];
    positions[cat.id] = pos;
    const baseColor = CATEGORY_COLORS[cat.id] || "#38bdf8";
    const alert = cat.alert_count > 0;
    nodes.push({
      id: cat.id,
      kind: "category",
      label: cat.label,
      sublabel: `${cat.count} item${cat.count === 1 ? "" : "s"}`,
      position: pos,
      color: alert ? "#ef4444" : baseColor,
      alert,
      harmless: cat.harmless,
      dataId: cat.key,
      info: {
        title: cat.label,
        subtitle: cat.description,
        status: cat.harmless ? "All clean" : `${cat.alert_count} harmful event(s)`,
        tone: cat.harmless ? TONE_OK : TONE_ALERT,
        rows: [
          { label: "Items seen", value: String(cat.count) },
          { label: "Harmful events", value: String(cat.alert_count) },
          { label: "Top items", value: cat.items.join(", ") || "-" },
        ],
        hint: "Click to zoom into this activity category",
      },
    });
  }

  // --- Application nodes on a ring around the system ---------------------
  const appPositions: Record<string, [number, number, number]> = {};
  const APPS = view.applications.slice(0, 12);
  APPS.forEach((app, i) => {
    const angle = (i / Math.max(APPS.length, 1)) * Math.PI * 2 + Math.PI / 4;
    const radius = 3.4;
    const pos: [number, number, number] = [
      Number((Math.cos(angle) * radius).toFixed(2)),
      Number((1.45 + (i % 2 ? 0.6 : 0)).toFixed(2)),
      Number((Math.sin(angle) * radius).toFixed(2)),
    ];
    appPositions[app.id] = pos;
    positions[app.id] = pos;
    const ops = Object.entries(app.events_by_name)
      .sort((a, b) => b[1] - a[1])
      .map(([k, v]) => `${k} ×${v}`)
      .join(", ");
    nodes.push({
      id: app.id,
      kind: "app",
      label: app.name,
      sublabel: `${app.event_count} event${app.event_count === 1 ? "" : "s"}`,
      position: pos,
      color: app.harmless ? "#10b981" : "#ef4444",
      alert: !app.harmless,
      harmless: app.harmless,
      dataId: app.id,
      info: {
        title: app.name,
        subtitle: `Local application · ${app.hosts.join(", ")}`,
        status: app.harmless ? "Clean" : `${app.alert_count} alert(s) · ${app.max_severity ?? ""}`,
        tone: app.harmless ? TONE_OK : TONE_ALERT,
        rows: [
          { label: "Events", value: String(app.event_count) },
          { label: "Alerts", value: String(app.alert_count) },
          { label: "Syscalls", value: ops || "-" },
          { label: "Files", value: app.files.join(", ") || "-" },
          { label: "External IPs", value: app.ips.join(", ") || "-" },
          { label: "PIDs", value: app.pids.join(", ") || "-" },
          { label: "Max risk", value: `${app.max_risk}/100` },
        ],
        hint: "Click to zoom into this application and its details",
      },
    });
  });

  // --- External IP nodes -------------------------------------------------
  const ipPositions: Record<string, [number, number, number]> = {};
  view.external_ips.slice(0, 10).forEach((ip, i) => {
    const connected = view.links
      .filter((l) => l.kind === "app-ip" && l.ip === ip.ip)
      .map((l) => appPositions[l.source])
      .filter(Boolean) as Array<[number, number, number]>;
    let angle = 0;
    if (connected.length) {
      const ax = connected.reduce((s, p) => s + p[0], 0) / connected.length;
      const az = connected.reduce((s, p) => s + p[2], 0) / connected.length;
      angle = Math.atan2(az, ax);
    } else {
      angle = (i / Math.max(view.external_ips.length, 1)) * Math.PI * 2;
    }
    angle += ((i % 3) - 1) * 0.2;
    const radius = 6.7;
    const pos: [number, number, number] = [
      Number((Math.cos(angle) * radius).toFixed(2)),
      Number((3.5 + (i % 2 ? 0.5 : 0)).toFixed(2)),
      Number((Math.sin(angle) * radius).toFixed(2)),
    ];
    ipPositions[ip.id] = pos;
    positions[ip.id] = pos;
    nodes.push({
      id: ip.id,
      kind: "ip",
      label: ip.ip,
      sublabel: ip.directions.join(" / "),
      position: pos,
      color: ip.harmless ? "#64748b" : "#ef4444",
      alert: !ip.harmless,
      harmless: ip.harmless,
      dataId: ip.id,
      info: {
        title: ip.ip,
        subtitle: `External IP · ${ip.directions.join(" and ")}`,
        status: ip.harmless ? "Clean traffic" : `${ip.alert_count} harmful event(s)`,
        tone: ip.harmless ? TONE_OK : TONE_ALERT,
        rows: [
          { label: "Applications", value: ip.apps.join(", ") || "-" },
          { label: "Hosts", value: ip.hosts.join(", ") || "-" },
          { label: "Events", value: String(ip.event_count) },
          { label: "Alerts", value: String(ip.alert_count) },
          { label: "IOC match", value: ip.is_ioc ? "Yes (local threat-intel)" : "No" },
          { label: "Ports", value: ip.ports.join(", ") || "-" },
        ],
        hint: "Click to zoom into this external IP",
      },
    });
  });

  // --- File nodes around the File Activity category ----------------------
  const filePositions: Record<string, [number, number, number]> = {};
  const FILES = view.files.slice(0, 6);
  const baseCat = catPositions["cat-files"];
  FILES.forEach((file, i) => {
    const relAngle = -2.1 + (i / Math.max(FILES.length - 1, 1)) * 4.2;
    const pos: [number, number, number] = [
      Number((baseCat[0] + Math.cos(relAngle) * 2.15).toFixed(2)),
      Number((1.05 + (i % 2 ? 0.45 : 0)).toFixed(2)),
      Number((baseCat[2] + 0.55 + Math.sin(relAngle) * 1.0).toFixed(2)),
    ];
    filePositions[file.id] = pos;
    positions[file.id] = pos;
    const shortName = file.path.split("/").filter(Boolean).slice(-1)[0] || file.path;
    nodes.push({
      id: file.id,
      kind: "file",
      label: shortName,
      sublabel: file.path,
      position: pos,
      color: file.harmless ? "#f59e0b" : "#ef4444",
      alert: !file.harmless,
      harmless: file.harmless,
      dataId: file.id,
      info: {
        title: file.path,
        subtitle: "File activity",
        status: file.harmless ? "Clean" : `${file.alert_count} harmful event(s)`,
        tone: file.harmless ? TONE_OK : TONE_ALERT,
        rows: [
          { label: "Applications", value: file.apps.join(", ") || "-" },
          { label: "Events", value: String(file.event_count) },
          { label: "Alerts", value: String(file.alert_count) },
          {
            label: "Operations",
            value: Object.entries(file.events_by_name)
              .map(([k, v]) => `${k} ×${v}`)
              .join(", "),
          },
          { label: "Max risk", value: `${file.max_risk}/100` },
        ],
        hint: "Click to zoom into this file",
      },
    });
    const linkId = `file-cat-${file.id}`;
    links.push({
      id: linkId,
      kind: "file-cat",
      source: file.id,
      target: "cat-files",
      color: file.harmless ? "#f59e0b" : "#ef4444",
      alert: !file.harmless,
      animated: false,
      dataId: file.id,
      description: `${file.path} is accessed by ${file.apps.join(", ")} (${file.event_count} event(s)).`,
      info: {
        title: `${file.path} → File Activity`,
        subtitle: file.apps.join(", "),
        status: file.harmless ? "Clean" : "Harmful activity",
        tone: file.harmless ? TONE_OK : TONE_ALERT,
        rows: [
          { label: "Applications", value: file.apps.join(", ") || "-" },
          { label: "Events", value: String(file.event_count) },
          { label: "Alerts", value: String(file.alert_count) },
        ],
        hint: "Click to zoom into this file",
      },
    });
  });

  // --- Backend links (app-system, app-ip, scan) --------------------------
  const mkInfo = (link: LinkInfo): HoverInfo => {
    if (link.kind === "app-system") {
      const ops = Object.entries(link.ops || {})
        .sort((a, b) => b[1] - a[1])
        .map(([k, v]) => `${k} ×${v}`)
        .join(", ");
      return {
        title: `How ${link.app} uses the system`,
        subtitle: link.description,
        status: link.harmless ? "Clean usage" : `${link.alert_count} harmful event(s)`,
        tone: link.harmless ? TONE_OK : TONE_ALERT,
        rows: [
          { label: "Application", value: link.app || "-" },
          { label: "System", value: `${sys.label} (${(link.hosts || []).join(", ")})` },
          { label: "Events", value: String(link.event_count) },
          { label: "Syscalls", value: ops || "-" },
          { label: "Files", value: (link.files || []).join(", ") || "-" },
          { label: "External IPs", value: (link.ips || []).join(", ") || "-" },
          { label: "Alerts", value: String(link.alert_count) },
        ],
        hint: "Click the line to see how this application uses the system",
      };
    }
    if (link.kind === "app-ip") {
      return {
        title: `${link.app} ↔ ${link.ip}`,
        subtitle: link.description,
        status: link.harmless ? "Clean connection" : `${link.alert_count} harmful event(s)`,
        tone: link.harmless ? TONE_OK : TONE_ALERT,
        rows: [
          { label: "Application", value: link.app || "-" },
          { label: "External IP", value: link.ip || "-" },
          {
            label: "Direction",
            value: (link.directions || []).includes("outbound") ? "app connects out" : "inbound to app",
          },
          { label: "Ports", value: (link.ports || []).join(", ") || "-" },
          { label: "Events", value: String(link.event_count) },
          { label: "Alerts", value: String(link.alert_count) },
          { label: "IOC match", value: link.is_ioc ? "Yes" : "No" },
        ],
        hint: "Click the line to see how this app reaches the external IP",
      };
    }
    const cat = categoryById[link.target];
    return {
      title: `AI-SOAR scanning ${cat?.label || "activity"}`,
      subtitle: link.description,
      status: link.harmless ? "No harmful activity" : `${link.alert_count} harmful event(s)`,
      tone: link.harmless ? TONE_OK : TONE_ALERT,
      rows: [
        { label: "Category", value: cat?.label || "-" },
        { label: "Items inspected", value: String(link.event_count) },
        { label: "Harmful events", value: String(link.alert_count) },
        { label: "Verdict", value: link.harmless ? "Clean" : "Threat found and handled" },
      ],
      hint: "Click to see the AI-SOAR analysis for this category",
    };
  };

  for (const link of view.links) {
    const info = mkInfo(link);
    const color =
      link.kind === "scan"
        ? "#a78bfa"
        : link.kind === "app-system"
          ? link.harmless
            ? "#34d399"
            : "#f87171"
          : link.harmless
            ? "#94a3b8"
            : "#f87171";
    links.push({
      id: link.id,
      kind: link.kind,
      source: link.source,
      target: link.target,
      color,
      alert: !link.harmless,
      animated: link.kind === "scan" || !link.harmless,
      info,
      dataId: link.id,
      description: link.description,
    });
  }

  return { nodes, links, positions };
}
