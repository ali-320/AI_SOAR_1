export type Severity = "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";

export interface AuditIntegrity {
  valid: boolean;
  total_records: number;
  checked_records?: number;
  head_hash?: string;
  broken_at_id?: number;
  reason?: string;
}

export interface Metrics {
  events_processed: number;
  total_alerts: number;
  suppressed_alerts: number;
  resolved_alerts: number;
  awaiting_approval: number;
  alert_compression_ratio: number;
  mttd_ms: number;
  mttr_ms: number;
  severity_breakdown: Record<string, number>;
  top_mitre_techniques: Record<string, number>;
  blocked_ips_count: number;
  isolated_hosts_count: number;
  tickets_count: number;
  pending_approvals_count: number;
  audit_integrity: AuditIntegrity;
  detector_engine: string;
  detector_model_active?: boolean;
  detector_model_path?: string;
  detector_status?: string;
  llm_backend: string;
  ollama_available: boolean;
  ollama_model: string;
  dry_run: boolean;
  playbooks_loaded: number;
  iocs_loaded: number;
}

export interface TriageResult {
  engine: string;
  used_llm: boolean;
  summary: string;
  verdict?: string;
  severity?: string;
  alert_time?: string;
  what_happened?: string;
  affected?: {
    host?: string;
    user_id?: number;
    process?: string;
    pid?: number;
    source_ip?: string;
  };
  evidence?: {
    host?: string;
    source_ip?: string;
    process?: string;
    pid?: number;
    syscall?: string;
    return_value?: number;
    args?: string[];
    ioc_hit?: boolean;
    ioc_matches?: Array<Record<string, unknown>>;
    file_hashes?: string[];
    ensemble_score?: number;
    threshold?: number | null;
    is_malicious?: boolean | null;
    risk_score?: number;
    risk_factors?: Record<string, number>;
  };
  attack?: {
    tactic?: string;
    technique_id?: string;
    technique_name?: string;
    techniques?: Technique[];
  };
  next_steps?: string[];
  recommended_action?: string;
  [key: string]: unknown;
}

export interface PlaybookStepResult {
  status: string;
  action: string;
  message?: string;
  approval_id?: string;
  [key: string]: unknown;
}

export interface PlaybookRun {
  matched?: boolean;
  state?: string;
  playbook_id?: string | null;
  playbook_name?: string | null;
  run_id?: string;
  steps?: PlaybookStepResult[];
  pending_approvals?: string[];
  duration_ms?: number;
}

export interface Technique {
  id: string;
  name: string;
  tactic: string;
}

export interface MitreAppMapping {
  name: string;
  events: number;
  alerts: number;
  hosts: string[];
  syscalls: Record<string, number>;
  last_seen: number;
}

export interface MitreTechnique {
  id: string;
  name: string;
  tactic: string;
  description: string;
  detection: string;
  url: string;
  events?: number;
  alerts?: number;
  apps?: MitreAppMapping[];
}

export interface MitreRecentEvent {
  ts: number;
  process: string;
  host: string;
  event_name: string;
  severity?: Severity | null;
  risk_score?: number | null;
  alert_id?: string | null;
  alerted: boolean;
}

export interface MitreTechniqueDetail extends MitreTechnique {
  events: number;
  alerts: number;
  apps: MitreAppMapping[];
  recent_events: MitreRecentEvent[];
}

export interface AlertRecord {
  alert_id: string;
  timestamp: number;
  host: string;
  source_ip: string;
  event_name: string;
  process_name: string;
  pid: number;
  user_id: number;
  return_value: number;
  ensemble_score: number;
  model_scores?: Record<string, number>;
  risk_score: number;
  risk_factors?: Record<string, number>;
  severity: Severity;
  mitre_techniques: Technique[];
  primary_technique: string;
  primary_technique_name: string;
  primary_tactic: string;
  ioc_matches?: Array<Record<string, unknown>>;
  ioc_hit: boolean;
  args?: Array<{ name: string; value: string }>;
  triage?: TriageResult;
  playbook?: PlaybookRun;
  detect_ms?: number;
  respond_ms?: number;
}

export interface ApprovalRecord {
  approval_id: string;
  run_id: string;
  alert_id: string;
  playbook_id: string;
  action: string;
  params: Record<string, unknown>;
  alert: AlertRecord;
  status: string;
  decided_by?: string | null;
  decision_note?: string | null;
  created_at: number;
  decided_at?: number | null;
}

export interface PlaybookDef {
  id: string;
  name: string;
  enabled: boolean;
  min_severity: Severity;
  mitre_techniques: string[];
  cooldown_seconds?: number;
  steps: Array<{ action: string; require_approval?: boolean; [key: string]: unknown }>;
}

export interface ResponseState {
  blocked_ips: Array<{ ip: string; [key: string]: unknown }>;
  isolated_hosts: Array<{ host: string; [key: string]: unknown }>;
  terminated_pids: Array<{ host: string; pid: number; [key: string]: unknown }>;
  tickets: Array<{ ticket_id: string; [key: string]: unknown }>;
}

export interface AuditRecord {
  id: number;
  ts: number;
  actor: string;
  event_type: string;
  entity_id: string;
  payload: Record<string, unknown>;
  prev_hash: string;
  record_hash: string;
}

export interface EvaluationResult {
  dataset_dir?: string;
  generated_at_utc?: string;
  detection_comparison_on_test_evil?: Record<
    string,
    {
      accuracy: number;
      precision: number;
      recall: number;
      f1: number;
      roc_auc?: number | null;
      pr_auc?: number | null;
      fpr: number;
    }
  >;
}

export interface LlmBenchmark {
  model?: string;
  runtime?: string;
  load_time_s?: number;
  avg_latency_s?: number;
  valid_json_rate?: string | number;
  verdict_accuracy?: string | number;
  mitre_mapping_accuracy?: string | number;
  cases?: Array<Record<string, unknown>>;
}

export interface ScenarioStep {
  offset: number;
  label: string;
  expected: "benign" | "attack";
  event: {
    source_ip: string;
    threat_type: string;
    details: Record<string, unknown>;
  };
}

export interface Scenario {
  id: string;
  name: string;
  description: string;
  severity_hint: string;
  steps: ScenarioStep[];
}

export interface CustomProgramOption {
  name: string;
  label: string;
  pid: number;
  ppid: number;
  existing?: boolean;
}

export interface CustomActionOption {
  id: string;
  label: string;
  event_name: string;
  event_id: number;
  threat_type: string;
  description: string;
  default_return: number;
  default_uid: number;
  default_path: string;
  is_attack: boolean;
}

export interface CustomOptions {
  programs: CustomProgramOption[];
  actions: CustomActionOption[];
  hosts: string[];
  known_ips: string[];
  defaults: { host: string; source_ip: string; target_ip: string; port: number };
}

export interface CustomStepSpec {
  program: string;
  action: string;
  host?: string;
  source_ip?: string;
  target_ip?: string;
  port?: number;
  path?: string;
  argv?: string;
  uid?: "auto" | "root" | "user";
  return_value?: number | string;
  cap?: string;
  mode?: string;
}

export interface CustomEventResponse {
  event: Record<string, unknown>;
  result: {
    alerted: boolean;
    alert?: AlertRecord;
    detection?: Record<string, number | string | boolean>;
    risk?: { risk_score: number; severity: Severity; factors: Record<string, number> };
    enrichment?: {
      primary_technique: string;
      primary_technique_name: string;
      primary_tactic: string;
      ioc_hit: boolean;
      techniques?: Technique[];
    };
    detect_ms?: number;
    [key: string]: unknown;
  };
}

export interface SystemEvent {
  id?: string;
  ts: number;
  host: string;
  source_ip: string;
  process: string;
  pid: number;
  user_id: number;
  event_name: string;
  path?: string | null;
  addr?: string | null;
  port?: string | null;
  return_value?: number;
  args?: Array<{ name: string; value: string }>;
  score: number;
  detection?: Record<string, number | string | boolean>;
  risk_score: number;
  risk_factors?: Record<string, number>;
  severity: Severity;
  alerted: boolean;
  alert_id?: string | null;
  technique: string;
  technique_name: string;
  tactic: string;
  ioc_hit: boolean;
  ioc_matches?: Array<Record<string, unknown>>;
  playbook_id?: string | null;
  playbook_state?: string | null;
  triage_summary?: string | null;
  triage_engine?: string | null;
  triage_verdict?: string | null;
  triage_what_happened?: string | null;
  triage_next_steps?: string[];
  triage?: TriageResult | null;
}

export interface AppInfo {
  id: string;
  name: string;
  hosts: string[];
  pids: number[];
  user_ids: number[];
  event_count: number;
  alert_count: number;
  harmless: boolean;
  status: "harmless" | "alert";
  events_by_name: Record<string, number>;
  files: string[];
  ips: string[];
  alert_ids: string[];
  max_severity: Severity | null;
  max_risk: number;
  max_score: number;
  last_seen: number;
  first_seen: number;
  techniques: string[];
  triage_summaries: string[];
}

export interface ExternalIpInfo {
  id: string;
  ip: string;
  apps: string[];
  hosts: string[];
  event_count: number;
  alert_count: number;
  harmless: boolean;
  is_ioc: boolean;
  directions: string[];
  ports: string[];
  last_seen: number;
  max_severity: Severity | null;
  events_by_name: Record<string, number>;
}

export interface FileInfo {
  id: string;
  path: string;
  apps: string[];
  hosts: string[];
  event_count: number;
  alert_count: number;
  harmless: boolean;
  events_by_name: Record<string, number>;
  max_severity: Severity | null;
  max_risk: number;
  last_seen: number;
}

export interface ConnectionInfo {
  id: string;
  ip: string;
  app: string;
  apps: string[];
  hosts: string[];
  directions: string[];
  ports: string[];
  event_count: number;
  alert_count: number;
  harmless: boolean;
  is_ioc: boolean;
  last_seen: number;
  max_severity: Severity | null;
}

export interface CategoryInfo {
  id: string;
  key: "network" | "apps" | "files";
  label: string;
  count: number;
  alert_count: number;
  harmless: boolean;
  description: string;
  items: string[];
}

export interface LinkInfo {
  id: string;
  source: string;
  target: string;
  kind: "app-system" | "app-ip" | "scan" | "file-cat";
  app?: string;
  ip?: string;
  category?: string;
  event_count: number;
  alert_count: number;
  harmless: boolean;
  is_ioc?: boolean;
  directions?: string[];
  ports?: string[];
  hosts?: string[];
  ops?: Record<string, number>;
  files?: string[];
  ips?: string[];
  max_severity?: Severity | null;
  description: string;
}

export interface SystemUsage {
  id: string;
  label: string;
  hostname: string;
  os: string;
  python: string;
  cpu_percent: number | null;
  memory_percent: number | null;
  memory_used_gb: number | null;
  memory_total_gb: number | null;
  disk_percent: number | null;
  disk_used_gb: number | null;
  disk_total_gb: number | null;
  uptime_seconds: number | null;
  process_count: number | null;
  usage_source: string;
  monitored_hosts: string[];
  event_count: number;
  alert_count: number;
  harmless: boolean;
  app_count: number;
}

export interface AiSoarInfo {
  id: string;
  label: string;
  status: string;
  verdict: string;
  events_analyzed: number;
  session_events: number;
  harmful_events: number;
  alerts_total: number;
  blocked_ips: number;
  pending_approvals: number;
  tickets: number;
  detector_engine: string;
  detector_model_active?: boolean;
  detector_status?: string;
  llm_backend: string;
  ollama_model: string;
  dry_run: boolean;
  playbooks_loaded: number;
  iocs_loaded: number;
  events_total: number;
  top_techniques: Record<string, number>;
}

export interface SystemView {
  generated_at: number;
  system: SystemUsage;
  ai_soar: AiSoarInfo;
  categories: CategoryInfo[];
  applications: AppInfo[];
  external_ips: ExternalIpInfo[];
  files: FileInfo[];
  connections: ConnectionInfo[];
  links: LinkInfo[];
  events: SystemEvent[];
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...(init?.headers || {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = await res.json();
      detail = data.error || detail;
    } catch {
      /* ignore */
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  metrics: () => request<Metrics>("/api/v1/metrics"),
  alerts: (limit = 100) => request<AlertRecord[]>(`/api/v1/alerts?limit=${limit}`),
  approvals: () => request<ApprovalRecord[]>("/api/v1/approvals"),
  playbooks: () => request<PlaybookDef[]>("/api/v1/playbooks"),
  state: () => request<ResponseState>("/api/v1/state"),
  audit: (limit = 100) => request<AuditRecord[]>(`/api/v1/audit?limit=${limit}`),
  auditVerify: () => request<AuditIntegrity>("/api/v1/audit/verify"),
  results: () => request<EvaluationResult>("/api/v1/results"),
  llmBenchmark: () => request<LlmBenchmark>("/api/v1/llm-benchmark"),
  scenarios: () => request<Scenario[]>("/api/v1/scenarios"),
  system: () => request<SystemView>("/api/v1/system"),
  mitre: () => request<MitreTechnique[]>("/api/v1/mitre"),
  mitreDetail: (id: string) =>
    request<MitreTechniqueDetail>(`/api/v1/mitre/${encodeURIComponent(id)}`),
  customOptions: () => request<CustomOptions>("/api/v1/custom-simulation/options"),
  customEvent: (step: CustomStepSpec) =>
    request<CustomEventResponse>("/api/v1/custom-events", {
      method: "POST",
      body: JSON.stringify(step),
    }),
  decide: (id: string, approve: boolean) =>
    request<{ ok: boolean; status: string }>(`/api/v1/approvals/${id}/decide`, {
      method: "POST",
      body: JSON.stringify({ approve, actor: "local-analyst", note: "Dashboard decision" }),
    }),
  reset: () => request<{ ok: boolean; message: string }>("/api/v1/reset", { method: "POST" }),
  ingest: (event: Record<string, unknown>) =>
    request<{
      alerted: boolean;
      alert?: AlertRecord;
      detection?: Record<string, number | string | boolean>;
      risk?: { risk_score: number; severity: Severity; factors: Record<string, number> };
      enrichment?: {
        primary_technique: string;
        primary_technique_name: string;
        primary_tactic: string;
        ioc_hit: boolean;
      };
      detect_ms?: number;
    }>("/api/v1/events", { method: "POST", body: JSON.stringify(event) }),
};
