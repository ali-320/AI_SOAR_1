"use client";

import {
  AlertTriangle,
  CheckCircle2,
  FlaskConical,
  Grid3x3,
  Maximize2,
  Minimize2,
  RotateCcw,
  Tags,
} from "lucide-react";
import { useTheme } from "next-themes";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type { SystemView } from "@/lib/api";
import { buildSceneModel, type HoverInfo } from "@/lib/sceneModel";
import { cx } from "@/lib/utils";
import { useSceneStore } from "@/store/useSceneStore";
import DrillPanel from "./DrillPanel";
import SystemScene from "./SystemScene";

const TONE_BORDER: Record<string, string> = {
  ok: "border-emerald-300/70 dark:border-emerald-500/40",
  alert: "border-red-300/70 dark:border-red-500/40",
  scan: "border-violet-300/70 dark:border-violet-500/40",
  info: "border-indigo-300/70 dark:border-indigo-500/40",
};

const TONE_TEXT: Record<string, string> = {
  ok: "text-emerald-700 dark:text-emerald-300",
  alert: "text-red-700 dark:text-red-300",
  scan: "text-violet-700 dark:text-violet-300",
  info: "text-indigo-700 dark:text-indigo-300",
};

const TONE_DOT: Record<string, string> = {
  ok: "bg-emerald-500",
  alert: "bg-red-500",
  scan: "bg-violet-500",
  info: "bg-indigo-500",
};

function HoverInfoBox({
  info,
  x,
  y,
}: {
  info: HoverInfo;
  x: number;
  y: number;
}) {
  const tone = info.tone || "info";
  return (
    <div
      className={cx(
        "pointer-events-none fixed z-[95] w-[300px] rounded-2xl border bg-gradient-to-br from-white/95 via-white/95 to-indigo-50/90 px-3.5 py-3 shadow-[0_20px_50px_-12px_rgba(79,70,229,0.45)] backdrop-blur-md dark:from-gray-950/95 dark:via-gray-950/95 dark:to-indigo-950/80",
        TONE_BORDER[tone],
      )}
      style={{ left: x, top: y }}
      role="status"
    >
      <div className="flex items-start justify-between gap-2.5">
        <div className="min-w-0">
          <div className="truncate text-xs font-semibold text-gray-900 dark:text-gray-50">
            {info.title}
          </div>
          {info.subtitle && (
            <div className="mt-1 text-[10px] leading-snug text-gray-500 dark:text-gray-400">
              {info.subtitle}
            </div>
          )}
        </div>
        {info.status && (
          <span
            className={cx(
              "inline-flex shrink-0 items-center gap-1 rounded-md bg-gray-100/80 px-1.5 py-0.5 text-[10px] font-semibold dark:bg-gray-800/80",
              TONE_TEXT[tone],
            )}
          >
            <span className={cx("size-1.5 rounded-full", TONE_DOT[tone])} />
            {info.status}
          </span>
        )}
      </div>
      {info.rows.length > 0 && (
        <dl className="mt-2.5 grid grid-cols-2 gap-x-3 gap-y-1.5">
          {info.rows.map((r) => (
            <div key={r.label} className="min-w-0">
              <dt className="truncate text-[9px] uppercase tracking-wide text-gray-400 dark:text-gray-500">
                {r.label}
              </dt>
              <dd
                className="truncate text-[10px] font-medium text-gray-700 dark:text-gray-200"
                title={r.value}
              >
                {r.value}
              </dd>
            </div>
          ))}
        </dl>
      )}
      {info.hint && (
        <p className="mt-2.5 border-t border-indigo-100/80 pt-2 text-[10px] text-indigo-600 dark:border-indigo-500/20 dark:text-indigo-300">
          {info.hint}
        </p>
      )}
    </div>
  );
}

export default function System3D({
  view,
  onOpenCustomSimulation,
}: {
  view: SystemView | null;
  onOpenCustomSimulation?: () => void;
}) {
  const { resolvedTheme } = useTheme();
  const [mounted, setMounted] = useState(false);
  const wrapperRef = useRef<HTMLDivElement>(null);

  const [nativeFs, setNativeFs] = useState(false);
  const [overlayFs, setOverlayFs] = useState(false);
  const fullscreen = nativeFs || overlayFs;

  const hover = useSceneStore((s) => s.hover);
  const focus = useSceneStore((s) => s.focus);
  const setFocus = useSceneStore((s) => s.setFocus);
  const showGrid = useSceneStore((s) => s.showGrid);
  const showLabels = useSceneStore((s) => s.showLabels);
  const toggleGrid = useSceneStore((s) => s.toggleGrid);
  const toggleLabels = useSceneStore((s) => s.toggleLabels);
  const clearHover = useSceneStore((s) => s.clearHover);

  const [pointer, setPointer] = useState({ x: 0, y: 0 });

  useEffect(() => {
    setMounted(true);
    const el = wrapperRef.current;
    return () => {
      setFocus(null);
      clearHover();
      if (typeof document !== "undefined" && el && document.fullscreenElement === el) {
        document.exitFullscreen().catch(() => {});
      }
    };
  }, [setFocus, clearHover]);

  useEffect(() => {
    const onChange = () => {
      setNativeFs(document.fullscreenElement === wrapperRef.current);
    };
    document.addEventListener("fullscreenchange", onChange);
    return () => document.removeEventListener("fullscreenchange", onChange);
  }, []);

  useEffect(() => {
    if (!overlayFs) return;
    const previous = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOverlayFs(false);
    };
    window.addEventListener("keydown", onKey);
    return () => {
      document.body.style.overflow = previous;
      window.removeEventListener("keydown", onKey);
    };
  }, [overlayFs]);

  const toggleFullscreen = useCallback(async () => {
    const el = wrapperRef.current;
    if (!el) return;
    if (nativeFs) {
      try {
        await document.exitFullscreen();
      } catch {
        /* ignore */
      }
      return;
    }
    if (overlayFs) {
      setOverlayFs(false);
      return;
    }
    if (el.requestFullscreen) {
      try {
        await el.requestFullscreen();
        return;
      } catch {
        /* use the fixed overlay as a fallback */
      }
    }
    setOverlayFs(true);
  }, [nativeFs, overlayFs]);

  const dark = mounted ? resolvedTheme === "dark" : false;

  const model = useMemo(() => (view ? buildSceneModel(view) : null), [view]);

  const handleMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const boxW = 310;
    const boxH = 260;
    const vw = typeof window !== "undefined" ? window.innerWidth : 1200;
    const vh = typeof window !== "undefined" ? window.innerHeight : 800;
    const x = Math.max(8, Math.min(e.clientX + 18, vw - boxW - 8));
    const y = Math.max(8, Math.min(e.clientY + 20, vh - boxH));
    setPointer({ x, y });
  };

  if (!model || !view) {
    return (
      <div className="flex h-[540px] items-center justify-center rounded-2xl border border-dashed border-slate-300/80 bg-white/60 text-sm text-gray-500 dark:border-white/10 dark:bg-gray-950/60 dark:text-gray-400">
        Loading system map...
      </div>
    );
  }

  const ai = view.ai_soar;

  return (
    <div
      ref={wrapperRef}
      className={cx(
        "system-map-shell system-map-surface relative w-full overflow-hidden rounded-2xl border border-slate-200/80 shadow-[0_18px_48px_-24px_rgba(79,70,229,0.5)] dark:border-white/10",
        overlayFs
          ? "fixed inset-0 z-[70] h-screen w-screen rounded-none border-0"
          : "h-[560px] sm:h-[620px]",
      )}
      onMouseMove={handleMove}
    >
      <SystemScene
        nodes={model.nodes}
        links={model.links}
        positions={model.positions}
        dark={dark}
      />

      {/* Top-left guidance and live summary */}
      <div className="pointer-events-none absolute left-4 top-4 z-20 max-w-[62%] space-y-2">
        <div className="rounded-xl border border-white/70 bg-white/75 px-3 py-2 text-[11px] text-gray-600 shadow-sm backdrop-blur-md dark:border-white/10 dark:bg-gray-950/65 dark:text-gray-300">
          Drag to rotate · Scroll to zoom · Hover for details · Click to zoom in
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span
            className={cx(
              "inline-flex items-center gap-1 rounded-full border px-2.5 py-1 text-[10px] font-semibold shadow-sm backdrop-blur-md",
              ai.harmful_events === 0
                ? "border-emerald-300/70 bg-emerald-50/90 text-emerald-700 dark:border-emerald-500/40 dark:bg-emerald-950/70 dark:text-emerald-300"
                : "border-red-300/70 bg-red-50/90 text-red-700 dark:border-red-500/40 dark:bg-red-950/70 dark:text-red-300",
            )}
          >
            AI-SOAR: {ai.verdict}
          </span>
          <span className="inline-flex items-center gap-1 rounded-full border border-white/70 bg-white/75 px-2.5 py-1 text-[10px] text-gray-600 shadow-sm backdrop-blur-md dark:border-white/10 dark:bg-gray-950/65 dark:text-gray-300">
            {ai.events_analyzed} analyzed · {ai.harmful_events} harmful
          </span>
          <span
            title={
              ai.detector_model_active
                ? "The trained live detector model loaded and scored the events."
                : "The trained detector model is not loaded. The system used the heuristic fallback rules."
            }
            className={cx(
              "inline-flex items-center gap-1 rounded-full border px-2.5 py-1 text-[10px] font-semibold shadow-sm backdrop-blur-md",
              ai.detector_model_active
                ? "border-emerald-300/70 bg-emerald-50/90 text-emerald-700 dark:border-emerald-500/40 dark:bg-emerald-950/70 dark:text-emerald-300"
                : "border-amber-300/70 bg-amber-50/90 text-amber-800 dark:border-amber-500/40 dark:bg-amber-950/70 dark:text-amber-300",
            )}
          >
            {ai.detector_model_active ? (
              <CheckCircle2 className="size-3" />
            ) : (
              <AlertTriangle className="size-3" />
            )}
            Detector: {ai.detector_model_active ? "live model active" : "heuristic fallback"}
          </span>
        </div>
      </div>

      {/* Top-right controls */}
      <div className="absolute right-4 top-4 z-20 flex flex-wrap items-center justify-end gap-2">
        {focus && (
          <button
            type="button"
            onClick={() => setFocus(null)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/70 bg-white/85 px-2.5 py-1.5 text-[11px] font-medium text-gray-600 shadow-sm backdrop-blur-md transition-colors hover:bg-white dark:border-white/10 dark:bg-gray-950/70 dark:text-gray-300 dark:hover:bg-gray-900"
          >
            <RotateCcw className="size-3.5" />
            Reset view
          </button>
        )}
        {onOpenCustomSimulation && (
          <button
            type="button"
            onClick={() => {
              if (overlayFs) setOverlayFs(false);
              if (typeof document !== "undefined" && document.fullscreenElement) {
                document.exitFullscreen().catch(() => {});
              }
              onOpenCustomSimulation();
            }}
            title="Open the Custom Simulation Lab under the 3D map"
            aria-label="Open the Custom Simulation Lab under the 3D map"
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/70 bg-white/85 px-2.5 py-1.5 text-[11px] font-semibold text-indigo-700 shadow-sm backdrop-blur-md transition-colors hover:bg-white dark:border-white/10 dark:bg-gray-950/70 dark:text-indigo-300 dark:hover:bg-gray-900"
          >
            <FlaskConical className="size-3.5" />
            Custom simulation
          </button>
        )}
        <button
          type="button"
          onClick={toggleFullscreen}
          title={fullscreen ? "Exit full screen" : "Show the 3D view in full screen"}
          aria-label={fullscreen ? "Exit full screen" : "Show the 3D view in full screen"}
          className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-400/40 bg-gradient-to-r from-indigo-600 to-violet-600 px-2.5 py-1.5 text-[11px] font-semibold text-white shadow-md shadow-indigo-500/30 transition-all hover:from-indigo-500 hover:to-violet-500"
        >
          {fullscreen ? <Minimize2 className="size-3.5" /> : <Maximize2 className="size-3.5" />}
          {fullscreen ? "Exit full screen" : "Full screen"}
        </button>
        <button
          type="button"
          onClick={toggleGrid}
          title="Show or hide the grid"
          aria-label="Show or hide the grid"
          className={cx(
            "inline-flex size-8 items-center justify-center rounded-lg border shadow-sm backdrop-blur-md transition-colors",
            showGrid
              ? "border-indigo-300 bg-indigo-50/90 text-indigo-700 dark:border-indigo-500/40 dark:bg-indigo-950/70 dark:text-indigo-300"
              : "border-white/70 bg-white/85 text-gray-500 dark:border-white/10 dark:bg-gray-950/70 dark:text-gray-400",
          )}
        >
          <Grid3x3 className="size-3.5" />
        </button>
        <button
          type="button"
          onClick={toggleLabels}
          title="Show or hide labels"
          aria-label="Show or hide labels"
          className={cx(
            "inline-flex size-8 items-center justify-center rounded-lg border shadow-sm backdrop-blur-md transition-colors",
            showLabels
              ? "border-indigo-300 bg-indigo-50/90 text-indigo-700 dark:border-indigo-500/40 dark:bg-indigo-950/70 dark:text-indigo-300"
              : "border-white/70 bg-white/85 text-gray-500 dark:border-white/10 dark:bg-gray-950/70 dark:text-gray-400",
          )}
        >
          <Tags className="size-3.5" />
        </button>
      </div>

      {/* Legend */}
      <div className="pointer-events-none absolute bottom-4 left-4 z-20 flex flex-wrap items-center gap-x-4 gap-y-1.5 rounded-xl border border-white/70 bg-white/75 px-3 py-2 text-[10px] text-gray-600 shadow-sm backdrop-blur-md dark:border-white/10 dark:bg-gray-950/65 dark:text-gray-300">
        <span className="inline-flex items-center gap-1.5">
          <span className="size-2 rounded-full bg-emerald-500" /> Clean
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="size-2 rounded-full bg-red-500" /> Harmful
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="size-2 rounded-full bg-violet-500" /> AI-SOAR scan
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="size-2 rounded-full bg-slate-400" /> External IP
        </span>
      </div>

      {/* Drill-down panel */}
      <DrillPanel view={view} />

      {/* Floating hover summary near the mouse */}
      {hover ? <HoverInfoBox info={hover.info} x={pointer.x} y={pointer.y} /> : null}

      {/* Quiet baseline info when there is no data yet */}
      {view.events.length === 0 && (
        <div className="pointer-events-none absolute inset-x-0 bottom-16 z-10 flex justify-center px-4">
          <div className="rounded-xl border border-dashed border-slate-300 bg-white/80 px-4 py-2.5 text-center text-[11px] text-gray-500 backdrop-blur-md dark:border-white/15 dark:bg-gray-950/70 dark:text-gray-400">
            No activity yet. Start a simulation to fill the system map and stats step by step.
          </div>
        </div>
      )}
    </div>
  );
}
