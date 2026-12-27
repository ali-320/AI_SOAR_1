import { create } from "zustand";

import type { HoverInfo } from "@/lib/sceneModel";

export interface HoverState {
  type: "node" | "link";
  id: string;
  info: HoverInfo;
}

export interface FocusState {
  kind: "node" | "link";
  id: string;
}

interface SceneStore {
  hover: HoverState | null;
  focus: FocusState | null;
  showGrid: boolean;
  showLabels: boolean;
  setHover: (hover: HoverState) => void;
  clearHover: (id?: string) => void;
  setFocus: (focus: FocusState | null) => void;
  toggleGrid: () => void;
  toggleLabels: () => void;
}

export const useSceneStore = create<SceneStore>((set) => ({
  hover: null,
  focus: null,
  showGrid: true,
  showLabels: true,
  setHover: (hover) => set({ hover }),
  clearHover: (id) =>
    set((state) => (id && state.hover?.id !== id ? state : { hover: null })),
  setFocus: (focus) => set({ focus, hover: null }),
  toggleGrid: () => set((state) => ({ showGrid: !state.showGrid })),
  toggleLabels: () => set((state) => ({ showLabels: !state.showLabels })),
}));
