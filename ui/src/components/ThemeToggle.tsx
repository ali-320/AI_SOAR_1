"use client";

import { Monitor, Moon, Sun } from "lucide-react";
import { useTheme } from "next-themes";
import { useEffect, useState } from "react";

import { cx } from "@/lib/utils";

export default function ThemeToggle() {
  const { theme, setTheme } = useTheme();
  const [mounted, setMounted] = useState(false);

  useEffect(() => setMounted(true), []);

  const options: Array<{ value: string; icon: typeof Sun; label: string }> = [
    { value: "light", icon: Sun, label: "Light mode" },
    { value: "dark", icon: Moon, label: "Dark mode" },
    { value: "system", icon: Monitor, label: "System mode" },
  ];

  return (
    <div
      className="inline-flex items-center rounded-xl border border-slate-200/80 bg-white/75 p-1 shadow-sm backdrop-blur-md dark:border-white/10 dark:bg-gray-900/60"
      role="group"
      aria-label="Color theme"
    >
      {options.map((opt) => {
        const Icon = opt.icon;
        const active = mounted && theme === opt.value;
        return (
          <button
            key={opt.value}
            type="button"
            title={opt.label}
            aria-label={opt.label}
            aria-pressed={active}
            onClick={() => setTheme(opt.value)}
            className={cx(
              "rounded-lg p-1.5 transition-all",
              active
                ? "bg-gradient-to-br from-indigo-600 to-violet-600 text-white shadow-sm shadow-indigo-500/30"
                : "text-gray-500 hover:bg-indigo-50 hover:text-indigo-700 dark:text-gray-400 dark:hover:bg-white/10 dark:hover:text-indigo-200",
            )}
          >
            <Icon className="size-3.5" aria-hidden="true" />
          </button>
        );
      })}
    </div>
  );
}
