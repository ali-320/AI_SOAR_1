import clsx, { type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cx(...args: ClassValue[]) {
  return twMerge(clsx(...args));
}

export const focusInput = [
  "focus:ring-2",
  "focus:ring-indigo-200 focus:dark:ring-indigo-700/30",
  "focus:border-indigo-500 focus:dark:border-indigo-700",
];

export const focusRing = [
  "outline outline-offset-2 outline-0 focus-visible:outline-2",
  "outline-indigo-500 dark:outline-indigo-500",
];

export const usNumberformatter = (number: number, decimals = 0) =>
  Intl.NumberFormat("us", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(Number(number));

export const percentageFormatter = (number: number, decimals = 1) => {
  if (!Number.isFinite(number)) return "0%";
  const formattedNumber = new Intl.NumberFormat("en-US", {
    style: "percent",
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(number);
  const symbol = number > 0 ? "+" : "";
  return `${symbol}${formattedNumber}`;
};

export const formatters: Record<string, (value: number) => string> = {
  currency: (number: number, currency = "USD") =>
    new Intl.NumberFormat("en-US", { style: "currency", currency }).format(number),
  unit: (number: number) => usNumberformatter(number),
};
