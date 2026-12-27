// Tremor Raw Button [v0.1.1] (adapted: lucide-react loader, no Radix Slot)

import { Loader2 } from "lucide-react";
import React from "react";
import { tv, type VariantProps } from "tailwind-variants";

import { cx, focusRing } from "@/lib/utils";

const buttonVariants = tv({
  base: [
    "relative inline-flex items-center justify-center whitespace-nowrap rounded-md border px-3 py-2 text-center text-sm font-medium shadow-sm transition-all duration-100 ease-in-out",
    "disabled:pointer-events-none disabled:shadow-none",
    focusRing,
  ],
  variants: {
    variant: {
      primary: [
        "border-transparent",
        "text-white",
        "bg-gradient-to-r from-indigo-600 to-violet-600",
        "shadow-md shadow-indigo-500/25",
        "hover:from-indigo-500 hover:to-violet-500",
        "disabled:from-gray-200 disabled:to-gray-200 disabled:text-gray-400 disabled:shadow-none",
        "disabled:dark:from-gray-800 disabled:dark:to-gray-800 disabled:dark:text-gray-600",
      ],
      secondary: [
        "border-gray-300 dark:border-gray-800",
        "text-gray-900 dark:text-gray-50",
        "bg-white dark:bg-gray-950",
        "hover:bg-gray-50 dark:hover:bg-gray-900/60",
        "disabled:text-gray-400",
        "disabled:dark:text-gray-600",
      ],
      light: [
        "shadow-none",
        "border-transparent",
        "text-gray-900 dark:text-gray-50",
        "bg-gray-200 dark:bg-gray-900",
        "hover:bg-gray-300/70 dark:hover:bg-gray-800/80",
        "disabled:bg-gray-100 disabled:text-gray-400",
        "disabled:dark:bg-gray-800 disabled:dark:text-gray-600",
      ],
      ghost: [
        "shadow-none",
        "border-transparent",
        "text-gray-900 dark:text-gray-50",
        "hover:bg-gray-100 dark:hover:bg-gray-800/80",
        "disabled:text-gray-400",
        "disabled:dark:text-gray-600",
      ],
      destructive: [
        "text-white",
        "border-transparent",
        "bg-red-600 dark:bg-red-700",
        "hover:bg-red-700 dark:hover:bg-red-600",
        "disabled:bg-red-300 disabled:text-white",
        "disabled:dark:bg-red-950 disabled:dark:text-red-400",
      ],
    },
  },
  defaultVariants: {
    variant: "primary",
  },
});

interface ButtonProps
  extends React.ComponentPropsWithoutRef<"button">,
    VariantProps<typeof buttonVariants> {
  isLoading?: boolean;
  loadingText?: string;
}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  (
    {
      isLoading = false,
      loadingText,
      className,
      disabled,
      variant,
      children,
      ...props
    }: ButtonProps,
    forwardedRef,
  ) => {
    return (
      <button
        ref={forwardedRef}
        className={cx(buttonVariants({ variant }), className)}
        disabled={disabled || isLoading}
        {...props}
      >
        {isLoading ? (
          <span className="pointer-events-none flex shrink-0 items-center justify-center gap-1.5">
            <Loader2 className="size-4 shrink-0 animate-spin" aria-hidden="true" />
            <span>{loadingText ? loadingText : children}</span>
          </span>
        ) : (
          children
        )}
      </button>
    );
  },
);

Button.displayName = "Button";

export { Button, buttonVariants, type ButtonProps };
