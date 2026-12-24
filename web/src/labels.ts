import type { Doc, Status } from "./api";

export const FIELDS: [string, string][] = [
  ["sub_total.subtotal_price", "Subtotal"],
  ["sub_total.discount_price", "Discount"],
  ["sub_total.service_price", "Service"],
  ["sub_total.tax_price", "Tax"],
  ["total.total_price", "Total"],
];

export const STATUS: Record<Status, { icon: string; text: string }> = {
  posted: { icon: "✓", text: "Posted automatically" },
  review: { icon: "!", text: "Needs review" },
  reviewed: { icon: "✓", text: "Reviewed" },
};

const check = (yes: string, no: string, none: string) => (v: number) =>
  v > 0 ? yes : v < 0 ? no : none;
const percent = (v: number) => `${(v * 100).toFixed(1)}%`;

export const SIGNALS: Record<string, { label: string; show: (v: number) => string }> = {
  min_field_prob: { label: "Least certain amount", show: percent },
  total_prob: { label: "Certainty of the total", show: percent },
  competing_total: { label: "Rival number for the total", show: percent },
  possible_missed_field: { label: "Possible missed amount", show: percent },
  min_field_ocr_conf: { label: "Legibility of the amounts", show: percent },
  mean_ocr_conf: { label: "Legibility of the page", show: percent },
  sum_check: {
    label: "Subtotal, tax and total add up",
    show: check("Yes", "No", "Cannot check"),
  },
  cash_check: {
    label: "Cash minus change equals total",
    show: check("Yes", "No", "Cannot check"),
  },
  items_check: { label: "Line items add up", show: check("Yes", "No", "Cannot check") },
  rules_agree: {
    label: "Keyword rules find the same total",
    show: check("Yes", "No", "No total found"),
  },
  conflicting_values: {
    label: "Two values for one field",
    show: (v) => (v ? "Yes" : "No"),
  },
  fields_found: { label: "Fields found", show: (v) => `${v} of 5` },
};

export const DRIFT: Record<string, string> = {
  mean_ocr_conf: "Legibility of the page",
  min_field_ocr_conf: "Legibility of the amounts",
  score: "Score",
};

export const money = (v: number) => v.toLocaleString("en-US", { maximumFractionDigits: 2 });
export const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;

/** Fields where the reviewer's values differ from what was extracted. */
export function changes(doc: Doc): { label: string; before: string; after: string }[] {
  if (!doc.corrected) return [];
  const show = (v: number[] | undefined) => (v ?? []).map(money).join(" ; ") || "none";
  return FIELDS.map(([key, label]) => ({
    label,
    before: show(doc.record[key]),
    after: show(doc.corrected?.[key]),
  })).filter((c) => c.before !== c.after);
}

/** Fields where the extraction differs from the dataset annotation; null if there is none. */
export function mistakes(doc: Doc): { label: string; read: string; actual: string }[] | null {
  const truth = doc.annotated;
  if (!truth || !Object.values(truth).some((v) => v.length > 0)) return null;
  const show = (v: number[] | undefined) =>
    (v ?? []).map(Math.abs).sort((a, b) => a - b).map(money).join(" ; ") || "none";
  return FIELDS.map(([key, label]) => ({
    label,
    read: show(doc.record[key]),
    actual: show(truth[key]),
  })).filter((m) => m.read !== m.actual);
}
