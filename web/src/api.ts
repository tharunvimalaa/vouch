export type Box = [number, number, number, number];
export type RecordValues = Record<string, number[]>;
export type Status = "posted" | "review" | "reviewed";

export interface FieldValue {
  name: string;
  amount: number;
  prob: number;
  ocr_conf: number;
  boxes: Box[];
  text: string;
}

export interface Doc {
  id: string;
  name: string;
  created_at: string;
  status: Status;
  width: number;
  height: number;
  score: number;
  threshold: number | null;
  alpha: number;
  reasons: string[];
  record: RecordValues;
  corrected: RecordValues | null;
  annotated?: RecordValues | null;
  fields: FieldValue[];
  signals: Record<string, number>;
  contributions: Record<string, number>;
  word_boxes: Box[];
  timing_ms: { ocr: number; extract: number };
}

export interface CurvePoint {
  coverage: number;
  risk: number;
  threshold: number;
  wrong: boolean;
}

export interface Policy {
  alpha: number;
  delta: number;
  threshold: number | null;
  coverage: number;
  calibration_risk: number;
  calibration_documents: number;
  deployed_alpha: number;
  curve: CurvePoint[];
}

export interface Drift {
  ready: boolean;
  alarm: boolean;
  window: number;
  needed: number;
  distances: Record<string, number>;
  alarm_level: number;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, init);
  if (!response.ok) {
    let message = `Request failed (${response.status}).`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") message = body.detail;
    } catch {
      // The body was not JSON; keep the status message.
    }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}

export const api = {
  documents: () => request<Doc[]>("/documents"),
  samples: () => request<string[]>("/samples"),
  runSample: (name: string) =>
    request<Doc>(`/samples/${encodeURIComponent(name)}`, { method: "POST" }),
  upload: (file: File) => {
    const body = new FormData();
    body.append("file", file);
    return request<Doc>("/documents", { method: "POST", body });
  },
  review: (id: string, record: RecordValues) =>
    request<Doc>(`/documents/${id}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ record }),
    }),
  policy: (alpha?: number) => request<Policy>(`/policy${alpha ? `?alpha=${alpha}` : ""}`),
  drift: () => request<Drift>("/drift"),
};
