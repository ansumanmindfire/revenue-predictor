export interface PredictionPayload {
  budget: number | null;
  runtime: number | null;
  release_year: number | null;
  release_month: number | null;
  original_language: string;
  primary_genre: string;
  primary_country: string;
}

export interface PredictionResult {
  predicted_revenue: number;
  latency_ms: number;
  started_at: string;
}

export interface PredictionRecord extends PredictionPayload {
  id: number;
  predicted_revenue: number;
  started_at: string;
  completed_at: string;
  latency_ms: number;
}

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

export async function fetchPredictions(): Promise<PredictionRecord[]> {
  const res = await fetch(`${API_URL}/predictions`);
  if (!res.ok) {
    throw new Error('Failed to load prediction history');
  }
  return res.json();
}

export async function submitPrediction(
  payload: PredictionPayload,
): Promise<PredictionResult> {
  const startedAt = new Date().toISOString();
  const start = performance.now();

  const res = await fetch(`${API_URL}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Prediction request failed');
  }

  const data: { predicted_revenue: number } = await res.json();
  const latency_ms = Math.round((performance.now() - start) * 100) / 100;

  return {
    predicted_revenue: data.predicted_revenue,
    latency_ms,
    started_at: startedAt,
  };
}
