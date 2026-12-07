import {
  API_URL,
  LOAD_HISTORY_ERROR,
  PREDICTION_FAILED_ERROR,
} from '../constants/apiConstants';
import type {
  PredictionPayload,
  PredictionRecord,
  PredictionResult,
} from '../types/prediction';

export async function fetchPredictions(): Promise<PredictionRecord[]> {
  const res = await fetch(`${API_URL}/predictions`);
  if (!res.ok) {
    throw new Error(LOAD_HISTORY_ERROR);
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
    throw new Error(err.message || PREDICTION_FAILED_ERROR);
  }

  const data: { predicted_revenue: number } = await res.json();
  const latency_ms = Math.round((performance.now() - start) * 100) / 100;

  return {
    predicted_revenue: data.predicted_revenue,
    latency_ms,
    started_at: startedAt,
  };
}
