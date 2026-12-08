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

export interface PredictionFormProps {
  onPredict: (payload: PredictionPayload) => Promise<PredictionResult>;
}

export interface PredictionTableProps {
  predictions: PredictionRecord[];
  loading: boolean;
}
