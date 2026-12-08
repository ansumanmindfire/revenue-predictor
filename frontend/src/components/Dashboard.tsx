import { useEffect, useState } from 'react';
import { fetchPredictions, submitPrediction } from '../api/predictApi';
import type {
  PredictionPayload,
  PredictionRecord,
  PredictionResult,
} from '../types/prediction';
import PredictionForm from './PredictionForm';
import PredictionTable from './PredictionTable';

export default function Dashboard() {
  const [predictions, setPredictions] = useState<PredictionRecord[]>([]);
  const [loading, setLoading] = useState(true);

  async function loadHistory() {
    try {
      const data = await fetchPredictions();
      setPredictions(data);
    } catch {
      // Keep existing list if backend history is unreachable
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadHistory();
  }, []);

  async function handlePredict(
    payload: PredictionPayload,
  ): Promise<PredictionResult> {
    const result = await submitPrediction(payload);
    await loadHistory();
    return result;
  }

  return (
    <div className="min-h-screen p-6 max-w-6xl mx-auto">
      <h1 className="text-2xl font-bold mb-6">Movie Revenue Predictor</h1>

      <div className="grid grid-cols-1 md:grid-cols-12 gap-6 items-start">
        <div className="md:col-span-5">
          <PredictionForm onPredict={handlePredict} />
        </div>
        <div className="md:col-span-7">
          <PredictionTable predictions={predictions} loading={loading} />
        </div>
      </div>
    </div>
  );
}
