import { useState, type FormEvent } from 'react';
import {
  type PredictionPayload,
  type PredictionResult,
} from '../api/predictApi';

interface PredictionFormProps {
  onPredict: (payload: PredictionPayload) => Promise<PredictionResult>;
}

const initialValues = {
  budget: '50000000',
  runtime: '120',
  release_year: '2020',
  release_month: '7',
  original_language: 'en',
  primary_genre: 'Action',
  primary_country: 'US',
};

export default function PredictionForm({ onPredict }: PredictionFormProps) {
  const [form, setForm] = useState(initialValues);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError('');
    setLoading(true);

    try {
      const payload: PredictionPayload = {
        budget: form.budget ? Number(form.budget) : null,
        runtime: form.runtime ? Number(form.runtime) : null,
        release_year: form.release_year ? Number(form.release_year) : null,
        release_month: form.release_month ? Number(form.release_month) : null,
        original_language: form.original_language || 'en',
        primary_genre: form.primary_genre || 'Drama',
        primary_country: form.primary_country || 'US',
      };

      const data = await onPredict(payload);
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Something went wrong');
    } finally {
      setLoading(false);
    }
  }

  function handleRetry() {
    setResult(null);
    setError('');
  }

  if (result) {
    return (
      <div className="bg-white border border-gray-200 rounded-lg p-6">
        <h2 className="text-lg font-semibold mb-4">Prediction Result</h2>

        <div className="bg-gray-50 border border-gray-200 rounded-md p-4 mb-5 space-y-2">
          <p className="text-sm text-gray-500">Predicted Revenue</p>
          <p className="text-2xl font-bold text-gray-900">
            ${result.predicted_revenue.toLocaleString(undefined, { maximumFractionDigits: 0 })}
          </p>
          <p className="text-xs text-gray-500">
            Latency: {result.latency_ms} ms
          </p>
        </div>

        <button
          type="button"
          onClick={handleRetry}
          className="w-full bg-gray-900 text-white py-2 px-4 rounded-md text-sm font-medium hover:bg-gray-800 cursor-pointer"
        >
          Try Again
        </button>
      </div>
    );
  }

  return (
    <form
      onSubmit={handleSubmit}
      className="bg-white border border-gray-200 rounded-lg p-6 space-y-4"
    >
      <h2 className="text-lg font-semibold">Movie Details</h2>

      <div className="grid grid-cols-2 gap-3">
        <div>
          <label className="block text-xs font-medium text-gray-600 mb-1">
            Budget (USD)
          </label>
          <input
            type="number"
            min="1"
            value={form.budget}
            onChange={(e) => setForm({ ...form, budget: e.target.value })}
            className="w-full border border-gray-300 rounded-md px-3 py-1.5 text-sm"
          />
        </div>

        <div>
          <label className="block text-xs font-medium text-gray-600 mb-1">
            Runtime (min)
          </label>
          <input
            type="number"
            min="1"
            value={form.runtime}
            onChange={(e) => setForm({ ...form, runtime: e.target.value })}
            className="w-full border border-gray-300 rounded-md px-3 py-1.5 text-sm"
          />
        </div>

        <div>
          <label className="block text-xs font-medium text-gray-600 mb-1">
            Release Year
          </label>
          <input
            type="number"
            min="1888"
            max="2100"
            value={form.release_year}
            onChange={(e) => setForm({ ...form, release_year: e.target.value })}
            className="w-full border border-gray-300 rounded-md px-3 py-1.5 text-sm"
          />
        </div>

        <div>
          <label className="block text-xs font-medium text-gray-600 mb-1">
            Release Month
          </label>
          <input
            type="number"
            min="1"
            max="12"
            value={form.release_month}
            onChange={(e) => setForm({ ...form, release_month: e.target.value })}
            className="w-full border border-gray-300 rounded-md px-3 py-1.5 text-sm"
          />
        </div>

        <div>
          <label className="block text-xs font-medium text-gray-600 mb-1">
            Language
          </label>
          <input
            type="text"
            value={form.original_language}
            onChange={(e) =>
              setForm({ ...form, original_language: e.target.value })
            }
            className="w-full border border-gray-300 rounded-md px-3 py-1.5 text-sm"
          />
        </div>

        <div>
          <label className="block text-xs font-medium text-gray-600 mb-1">
            Primary Genre
          </label>
          <input
            type="text"
            value={form.primary_genre}
            onChange={(e) => setForm({ ...form, primary_genre: e.target.value })}
            className="w-full border border-gray-300 rounded-md px-3 py-1.5 text-sm"
          />
        </div>
      </div>

      <div>
        <label className="block text-xs font-medium text-gray-600 mb-1">
          Primary Country
        </label>
        <input
          type="text"
          value={form.primary_country}
          onChange={(e) => setForm({ ...form, primary_country: e.target.value })}
          className="w-full border border-gray-300 rounded-md px-3 py-1.5 text-sm"
        />
      </div>

      {error && <p className="text-xs text-red-600">{error}</p>}

      <button
        type="submit"
        disabled={loading}
        className="w-full bg-gray-900 text-white py-2 px-4 rounded-md text-sm font-medium hover:bg-gray-800 disabled:opacity-50 cursor-pointer"
      >
        {loading ? 'Predicting...' : 'Predict Revenue'}
      </button>
    </form>
  );
}
