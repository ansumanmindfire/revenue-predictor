import { type PredictionRecord } from '../api/predictApi';

interface PredictionTableProps {
  predictions: PredictionRecord[];
  loading: boolean;
}

export default function PredictionTable({
  predictions,
  loading,
}: PredictionTableProps) {
  return (
    <div className="bg-white border border-gray-200 rounded-lg p-6">
      <h2 className="text-lg font-semibold mb-4">Prediction History</h2>

      {loading ? (
        <p className="text-sm text-gray-500">Loading history...</p>
      ) : predictions.length === 0 ? (
        <p className="text-sm text-gray-500">
          No predictions yet. Submit the form to run your first prediction.
        </p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm border-collapse">
            <thead>
              <tr className="border-b border-gray-200 text-xs text-gray-500">
                <th className="py-2 pr-3">Time</th>
                <th className="py-2 pr-3">Latency</th>
                <th className="py-2 pr-3">Budget</th>
                <th className="py-2 pr-3">Genre</th>
                <th className="py-2 pr-3">Year</th>
                <th className="py-2">Predicted Revenue</th>
              </tr>
            </thead>
            <tbody>
              {predictions.map((item) => (
                <tr key={item.id} className="border-b border-gray-100">
                  <td className="py-2 pr-3 text-xs text-gray-600 whitespace-nowrap">
                    {new Date(item.started_at).toLocaleTimeString()}
                  </td>
                  <td className="py-2 pr-3 text-xs text-gray-600 whitespace-nowrap">
                    {item.latency_ms} ms
                  </td>
                  <td className="py-2 pr-3 whitespace-nowrap">
                    {item.budget ? `$${item.budget.toLocaleString()}` : '-'}
                  </td>
                  <td className="py-2 pr-3">{item.primary_genre}</td>
                  <td className="py-2 pr-3">{item.release_year ?? '-'}</td>
                  <td className="py-2 font-medium whitespace-nowrap">
                    ${item.predicted_revenue.toLocaleString(undefined, { maximumFractionDigits: 0 })}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
