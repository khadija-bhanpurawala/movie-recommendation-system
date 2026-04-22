import { useState, useEffect } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Legend, Cell,
} from 'recharts';
import { compareModels, getResults } from '../api';

const COLORS = {
  MF: '#f59e0b',
  LightGCN_Default: '#06b6d4',
  RandomSearch: '#8b5cf6',
  GA_LightGCN: '#6366f1',
};

const MODEL_LABELS = {
  MF: 'Matrix Factorization',
  LightGCN_Default: 'LightGCN (Default)',
  RandomSearch: 'Random Search',
  GA_LightGCN: 'GA-LightGCN',
};

const CustomTooltip = ({ active, payload, label }) => {
  if (active && payload && payload.length) {
    return (
      <div style={{
        background: 'var(--bg-elevated)',
        border: '1px solid var(--border-accent)',
        borderRadius: 'var(--radius-sm)',
        padding: '10px 14px',
        fontSize: '0.8rem',
      }}>
        <p style={{ color: 'var(--text-muted)', marginBottom: 6 }}>{label}</p>
        {payload.map((entry, i) => (
          <p key={i} style={{ color: entry.color, fontWeight: 500, marginBottom: 2 }}>
            {entry.name}: {entry.value.toFixed(4)}
          </p>
        ))}
      </div>
    );
  }
  return null;
};

export default function ComparisonPage() {
  const [comparison, setComparison] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    const fetchData = async () => {
      try {
        const [compData, resData] = await Promise.all([
          compareModels(),
          getResults(),
        ]);
        setComparison(compData);
        setResults(resData);
      } catch (err) {
        setError('Failed to load comparison data. Is the Flask API running?');
      } finally {
        setLoading(false);
      }
    };
    fetchData();
  }, []);

  if (loading) {
    return (
      <div className="page">
        <div className="loading"><div className="loading-spinner" />Loading model comparison...</div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="page">
        <div className="error-msg">{error}</div>
      </div>
    );
  }

  const compRows = comparison?.comparison || [];
  const gaConfig = comparison?.ga_best_config || {};
  const modelResults = results?.results || {};

  // Prepare chart data: one group per metric, bars per model
  const metrics = ['ndcg', 'recall', 'hr'];
  const metricLabels = { ndcg: 'NDCG@10', recall: 'Recall@10', hr: 'HR@10' };

  const chartData = Object.entries(modelResults).map(([model, m]) => ({
    model: MODEL_LABELS[model] || model,
    'NDCG@10': m.ndcg,
    'Recall@10': m.recall,
    'HR@10': m.hr,
    _key: model,
  }));

  // Find best model
  const bestModel = compRows.find(r => r.is_best);

  // Calculate GA improvement over default
  const gaRow = compRows.find(r => r.model === 'GA_LightGCN');
  const defaultRow = compRows.find(r => r.model === 'LightGCN_Default');

  return (
    <div className="page">
      <div className="page-header">
        <h1>📊 Model Comparison</h1>
        <p>Performance comparison of all 4 models on the test set</p>
      </div>

      {/* Quick Stats */}
      {gaRow && defaultRow && (
        <div className="stats-row">
          <div className="stat-card">
            <div className="stat-card-label">Best Model</div>
            <div className="stat-card-value accent">
              {MODEL_LABELS[bestModel?.model] || bestModel?.model}
            </div>
          </div>
          <div className="stat-card">
            <div className="stat-card-label">NDCG Improvement</div>
            <div className="stat-card-value" style={{ color: '#34d399' }}>
              +{gaRow.ndcg_improvement?.toFixed(1)}%
            </div>
          </div>
          <div className="stat-card">
            <div className="stat-card-label">Recall Improvement</div>
            <div className="stat-card-value" style={{ color: '#34d399' }}>
              +{gaRow.recall_improvement?.toFixed(1)}%
            </div>
          </div>
          <div className="stat-card">
            <div className="stat-card-label">HR Improvement</div>
            <div className="stat-card-value" style={{ color: '#34d399' }}>
              +{gaRow.hr_improvement?.toFixed(1)}%
            </div>
          </div>
        </div>
      )}

      {/* Bar Chart */}
      <div className="chart-container comparison-chart">
        <h3>Performance Metrics (Higher is Better)</h3>
        {chartData.length > 0 ? (
          <ResponsiveContainer width="100%" height={380}>
            <BarChart
              data={chartData}
              margin={{ top: 20, right: 30, left: 10, bottom: 20 }}
              barCategoryGap="20%"
            >
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
              <XAxis
                dataKey="model"
                stroke="var(--text-muted)"
                fontSize={11}
                tick={{ fill: 'var(--text-secondary)' }}
              />
              <YAxis
                stroke="var(--text-muted)"
                fontSize={12}
                tickFormatter={(v) => v.toFixed(2)}
              />
              <Tooltip content={<CustomTooltip />} />
              <Legend
                wrapperStyle={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}
              />
              <Bar dataKey="NDCG@10" radius={[4, 4, 0, 0]} maxBarSize={50}>
                {chartData.map((entry, i) => (
                  <Cell key={i} fill={COLORS[entry._key] || '#6366f1'} fillOpacity={0.9} />
                ))}
              </Bar>
              <Bar dataKey="Recall@10" radius={[4, 4, 0, 0]} maxBarSize={50}>
                {chartData.map((entry, i) => (
                  <Cell key={i} fill={COLORS[entry._key] || '#6366f1'} fillOpacity={0.6} />
                ))}
              </Bar>
              <Bar dataKey="HR@10" radius={[4, 4, 0, 0]} maxBarSize={50}>
                {chartData.map((entry, i) => (
                  <Cell key={i} fill={COLORS[entry._key] || '#6366f1'} fillOpacity={0.35} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        ) : (
          <div className="empty-state"><p>No results data available</p></div>
        )}
      </div>

      {/* Comparison Table */}
      <div className="chart-container">
        <h3>Detailed Metrics</h3>
        <div className="comparison-table-wrapper">
          <table className="comparison-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>NDCG@10</th>
                <th>Recall@10</th>
                <th>HR@10</th>
              </tr>
            </thead>
            <tbody>
              {compRows.map((row) => (
                <tr key={row.model} className={row.is_best ? 'best-row' : ''}>
                  <td>
                    <span style={{
                      display: 'inline-block',
                      width: 10, height: 10,
                      borderRadius: '50%',
                      background: COLORS[row.model] || '#6366f1',
                      marginRight: 8,
                    }} />
                    {MODEL_LABELS[row.model] || row.model}
                    {row.is_best && <span style={{ marginLeft: 8 }}>⭐</span>}
                  </td>
                  <td>
                    {row.ndcg.toFixed(4)}
                    {row.ndcg_improvement != null && (
                      <span className={`improvement-badge ${row.ndcg_improvement >= 0 ? 'positive' : 'negative'}`}>
                        {row.ndcg_improvement >= 0 ? '+' : ''}{row.ndcg_improvement.toFixed(1)}%
                      </span>
                    )}
                  </td>
                  <td>
                    {row.recall.toFixed(4)}
                    {row.recall_improvement != null && (
                      <span className={`improvement-badge ${row.recall_improvement >= 0 ? 'positive' : 'negative'}`}>
                        {row.recall_improvement >= 0 ? '+' : ''}{row.recall_improvement.toFixed(1)}%
                      </span>
                    )}
                  </td>
                  <td>
                    {row.hr.toFixed(4)}
                    {row.hr_improvement != null && (
                      <span className={`improvement-badge ${row.hr_improvement >= 0 ? 'positive' : 'negative'}`}>
                        {row.hr_improvement >= 0 ? '+' : ''}{row.hr_improvement.toFixed(1)}%
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.75rem', marginTop: '0.75rem' }}>
          Improvement percentages are relative to LightGCN (Default).
        </p>
      </div>

      {/* GA Config */}
      {Object.keys(gaConfig).length > 0 && (
        <div className="chart-container" style={{ marginTop: '1.5rem' }}>
          <h3>🧬 GA-Optimized Configuration</h3>
          <div className="config-grid" style={{ marginTop: '1rem', marginBottom: 0 }}>
            <div className="config-item">
              <div className="config-item-label">Layers</div>
              <div className="config-item-value">{gaConfig.n_layers}</div>
            </div>
            <div className="config-item">
              <div className="config-item-label">Embedding Dim</div>
              <div className="config-item-value">{gaConfig.embedding_dim}</div>
            </div>
            <div className="config-item">
              <div className="config-item-label">Learning Rate</div>
              <div className="config-item-value">{gaConfig.learning_rate}</div>
            </div>
            <div className="config-item">
              <div className="config-item-label">Dropout</div>
              <div className="config-item-value">{gaConfig.dropout}</div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
