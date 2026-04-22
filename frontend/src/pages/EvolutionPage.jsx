import { useState, useEffect } from 'react';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Area, AreaChart,
} from 'recharts';
import { getGAHistory } from '../api';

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
        <p style={{ color: 'var(--text-muted)', marginBottom: 4 }}>Generation {label}</p>
        <p style={{ color: '#818cf8', fontWeight: 600 }}>
          NDCG@10: {payload[0].value.toFixed(4)}
        </p>
      </div>
    );
  }
  return null;
};

export default function EvolutionPage() {
  const [gaData, setGaData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    const fetchData = async () => {
      try {
        const data = await getGAHistory();
        setGaData(data);
      } catch (err) {
        setError('Failed to load GA history. Is the Flask API running?');
      } finally {
        setLoading(false);
      }
    };
    fetchData();
  }, []);

  if (loading) {
    return (
      <div className="page">
        <div className="loading"><div className="loading-spinner" />Loading GA evolution data...</div>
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

  const fitnessHistory = gaData?.fitness_history || [];
  const bestConfig = gaData?.best_config || {};
  const allIndividuals = gaData?.all_individuals || [];

  // Chart data
  const chartData = fitnessHistory.map((fitness, idx) => ({
    generation: idx + 1,
    fitness: fitness,
  }));

  // Best individual per generation from all_individuals
  const genBestMap = {};
  allIndividuals.forEach((ind) => {
    const gen = ind.generation;
    if (!genBestMap[gen] || ind.fitness > genBestMap[gen].fitness) {
      genBestMap[gen] = ind;
    }
  });
  const genBestList = Object.entries(genBestMap)
    .sort(([a], [b]) => Number(a) - Number(b))
    .map(([gen, ind]) => ({ gen: Number(gen), ...ind }));

  return (
    <div className="page">
      <div className="page-header">
        <h1>🧬 GA Evolution</h1>
        <p>Genetic Algorithm hyperparameter optimization progress across generations</p>
      </div>

      {/* Best Config Found */}
      <div className="config-grid">
        <div className="config-item">
          <div className="config-item-label">Layers</div>
          <div className="config-item-value">{bestConfig.n_layers ?? '—'}</div>
        </div>
        <div className="config-item">
          <div className="config-item-label">Embedding Dim</div>
          <div className="config-item-value">{bestConfig.embedding_dim ?? '—'}</div>
        </div>
        <div className="config-item">
          <div className="config-item-label">Learning Rate</div>
          <div className="config-item-value">{bestConfig.learning_rate ?? '—'}</div>
        </div>
        <div className="config-item">
          <div className="config-item-label">Dropout</div>
          <div className="config-item-value">{bestConfig.dropout ?? '—'}</div>
        </div>
      </div>

      {/* Fitness Chart */}
      <div className="chart-container">
        <h3>📈 Best Fitness (NDCG@10) per Generation</h3>
        {chartData.length > 0 ? (
          <ResponsiveContainer width="100%" height={350}>
            <AreaChart data={chartData} margin={{ top: 10, right: 30, left: 10, bottom: 10 }}>
              <defs>
                <linearGradient id="fitnessGradient" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#6366f1" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#6366f1" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
              <XAxis
                dataKey="generation"
                stroke="var(--text-muted)"
                fontSize={12}
                label={{ value: 'Generation', position: 'insideBottom', offset: -5, fill: 'var(--text-muted)', fontSize: 12 }}
              />
              <YAxis
                stroke="var(--text-muted)"
                fontSize={12}
                domain={['dataMin - 0.005', 'dataMax + 0.005']}
                tickFormatter={(v) => v.toFixed(3)}
                label={{ value: 'NDCG@10', angle: -90, position: 'insideLeft', offset: 10, fill: 'var(--text-muted)', fontSize: 12 }}
              />
              <Tooltip content={<CustomTooltip />} />
              <Area
                type="monotone"
                dataKey="fitness"
                stroke="#6366f1"
                strokeWidth={2.5}
                fill="url(#fitnessGradient)"
                dot={{ r: 4, fill: '#6366f1', strokeWidth: 2, stroke: '#0a0e1a' }}
                activeDot={{ r: 6, fill: '#818cf8', strokeWidth: 2, stroke: '#0a0e1a' }}
              />
            </AreaChart>
          </ResponsiveContainer>
        ) : (
          <div className="empty-state"><p>No fitness history available</p></div>
        )}
      </div>

      {/* Generation Table */}
      {genBestList.length > 0 && (
        <div className="chart-container" style={{ marginTop: '1.5rem' }}>
          <h3>🏆 Best Individual per Generation</h3>
          <div className="comparison-table-wrapper">
            <table className="gen-table">
              <thead>
                <tr>
                  <th>Gen</th>
                  <th>Layers</th>
                  <th>Dim</th>
                  <th>LR</th>
                  <th>Dropout</th>
                  <th>NDCG@10</th>
                </tr>
              </thead>
              <tbody>
                {genBestList.map((row) => (
                  <tr key={row.gen}>
                    <td>{row.gen}</td>
                    <td>{row.config?.n_layers}</td>
                    <td>{row.config?.embedding_dim}</td>
                    <td>{row.config?.learning_rate}</td>
                    <td>{row.config?.dropout}</td>
                    <td style={{ color: '#818cf8', fontWeight: 600 }}>
                      {row.fitness?.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
