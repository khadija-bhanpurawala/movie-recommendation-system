import { useState } from 'react';
import { getRecommendations, getUserInfo } from '../api';

export default function RecommendationsPage() {
  const [userId, setUserId] = useState('');
  const [recommendations, setRecommendations] = useState(null);
  const [userProfile, setUserProfile] = useState(null);
  const [history, setHistory] = useState([]);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleSearch = async () => {
    const id = parseInt(userId);
    if (!id || id < 1 || id > 6040) {
      setError('Please enter a valid User ID (1–6040)');
      return;
    }

    setLoading(true);
    setError('');
    setRecommendations(null);
    setUserProfile(null);
    setHistory([]);
    setHistoryOpen(false);

    try {
      const [recData, userData] = await Promise.all([
        getRecommendations(id, 10),
        getUserInfo(id),
      ]);
      setRecommendations(recData.recommendations);
      setUserProfile(userData.profile);
      setHistory(userData.history);
    } catch (err) {
      const msg = err.response?.data?.error || 'Failed to fetch data. Is the Flask API running?';
      setError(msg);
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter') handleSearch();
  };

  return (
    <div className="page">
      <div className="page-header">
        <h1>🎬 Movie Recommendations</h1>
        <p>Enter a user ID to get personalized top-10 recommendations from the GA-optimized LightGCN model</p>
      </div>

      <div className="search-section">
        <input
          id="user-id-input"
          type="number"
          className="search-input"
          placeholder="Enter User ID (1–6040)..."
          value={userId}
          onChange={(e) => setUserId(e.target.value)}
          onKeyDown={handleKeyDown}
          min={1}
          max={6040}
        />
        <button id="search-btn" className="search-btn" onClick={handleSearch} disabled={loading}>
          {loading ? 'Searching...' : 'Get Recommendations'}
        </button>
      </div>

      {error && <div className="error-msg">{error}</div>}

      {loading && (
        <div className="loading">
          <div className="loading-spinner" />
          Generating recommendations...
        </div>
      )}

      {userProfile && (
        <div className="user-card">
          <div className="user-avatar">
            {userProfile.gender === 'Male' ? '👨' : '👩'}
          </div>
          <div className="user-details">
            <div className="user-detail">
              <span className="user-detail-label">User ID</span>
              <span className="user-detail-value">#{userProfile.user_id}</span>
            </div>
            <div className="user-detail">
              <span className="user-detail-label">Gender</span>
              <span className="user-detail-value">{userProfile.gender}</span>
            </div>
            <div className="user-detail">
              <span className="user-detail-label">Age</span>
              <span className="user-detail-value">{userProfile.age}</span>
            </div>
            <div className="user-detail">
              <span className="user-detail-label">Occupation</span>
              <span className="user-detail-value">{userProfile.occupation}</span>
            </div>
          </div>
        </div>
      )}

      {recommendations && (
        <>
          <h2 style={{ fontSize: '1.1rem', fontWeight: 600, marginBottom: '1rem', color: 'var(--text-secondary)' }}>
            Top 10 Recommendations
          </h2>
          <div className="movies-grid">
            {recommendations.map((movie) => (
              <div key={movie.movie_id} className="movie-card">
                <div className="movie-rank">{movie.rank}</div>
                <div className="movie-title">{movie.title}</div>
                <div className="movie-genres">
                  {movie.genres.split('|').map((genre) => (
                    <span key={genre} className="genre-badge">{genre}</span>
                  ))}
                </div>
                <div className="movie-score">
                  Score: <span>{movie.score.toFixed(4)}</span>
                </div>
              </div>
            ))}
          </div>
        </>
      )}

      {history.length > 0 && (
        <div className="history-section">
          <button
            className="history-toggle"
            onClick={() => setHistoryOpen(!historyOpen)}
          >
            <span className={`arrow ${historyOpen ? 'open' : ''}`}>▶</span>
            Viewing History ({history.length} movies rated ≥ 4)
          </button>
          {historyOpen && (
            <div className="history-list">
              {history.map((item, idx) => (
                <div key={idx} className="history-item">
                  <div className="history-item-title">{item.title}</div>
                  <div className="history-item-genres">{item.genres}</div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {!loading && !recommendations && !error && (
        <div className="empty-state">
          <div className="icon">🔍</div>
          <p>Enter a User ID above to discover personalized movie recommendations</p>
        </div>
      )}
    </div>
  );
}
