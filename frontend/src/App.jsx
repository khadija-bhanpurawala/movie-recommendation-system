import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import Navbar from './components/Navbar';
import RecommendationsPage from './pages/RecommendationsPage';
import EvolutionPage from './pages/EvolutionPage';
import ComparisonPage from './pages/ComparisonPage';

export default function App() {
  return (
    <Router>
      <Navbar />
      <Routes>
        <Route path="/" element={<RecommendationsPage />} />
        <Route path="/evolution" element={<EvolutionPage />} />
        <Route path="/comparison" element={<ComparisonPage />} />
      </Routes>
    </Router>
  );
}
