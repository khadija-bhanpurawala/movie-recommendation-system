import axios from 'axios';

const API_BASE = 'http://localhost:5000/api';

const api = axios.create({
  baseURL: API_BASE,
  timeout: 15000,
});

export const getRecommendations = (userId, k = 10) =>
  api.get('/recommend', { params: { user_id: userId, k } }).then(r => r.data);

export const getUserInfo = (userId) =>
  api.get('/user_info', { params: { user_id: userId } }).then(r => r.data);

export const getResults = () =>
  api.get('/results').then(r => r.data);

export const getGAHistory = () =>
  api.get('/ga_history').then(r => r.data);

export const getMovie = (movieId) =>
  api.get(`/movie/${movieId}`).then(r => r.data);

export const compareModels = () =>
  api.post('/compare_models').then(r => r.data);

export const healthCheck = () =>
  api.get('/health').then(r => r.data);

export default api;
