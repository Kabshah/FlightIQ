import axios from 'axios';

const client = axios.create({
  baseURL: import.meta.env.VITE_API_URL || 'http://localhost:8000',
  headers: {
    'Content-Type': 'application/json',
  },
});

export const predictFlight = async (data) => {
  const response = await client.post('/predict', data);
  return response.data;
};

export const explainPrediction = async (data) => {
  const response = await client.post('/explain', data);
  return response.data;
};

export const getMetrics = async () => {
  const response = await client.get('/metrics');
  return response.data;
};

export const getHistory = async () => {
  const response = await client.get('/history');
  return response.data;
};

export default client;
