import React, { useState, useEffect } from "react";
import { Box, Typography, Container, Paper, Button, Alert } from "@mui/material";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from "react-chartjs-2";
import { useNavigate } from "react-router-dom";

export const LiveDetectionPage = () => {
  const navigate = useNavigate();
  const [status, setStatus] = useState("connecting...");
  const [fps, setFps] = useState("0");
  const [latency, setLatency] = useState("0ms");
  const [predictions, setPredictions] = useState([]);
  const [isConnected, setIsConnected] = useState(false);

  useEffect(() => {
    // Connect to WebSocket for live analysis
    const ws = new WebSocket("ws://localhost:8000/analysis/ws/live-analysis");
    
    ws.onopen = () => setIsConnected(true);
    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      setPredictions(data.predictions || []);
      setFps(data.fps || "0");
      setLatency(data.latency || "0ms");
    };
    ws.onclose = () => setStatus("disconnected");
    ws.onerror = () => setStatus("error");
    
    return () => {
      ws.close();
    };
  }, []);

  const stopDetection = () => {
    setStatus("stopped");
    // WebSocket will close on unmount
  };

  return (
    <Container sx={{ p: 2, maxWidth: "lg" }}>
      <Typography variant="h4" gutterBottom>
        Live Deepfake Detection
      </Typography>
      
      <Paper sx={{ p: 2, mb: 2 }}>
        <Box display="flex" justifyContent="space-between" alignItems="center">
          <Typography variant="subtitle1">Status: {status}</Typography>
          <Button disabled={isConnected} onClick={stopDetection}>Stop</Button>
        </Box>
      </Paper>
      
      <Paper sx={{ p: 2, mb: 2, height: "400px", overflow: "auto" }}>
        <Typography variant="subtitle2">Face Predictions</Typography>
        {predictions.length === 0 
          ? <Typography color="text.secondary">No faces detected yet...</Typography>
          : (
            <Table sx={{ width: "100%" }} aria-label="face predictions table">
              <TableHead>
                <TableRow>
                  <TableCell>Frame</TableCell>
                  <TableCell>Label</TableCell>
                  <TableCell>Confidence</TableCell>
                  <TableCell>Probabilities</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {predictions.slice(-20).map((pred, idx) => (
                  <TableRow key={idx} sx={{ bgcolor: "action.hover" }}>
                    <TableCell>{pred.frame}</TableCell>
                    <TableCell color="primary">{pred.result.label}</TableCell>
                    <TableCell>{pred.result.confidence}%</TableCell>
                    <TableCell>{JSON.stringify(pred.result.probabilities)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
      </Paper>
      
      <Paper sx={{ p: 2, mt: 2 }}>
        <Typography variant="subtitle2">Performance</Typography>
        <Table>
          <TableRow>
            <TableCell>FPS</TableCell>
            <TableCell>{fps}</TableCell>
          </TableRow>
          <TableRow>
            <TableCell>Latency</TableCell>
            <TableCell>{latency}</TableCell>
          </TableRow>
        </Table>
      </Paper>
    </Container>
  );
};
