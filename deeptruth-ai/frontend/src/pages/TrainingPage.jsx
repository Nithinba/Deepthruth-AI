import React, { useState, useEffect } from "react";
import { Box, Typography, Container, Paper, Button, Select, MenuItem, Slider, CircularProgress, Alert } from "@mui/material";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from "react-chartjs-2";

export const TrainingPage = () => {
  const [trainingActive, setTrainingActive] = useState(false);
  const [epoch, setEpoch] = useState(0);
  const [loss, setLoss] = useState(0);
  const [accuracy, setAccuracy] = useState(0);
  const [learningRate, setLearningRate] = useState(0.001);
  const [batchSize, setBatchSize] = useState(32);
  const [modelName, setModelName] = useState("efficientnet_b0");
  const [experimentName, setExperimentName] = useState("deepfake_experiment");
  const [trainingHistory, setTrainingHistory] = useState({"loss": [], "accuracy": []});
  const [gpuUsage, setGpuUsage] = useState("0%");
  const [ramUsage, setRamUsage] = useState("0%");

  const startTraining = () => {
    setTrainingActive(true);
    // In a real implementation, this would start a background training process
    // For now, simulate training progress
    const interval = setInterval(() => {
      setEpoch(prev => {
        if (prev >= 10) {
          clearInterval(interval);
          setTrainingActive(false);
          return prev;
        }
        setLoss(prev => Math.max(0, prev - 0.05).toFixed(4));
        setAccuracy(prev => Math.min(100, prev + 2));
        setLearningRate(prev => prev * 0.95);
        setGpuUsage(prev => Math.min(99, parseFloat(prev) + 1) + "%");
        setRamUsage(prev => Math.min(95, parseFloat(prev) + 0.5) + "%");
        return prev + 1;
      });
    }, 1000);
  };

  const stopTraining = () => {
    setTrainingActive(false);
    setEpoch(0);
    setLoss(0);
    setAccuracy(0);
  };

  if (!trainingActive) {
    return (
      <Container sx={{ p: 4, maxWidth: "lg" }}>
        <Typography variant="h4" gutterBottom>
          Model Training
        </Typography>
        
        <Paper sx={{ p: 2, mb: 2 }}>
          <Typography variant="body1">Configure and start training your deepfake detector.</Typography>
          
          <Typography variant="subtitle2">Model Architecture</Typography>
          <Select labelId="model-select" value={modelName} onChange={(e) => setModelName(e.target.value)}>
            <MenuItem value="efficientnet_b0">EfficientNet-B0</MenuItem>
            <MenuItem value="efficientnet_b3">EfficientNet-B3</MenuItem>
            <MenuItem value="xception">XceptionNet</MenuItem>
            <MenuItem value="vit_base_patch16_224">Vision Transformer</MenuItem>
            <MenuItem value="lstm_temporal">Temporal (CNN+LSTM)</MenuItem>
          </Select>
        </Paper>
        
        <Paper sx={{ p: 2, mb: 2 }}>
          <Typography variant="subtitle2">Training Configuration</Typography>
          <Box sx={{ display: "grid", gap: 2, gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))" }}>
            <Typography>Batch Size</Typography>
            <Slider value={batchSize} onChange={(e) => setBatchSize(e.target.value)} sx={{ width: 200 }} />
            <Typography>{batchSize}</Typography>
            
            <Typography>Learning Rate</Typography>
            <Slider value={learningRate} onChange={(e) => setLearningRate(parseFloat(e.target.value))} sx={{ width: 200 }} />
            <Typography>{learningRate.toFixed(6)}</Typography>
            
            <Typography>Epochs</Typography>
            <Slider value={10} onChange={(e) => {}} sx={{ width: 200 }} />
            <Typography>10</Typography>
          </Box>
        </Paper>
        
        <Paper sx={{ p: 2, mb: 2 }}>
          <Typography variant="subtitle2">Experiment</Typography>
          <InputLabel id="experiment-label">Experiment Name</InputLabel>
          <Select value={experimentName} onChange={(e) => setExperimentName(e.target.value)}>
            <MenuItem value="deepfake_experiment">Default Experiment</MenuItem>
            <MenuItem value="effnet_b0_run1">EfficientNet Run 1</MenuItem>
            <MenuItem value="xception_run1">Xception Run 1</MenuItem>
          </Select>
          
          <Button variant="contained" onClick={startTraining} disabled={trainingActive} sx={{ mt: 2 }}>
            {trainingActive ? "Training..." : "Start Training"}
          </Button>
          <Button variant="outlined" onClick={stopTraining} disabled={!trainingActive} sx={{ mt: 2 }}>
            Stop
          </Button>
        </Paper>
        
        <Paper sx={{ p: 2, mb: 2 }}>
          <Typography variant="subtitle2">Training Progress</Typography>
          <Table>
            <TableRow>
              <TableCell>Epoch</TableCell>
              <TableCell>{epoch}/10</TableCell>
            </TableRow>
            <TableRow>
              <TableCell>Loss</TableCell>
              <TableCell>{loss}</TableCell>
            </TableRow>
            <TableRow>
              <TableCell>Accuracy</TableCell>
              <TableCell>{accuracy}%</TableCell>
            </TableRow>
          </Table>
        </Paper>
        
        <Paper sx={{ p: 2 }}>
          <Typography variant="subtitle2">GPU / RAM Usage</Typography>
          <Table>
            <TableRow>
              <TableCell>GPU</TableCell>
              <TableCell>{gpuUsage}</TableCell>
            </TableRow>
            <TableRow>
              <TableCell>RAM</TableCell>
              <TableCell>{ramUsage}</TableCell>
            </TableRow>
          </Table>
        </Paper>
        
        <Paper sx={{ p: 2 }}>
          <Typography variant="subtitle2">Recent Training History</Typography>
          <ResponsiveContainer width="100%" height="200">
            <BarChart data={{
              labels: Array.from({length: epoch}, (_, i) => i + 1),
              datasets: [
                { label: "Loss", data: trainingHistory.loss.slice(-10).map(l => parseFloat(l).toFixed(4)), backgroundColor: "red" },
                { label: "Accuracy", data: trainingHistory.accuracy.slice(-10).map(a => parseFloat(a).toFixed(1)), backgroundColor: "green" }
              ]
            }}>
              <XAxis dataKey="label" />
              <YAxis />
              <Tooltip />
            </BarChart>
          </ResponsiveContainer>
        </Paper>
      </Container>
    );
  }

  // While training active - show progress
  return (
    <Container sx={{ p: 4, maxWidth: "lg" }}>
      <Typography variant="h4" gutterBottom>
        Model Training - In Progress
      </Typography>
      <Typography color="secondary">Training experiment: {experimentName}</Typography>
      <CircularProgress size={100} sx={{ mt: 2 }} />
    </Container>
  );
};
