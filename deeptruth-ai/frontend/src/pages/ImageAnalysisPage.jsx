import React, { useState, useEffect } from "react";
import { Box, Typography, Container, Paper, Button, FileInput, Alert } from "@mui/material";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from "react-chartjs-2";

export const ImageAnalysisPage = () => {
  const [analysisResult, setAnalysisResult] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [fileName, setFileName] = useState("No file selected");
  const [report, setReport] = useState(null);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    
    const validTypes = ["image/jpeg", "image/jpg", "image/png", "image/webp"];
    if (!validTypes.includes(file.type) && !file.name.match(/\.(jpg|jpeg|png|webp)$/i)) {
      alert("Please upload a valid image file (jpg, jpeg, png, webp)");
      return;
    }
    
    setFileName(file.name);
    
    const formData = new FormData();
    formData.append("file", file);
    
    setIsAnalyzing(true);
    
    fetch("http://localhost:8000/analysis/image", {
      method: "POST",
      body: formData
    })
    .then(async (res) => {
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Analysis failed");
      setAnalysisResult(data);
      setReport(data);
      setIsAnalyzing(false);
    })
    .catch((err) => {
      console.error(err);
      alert("Analysis error: " + err.message);
      setIsAnalyzing(false);
    });
  };

  const getLabelColor = (label) => {
    const colors = { REAL: "green", FAKE: "red", UNCERTAIN: "orange" };
    return colors[label] || "gray";
  };

  const getOverallLabel = (label) => {
    const labels = { REAL: "Real", FAKE: "Fake", UNCERTAIN: "Uncertain" };
    return labels[label] || label;
  };

  if (!analysisResult) {
    return (
      <Container sx={{ p: 4, maxWidth: "lg" }}>
        <Typography variant="h4" gutterBottom>
          Image Analysis
        </Typography>
        <Paper sx={{ p: 2, mb: 2 }}>
          <Box>
            <Typography variant="body1">Upload an image file to analyze for deepfakes.</Typography>
            <Button variant="outlined" onClick={() => document.querySelector('input[type="file"]').click()}>
              Browse Images
            </Button>
            <input type="file" style={{ display: "none" }} accept="image/*" />
          </Box>
        </Paper>
      </Container>
    );
  }

  const predictions = analysisResult.predictions || [];
  const overall = analysisResult.overall_prediction;

  return (
    <Container sx={{ p: 4, maxWidth: "lg" }}>
      <Typography variant="h4" gutterBottom>
        Image Analysis Results
      </Typography>
      
      {/* Overall Prediction */}
      <Paper sx={{ p: 2, mb: 2, borderLeft: 4, borderColor: getLabelColor(overall.label) }}>
        <Typography variant="h5" sx={{ color: getLabelColor(overall.label) }}>
          Overall: {getOverallLabel(overall.label)}
        </Typography>
        <Typography>Confidence: {overall.confidence}%</Typography>
      </Paper>
      
      {/* Individual Face Predictions */}
      {predictions.length > 0 and (
        <Paper sx={{ p: 2, mb: 2 }}>
          <Typography variant="h6">Face Predictions ({predictions.length} faces)</Typography>
          <Table>
            <TableHead>
              <TableRow>
                <TableCell>Face</TableCell>
                <TableCell>Label</TableCell>
                <TableCell>Confidence</TableCell>
                <TableCell>Probabilities</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {predictions.map((pred, idx) => (
                <TableRow key={idx} sx={{ bgcolor: "action.hover" }}>
                  <TableCell>{idx + 1}</TableCell>
                  <TableCell color="primary">{pred.result.label}</TableCell>
                  <TableCell>{pred.result.confidence}%</TableCell>
                  <TableCell>{JSON.stringify(pred.result.probabilities)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </Paper>
      )}
      
      {/* Confidence Distribution for real/fake/uncertain across all faces */}
      {predictions.length > 0 and (
        <Paper sx={{ p: 2, mb: 2 }}>
          <Typography variant="h6">Confidence Distribution</Typography>
          <ResponsiveContainer width="100%" height="300">
            <BarChart data={{
              labels: ["Real Confidence", "Fake Confidence", "Uncertain Confidence"],
              datasets: [
                { label: "Real", data: [predictions.reduce((sum, p) => sum + (p.result.label === "REAL" ? p.result.confidence : 0), 0) / predictions.length], backgroundColor: "green" },
                { label: "Fake", data: [predictions.reduce((sum, p) => sum + (p.result.label === "FAKE" ? p.result.confidence : 0), 0) / predictions.length], backgroundColor: "red" },
                { label: "Uncertain", data: [predictions.reduce((sum, p) => sum + (p.result.label === "UNCERTAIN" ? p.result.confidence : 0), 0) / predictions.length], backgroundColor: "orange" }
              ]
            }}>
              <XAxis dataKey="label" />
              <YAxis min={0} max={100} />
              <Tooltip />
            </BarChart>
          </ResponsiveContainer>
        </Paper>
      )}
      
      {/* Action Buttons */}
      <Paper sx={{ p: 2 }}>
        <Button variant="contained" onClick={() => setAnalysisResult(null)} sx={{ mt: 2 }}>
          Analyze New Image
        </Button>
      </Paper>
    </Container>
  );
};
