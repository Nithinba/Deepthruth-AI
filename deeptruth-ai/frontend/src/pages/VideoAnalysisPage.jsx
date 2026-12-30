import React, { useState, useEffect } from "react";
import { Box, Typography, Container, Paper, Button, FileInput, Alert } from "@mui/material";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from "react-chartjs-2";
import { useNavigate } from "react-router-dom";

export const VideoAnalysisPage = () => {
  const navigate = useNavigate();
  const [analysisResult, setAnalysisResult] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [fileName, setFileName] = useState("No file selected");
  const [report, setReport] = useState(null);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    
    const validTypes = ["video/mp4", "video/avi", "video/mov", "video/webm"];
    if (!validTypes.includes(file.type) && !file.name.match(/\.(mp4|avi|mov|webm)$/i)) {
      alert("Please upload a valid video file (mp4, avi, mov, webm)");
      return;
    }
    
    setFileName(file.name);
    
    // Upload to backend
    const formData = new FormData();
    formData.append("file", file);
    
    setIsAnalyzing(true);
    
    fetch("http://localhost:8000/analysis/video", {
      method: "POST",
      body: formData
    })
    .then(async (res) => {
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Analysis failed");
      setAnalysisResult(data);
      setReport(data.analysis);
      setIsAnalyzing(false);
    })
    .catch((err) => {
      console.error(err);
      alert("Analysis error: " + err.message);
      setIsAnalyzing(false);
    });
  };

  const getOverallLabel = (label) => {
    const labels = { REAL: "Real", FAKE: "Fake", UNCERTAIN: "Uncertain" };
    return labels[label] || label;
  };

  const getColor = (label) => {
    const colors = { REAL: "green", FAKE: "red", UNCERTAIN: "orange" };
    return colors[label] || "gray";
  };

  if (!analysisResult) {
    return (
      <Container sx={{ p: 4, maxWidth: "lg" }}>
        <Typography variant="h4" gutterBottom>
          Video Analysis
        </Typography>
        <Paper sx={{ p: 2, mb: 2 }}>
          <Box>
            <Typography variant="body1">Upload a video file to analyze for deepfakes.</Typography>
            <Button variant="outlined" onClick={() => document.querySelector('input[type="file"]').click()}>
              Browse Videos
            </Button>
            <input type="file" style={{ display: "none" }} accept="video/*" />
          </Box>
        </Paper>
      </Container>
    );
  }

  const overall = analysisResult.overall_classification;
  const summary = analysisResult.prediction_summary;

  return (
    <Container sx={{ p: 4, maxWidth: "lg" }}>
      <Typography variant="h4" gutterBottom>
        Video Analysis Results
      </Typography>
      
      {/* Overall Classification */}
      <Paper sx={{ p: 2, mb: 2, borderLeft: 4, borderColor: getColor(overall.label) }}>
        <Typography variant="h5" sx={{ color: getColor(overall.label) }}>
          Overall Classification: {getOverallLabel(overall.label)}
        </Typography>
        <Typography>Confidence: {overall.confidence}%</Typography>
        {overall.majority_vote and (
          <Typography>Majority Vote: {getOverallLabel(overall.majority_vote)} ({overall.majority_ratio*100:.1f}%)</Typography>
        )}
      </Paper>
      
      {/* Prediction Summary */}
      <Paper sx={{ p: 2, mb: 2 }}>
        <Typography variant="h6">Prediction Summary</Typography>
        <Table>
          <TableRow>
            <TableCell>Total Predictions</TableCell>
            <TableCell>{summary.total_predictions}</TableCell>
          </TableRow>
          <TableRow>
            <TableCell>Real</TableCell>
            <TableCell>{summary.real_predictions} ({summary.real_percentage}%)</TableCell>
          </TableRow>
          <TableRow>
            <TableCell>Fake</TableCell>
            <TableCell>{summary.fake_predictions} ({summary.fake_percentage}%)</TableCell>
          </TableRow>
          <TableRow>
            <TableCell>Uncertain</TableCell>
            <TableCell>{summary.uncertain_predictions} ({summary.uncertain_percentage}%)</TableCell>
          </TableRow>
        </Table>
      </Paper>
      
      {/* Confidence Distribution */}
      {report and report.confidence_distribution and (
        <Paper sx={{ p: 2, mb: 2 }}>
          <Typography variant="h6">Confidence Distribution</Typography>
          <ResponsiveContainer width="100%" height="300">
            <BarChart data={{
              labels: Object.keys(report.confidence_distribution),
              datasets: [
                { label: "Real", data: report.confidence_distribution.real.map(d => d.mean), backgroundColor: "green" },
                { label: "Fake", data: report.confidence_distribution.fake.map(d => d.mean), backgroundColor: "red" },
                { label: "Uncertain", data: report.confidence_distribution.uncertain.map(d => d.mean), backgroundColor: "orange" }
              ]
            }}>
              <XAxis dataKey="label" />
              <YAxis />
              <Tooltip />
            </BarChart>
          </ResponsiveContainer>
        </Paper>
      )}
      
      {/* Suspicious Frames */}
      {report and report.suspicious_frames.length > 0 and (
        <Paper sx={{ p: 2, mb: 2 }}>
          <Typography variant="h6">Suspicious Frames ({len(report.suspicious_frames)})</Typography>
          <Table>
            <TableRow>
              <TableFrame>Frame Index</TableCell>
              <TableCell>Reason</TableCell>
            </TableRow>
            {report.suspicious_frames.map((f, i) => (
              <TableRow key={i}>
                <TableCell>{f}</TableCell>
                <TableCell>Low confidence / Uncertain</TableCell>
              </TableRow>
            ))}
          </Table>
        </Paper>
      )}
      
      {/* Action Buttons */}
      <Paper sx={{ p: 2 }}>
        <Button variant="contained" onClick={() => setAnalysisResult(null)} sx={{ mt: 2 }}>
          Analyze New Video
        </Button>
      </Paper>
    </Container>
  );
};
