import React, { useState, useEffect } from "react";
import { Box, Typography, CircularProgress, Table, TableRow, TableCell, TableHead, Paper } from "@mui/material";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from "react-chartjs-2";

export const DashboardOverview = () => {
  const [status, setStatus] = useState("initializing...");
  const [fps, setFps] = useState("0");
  const [latency, setLatency] = useState("0ms");

  useEffect(() => {
    // Fetch system status from API
    fetch("/api/status")
      .then((res) => res.json())
      .then((data) => {
        setStatus(data.system || "unknown");
        setFps(data.fps || "0");
        setLatency(data.latency || "0ms");
      })
      .catch(console.error);
  }, []);

  return (
    <Box sx={{ p: 2, textAlign: "center" }}>
      <Typography variant="h6" gutterBottom>
        DeepTruth AI Dashboard
      </Typography>
      <Typography variant="body2" color="text.secondary">
        {status} • {fps} FPS
      </Typography>
      <Typography variant="body2" color="text.secondary">
        Processing Latency: {latency}
      </Typography>
      <CircularProgress size={100} sx={{ mt: 2 }} />
    </Box>
  );
};
