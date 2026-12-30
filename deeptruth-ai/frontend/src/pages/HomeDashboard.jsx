import React, { useEffect } from "react";
import { Box, AppBar, Toolbar, Typography, CircularProgress, Alert } from "@mui/material";

export const HomeDashboard = () => {
  const [systemStatus, setSystemStatus] = useState("initializing...");
  const [deviceInfo, setDeviceInfo] = useState({});
  const [apiHealth, setApiHealth] = useState("checking...");

  useEffect(() => {
    // Check API health
    fetch("http://localhost:8000/health")
      .then((res) => res.json())
      .then((data) => {
        setApiHealth(data.status || "unknown");
        setDeviceInfo(data);
      })
      .catch(() => setApiHealth("disconnected"));
    
    // Check system status
    fetch("http://localhost:8000/api/status")
      .then((res) => res.json())
      .then((data) => setSystemStatus(data.status || "unknown"))
      .catch(() => setSystemStatus("offline"));
  }, []);

  return (
    <Box sx={{ p: 4, maxWidth: "lg" }}>
      <AppBar position="static">
        <Toolbar>
          <Typography variant="h6">DeepTruth AI Dashboard</Typography>
        </Toolbar>
      </AppBar>
      
      <Container sx={{ pt: 2, maxWidth: "lg" }}>
        <Typography variant="h5" gutterBottom>
          System Overview
        </Typography>
        
        <Box sx={{ display: "grid", gap: 2, mb: 2, gridTemplateRows: "auto auto auto" }}>
          <Box>
            <Typography variant="body1">API Status</Typography>
            <Chip label={apiHealth} sx={{ background: apiHealth === "healthy" ? "green" : "gray" }} />
          </Box>
          <Box>
            <Typography variant="body1">Device</Typography>
            <Chip label={deviceInfo.cuda_available ? "CUDA Available" : "CPU Only"} sx={{ background: deviceInfo.cuda_available ? "green" : "gray" }} />
          </Box>
          <Box>
            <Typography variant="body1">System Status</Typography>
            <Chip label={systemStatus} sx={{ background: systemStatus === "operational" ? "green" : "gray" }} />
          </Box>
        </Box>
        
        <Typography variant="body2" color="text.secondity">
          Welcome to DeepTruth AI - A production-oriented deepfake detection system.
        </Typography>
        
        <CircularProgress size={100} sx={{ mt: 4 }} />
      </Container>
    </Box>
  );
};
