import React from "react";
import { Box, AppBar, Toolbar, Tab, Tabs, Typography, Container, Chip } from "@mui/material";

export const MainLayout = ({ children }: { children: React.ReactNode }) => {
  return (
    <Box sx={{ minHeight: "100vh" }}>
      <AppBar position="static">
        <Toolbar>
          <Typography variant="h6">
            DeepTruth AI
          </Typography>
        </Toolbar>
      </AppBar>
      
      <Container sx={{ pt: 2, maxWidth: "lg" }}>
        <Tabs value="1" onChange={()} aria-label="deepfake detection tabs">
          <Tab label="Live Detection" component="li" />
          <Tab label="Video Analysis" component="li" />
          <Tab label="Image Analysis" component="li" />
          <Tab label="Model Training" component="li" />
          <Tab label="Model Evaluation" component="li" />
          <Tab label="Detection History" component="li" />
          <Tab label="System Settings" component="li" />
        </Tabs>
      </Container>
      
      <Container sx={{ pt: 2, maxWidth: "lg", flexGrow: 1 }}>
        {children}
      </Container>
    </Box>
  );
};
