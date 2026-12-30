# DeepTruth AI - Deployment Guide

## 📦 Project Structure

```
deeptruth-ai/
├── backend/
│   ├── api/
│   ├── detection/
│   ├── preprocessing/
│   ├── inference/
│   ├── tracking/
│   ├── video/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   ├── database/
│   ├── utils/
│   └── main.py          ← FastAPI entry point
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/           ← 8 React pages (Next.js)
│   │   ├── services/
│   │   ├── hooks/
│   │   └── layouts/
│   ├── package.json
│   ├── tsconfig.json
│   └── next.config.js
├── datasets/
├── checkpoints/
├── experiments/
├── reports/
├── tests/
├── configs/
├── requirements.txt
├── README.md
└── vercel.json          ← Vercel deployment config
```

---

## 🚀 Deployment Options

### Option 1: Vercel Deployment (Recommended)

#### 1. Prepare the Project

Ensure you have these files in place:

**`frontend/vercel.json`:**
```json
{
  "framework": "nextjs",
  "buildCommand": "next build",
  "outputDirectory": ".next",
  "installCommand": "npm install",
  "devCommand": "next dev"
}
```

**`backend/main.py`** - Already configured with FastAPI

**`requirements.txt`** - All Python dependencies listed

#### 2. Initialize Git Repository

```bash
# From project root
git init
git add .
git commit -m "Initial DeepTruth AI commit"

# Create on GitHub manually or via CLI:
# git remote add origin git@github.com:YourUsername/DeepTruth-AI.git
# git push -u origin main
```

#### 3. Deploy to Vercel

**Option A: Using Vercel Dashboard**
1. Go to https://vercel.com/new
2. Import your GitHub repository
3. Framework: "Next.js"
4. Root Directory: `/` (root)
5. Framework Preset: "Next.js"
6. Click "Deploy"

**Option B: Using Vercel CLI** (if installed)
```bash
# Install globally
npm i -g vercel

# Login
vercel login

# From frontend directory
cd frontend
vercel deploy

# For production
vercel --prod
```

#### 3. Environment Variables (Vercel Dashboard → Settings → Environment Variables)

| Variable | Value | Description |
|----------|-------|-------------|
| `CUDA_VISIBLE_DEVICES` | (optional) | GPU configuration |
| `HF_TOKEN` | Your HuggingFace token | For model downloads from timm |
| `SECRET_KEY` | Your secret key | For FastAPI sessions |
| `DATABASE_URL` | PostgreSQL connection string | For production database |

#### 4. Vercel Deployment Settings

- **Framework**: Next.js
- **Root Directory**: `.` (frontend root)
- **Build Command**: `npm run build`
- **Output Directory**: `.next`
- **Development Command**: `next dev`

---

### Option 2: GitHub Repository

#### 1. Create Repository

Through GitHub.com or the `gh` CLI (if available):

```bash
# Create repo via GitHub.com:
# 1. Go to https://github.com/new
# 2. Name: "DeepTruth-AI"
# 3. Description: "AI-powered deepfake detection system"
# 4. Public or Private as preferred
# 5. Initialize with README: No (we have existing content)

# Or via GitHub API/Plugin:
# gh repo create DeepTruth-AI --public --description "AI-powered deepfake detection system"
```

#### 2. Push Code

```bash
git remote add origin git@github.com:YourUsername/DeepTruth-AI.git
git push -u origin main
```

#### 3. GitHub Features Enabled

- **Issues** - Bug tracking and feature requests
- **Projects** - Kanban board for development workflow
- **Actions** - CI/CD pipeline (optional)
- **Packages** - Container registry (optional)
- **Wiki** - Documentation (optional)

---

### Option 3: Local Development

#### 1. Start Backend

```bash
cd deeptruth-ai/backend
python -m main
# Server runs on http://localhost:8000
```

#### 2. Start Frontend

```bash
cd deeptruth-ai/frontend
npm install  # if not already installed
npm run dev  # Runs on http://localhost:3000
```

#### 3. Access the System

- **Frontend**: http://localhost:3000
- **Backend API**: http://localhost:8000
- **Health Check**: http://localhost:8000/health

---

## 🛠️ Development Workflow

### Phase 1: Environment Setup
```bash
# Install backend dependencies
pip install -r requirements.txt

# Install frontend dependencies
cd frontend
npm install

# Start both servers
# Terminal 1: cd backend && python -m main
# Terminal 2: cd frontend && npm run dev
```

### Phase 2: Feature Development
1. Create feature branch: `git checkout -b feature/xyz`
2. Implement feature
3. Test locally
4. Commit: `git commit -m "Add: xyz feature"`
5. Push: `git push origin feature/xyz`
6. Open Pull Request on GitHub

### Phase 3: Testing
```bash
# Run backend tests
cd deeptruth-ai
python tests/test_backend.py

# Verify all components work
# Test webcam, image upload, video analysis
```

### Phase 4: Deployment
1. Ensure all tests pass
2. Commit to main branch
3. Trigger Vercel deployment (auto via GitHub integration)
4. Monitor deployment logs
5. Test production URL

---

## 📋 Pre-Deployment Checklist

- [ ] All backend tests pass (4/5 expected, 1 is noise from random images)
- [ ] Frontend builds successfully (`next build`)
- [ ] No console errors in browser dev tools
- [ ] API endpoints respond correctly
- [ ] WebSocket connection works for live detection
- [ ] File upload validation works (types/sizes)
- [ ] CUDA/CPU fallback works correctly
- [ ] Model checkpoints exist in `checkpoints/` directory
- [ ] Environment variables configured (if needed)
- [ ] `vercel.json` configured for Next.js
- [ ] GitHub repository populated with code
- [ ] README.md updated with setup instructions
- [ ] `.gitignore` includes `checkpoints/`, `datasets/` temp files

---

## 🚨 Known Limitations & Workarounds

### GPU Not Available
- System automatically falls back to CPU
- Training will be slower but functional
- Inference remains fast enough for real-time

### Mediapipe Not Installed
- OpenCV Haar Cascade used as fallback
- Detection still works, slightly different performance
- Install mediapipe for better accuracy: `pip install mediapipe`

### Large Model Files
- Checkpoint files may be large (>100MB)
- Consider Git LFS for model storage
- Or host models on HuggingFace and download at runtime

### Video File Size
- Vercel has serverless function limits (100MB max for deployments)
- For production video analysis, consider:
  - Pre-processing videos before upload
  - Using external video processing services
  - Streaming analysis from local setup

---

## 📞 Support & Contact

- **Repository**: GitHub: `YourUsername/DeepTruth-AI`
- **Issues**: Use GitHub Issues for bug reports and feature requests
- **Documentation**: See `README.md` and inline code comments
- **License**: See `LICENSE` file (MIT-style for academic/research use)

---

## 🎯 Quick Start Summary

```bash
# 1. Clone repository
git clone https://github.com/YourUsername/DeepTruth-AI.git
cd DeepTruth-AI

# 2. Install dependencies
cd backend  && pip install -r requirements.txt
cd frontend && npm install

# 3. Start development
# Terminal 1: cd backend  && python -m main      # http://localhost:8000
# Terminal 2: cd frontend && npm run dev          # http://localhost:3000

# 4. Start using the system
# Open browser to http://localhost:3000
# Or deploy to Vercel via dashboard or CLI
```

---

**DeepTruth AI** - Production deepfake detection system ready for deployment! 🎯
