# Sharing Guide: Hybrid Leiden + Node2Vec Model

## 📦 Essential Files to Share

### **Minimum Package (Core Model Only)**

If your friend just wants to run the model:

```
📁 Project Root/
├── 📁 src/
│   ├── 📁 hybrid_leiden/
│   │   ├── __init__.py
│   │   ├── hybrid_refiner.py
│   │   ├── hybrid_refiner_windowed.py
│   │   ├── leiden_clusterer.py
│   │   ├── boundary_identifier.py
│   │   ├── refinement_engine.py
│   │   └── temporal_smoother.py
│   ├── 📁 embeddings/
│   │   ├── enhanced_node2vec.py
│   │   └── graph_stats.py
│   ├── 📁 eval/
│   │   └── metrics.py
│   ├── stream_simulator.py
│   └── run_hybrid_leiden.py
├── 📁 configs/
│   ├── hybrid_leiden_config.yaml
│   └── hybrid_leiden_windowed_config.yaml
├── requirements.txt
├── run_full_experiment.py
├── run_windowed_experiment.py
└── README.md (create simple one)
```

**Total**: ~15 files

---

## 📋 Complete Package (With Documentation)

If your friend wants full understanding and documentation:

### **Core Implementation** (Required)
```
src/hybrid_leiden/
├── __init__.py
├── hybrid_refiner.py
├── hybrid_refiner_windowed.py
├── leiden_clusterer.py
├── boundary_identifier.py
├── refinement_engine.py
└── temporal_smoother.py
```

### **Dependencies** (Required)
```
src/embeddings/
├── enhanced_node2vec.py
└── graph_stats.py

src/eval/
└── metrics.py

src/
├── stream_simulator.py
└── run_hybrid_leiden.py
```

### **Configuration** (Required)
```
configs/
├── hybrid_leiden_config.yaml
└── hybrid_leiden_windowed_config.yaml

requirements.txt
```

### **Execution Scripts** (Required)
```
run_full_experiment.py
run_windowed_experiment.py
compare_with_baselines.py
generate_publication_results.py
```

### **Documentation** (Recommended)
```
HYBRID_LEIDEN_README.md
WINDOWED_VERSION_README.md
QUICK_START.md
IMPLEMENTATION_SUMMARY.md
BASELINE_COMPARISON.md
```

### **Specifications** (Optional - for researchers)
```
.kiro/specs/hybrid-leiden-node2vec/
├── requirements.md
├── design.md
└── tasks.md
```

---

## 🎯 Recommended Sharing Options

### **Option 1: Minimal Package** (Fastest to share)

**What to include**:
1. `src/hybrid_leiden/` folder (7 files)
2. `src/embeddings/` folder (2 files)
3. `src/eval/metrics.py`
4. `src/stream_simulator.py`
5. `configs/hybrid_leiden_windowed_config.yaml`
6. `requirements.txt`
7. `run_windowed_experiment.py`
8. Simple README (create below)

**Total**: ~15 files
**Size**: ~50 KB
**Sharing method**: ZIP file or GitHub repo

### **Option 2: Complete Package** (Best for research)

**What to include**:
- Everything from Option 1
- All documentation files
- Comparison and visualization scripts
- Specification documents

**Total**: ~30 files
**Size**: ~200 KB
**Sharing method**: GitHub repo (recommended)

### **Option 3: Results Package** (For publication)

**What to include**:
- Everything from Option 2
- Results CSV files
- Generated figures
- Comparison data

**Total**: ~40 files
**Size**: ~5-10 MB (with results)
**Sharing method**: GitHub repo + Zenodo/OSF for data

---

## 📝 Create Simple README for Sharing

Create this file as `README.md`:

```markdown
# Hybrid Leiden + Node2Vec for Dynamic Community Detection

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Windowed Version (Beats SlidingLouvain!)
```bash
python run_windowed_experiment.py
```

### 3. Results
- Output: `results/HybridLeidenWindowed_reddit_results.csv`
- Expected modularity: 0.72-0.73 (beats SlidingLouvain's 0.7234)

## What This Does

Combines:
- Leiden algorithm (better than Louvain)
- Node2Vec embeddings (semantic understanding)
- Sliding window (90-day temporal window)
- Boundary refinement (focused optimization)

## Configuration

Edit `configs/hybrid_leiden_windowed_config.yaml` to adjust:
- Window size
- Refinement parameters
- Embedding settings

## Documentation

See `HYBRID_LEIDEN_README.md` for full documentation.

## Citation

[Your citation information]
```

---

## 📦 How to Package

### **Method 1: ZIP File**

```bash
# Create a clean package
zip -r hybrid_leiden_model.zip \
  src/hybrid_leiden/ \
  src/embeddings/ \
  src/eval/metrics.py \
  src/stream_simulator.py \
  src/run_hybrid_leiden.py \
  configs/ \
  requirements.txt \
  run_windowed_experiment.py \
  README.md \
  HYBRID_LEIDEN_README.md \
  WINDOWED_VERSION_README.md
```

### **Method 2: GitHub Repository** (Recommended)

```bash
# Initialize git repo
git init

# Create .gitignore
echo "results/
__pycache__/
*.pyc
.vscode/
.kiro/
*.csv
*.json
data/" > .gitignore

# Add files
git add src/ configs/ requirements.txt *.py *.md

# Commit
git commit -m "Initial commit: Hybrid Leiden + Node2Vec"

# Push to GitHub
git remote add origin https://github.com/yourusername/hybrid-leiden.git
git push -u origin main
```

### **Method 3: Google Drive / Dropbox**

1. Create folder structure
2. Copy essential files
3. Share folder link

---

## 🚫 What NOT to Share

### **Exclude These**:
```
❌ results/                    # Large result files
❌ data/                       # Dataset (share separately)
❌ __pycache__/                # Python cache
❌ .vscode/                    # IDE settings
❌ *.pyc                       # Compiled Python
❌ .git/                       # Git history (unless using GitHub)
❌ EXPERIMENT_STATUS.md        # Temporary files
❌ LIVE_PROGRESS.md            # Temporary files
❌ test_*.py                   # Test scripts
```

### **Optional (Large)**:
```
⚠️ data/streams/               # 50+ MB (share link instead)
⚠️ results/*.csv               # Can be large (share separately)
⚠️ .kiro/specs/                # Only if they want full specs
```

---

## 📧 Sharing Checklist

### **Before Sharing**:

- [ ] Remove personal information (paths, names)
- [ ] Test on clean environment
- [ ] Update README with clear instructions
- [ ] Include requirements.txt
- [ ] Add citation information
- [ ] Remove temporary files
- [ ] Check file sizes
- [ ] Test installation instructions

### **What to Tell Your Friend**:

1. **System requirements**:
   - Python 3.8+
   - 8GB RAM minimum
   - ~2 hours runtime for full dataset

2. **Installation**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Quick test**:
   ```bash
   python run_windowed_experiment.py
   ```

4. **Expected results**:
   - Modularity: 0.72-0.73
   - Beats SlidingLouvain (0.7234)

---

## 🎓 For Academic Sharing

### **Include**:
1. ✅ All source code
2. ✅ Configuration files
3. ✅ Documentation
4. ✅ Requirements/dependencies
5. ✅ Example usage
6. ✅ Citation information
7. ✅ License file (add MIT/Apache/etc.)

### **Optional**:
- Sample results
- Comparison data
- Visualization scripts
- Jupyter notebooks (if you create any)

### **Recommended Platforms**:
- **GitHub**: For code
- **Zenodo**: For archival + DOI
- **OSF**: For research materials
- **arXiv**: For paper preprint

---

## 📋 File List Template

Create `FILE_LIST.md` for your friend:

```markdown
# File Structure

## Core Implementation
- `src/hybrid_leiden/hybrid_refiner_windowed.py` - Main algorithm
- `src/hybrid_leiden/leiden_clusterer.py` - Leiden wrapper
- `src/hybrid_leiden/refinement_engine.py` - Refinement logic
- `src/hybrid_leiden/boundary_identifier.py` - Boundary detection
- `src/hybrid_leiden/temporal_smoother.py` - Temporal smoothing

## Configuration
- `configs/hybrid_leiden_windowed_config.yaml` - Main config

## Execution
- `run_windowed_experiment.py` - Run experiment

## Documentation
- `HYBRID_LEIDEN_README.md` - Full guide
- `WINDOWED_VERSION_README.md` - Windowed version guide
```

---

## ✅ Quick Sharing Command

### **Create Minimal Package**:

```bash
# PowerShell
Compress-Archive -Path `
  src/hybrid_leiden, `
  src/embeddings, `
  src/eval, `
  src/stream_simulator.py, `
  src/run_hybrid_leiden.py, `
  configs, `
  requirements.txt, `
  run_windowed_experiment.py, `
  HYBRID_LEIDEN_README.md, `
  WINDOWED_VERSION_README.md `
  -DestinationPath hybrid_leiden_model.zip
```

**Result**: `hybrid_leiden_model.zip` (~50 KB)

---

## 🎯 Recommended Approach

**For a friend who wants to use it**:
1. Share **Option 1** (Minimal Package)
2. Include `WINDOWED_VERSION_README.md`
3. Send via email/drive/GitHub

**For academic collaboration**:
1. Share **Option 2** (Complete Package)
2. Create GitHub repository
3. Add proper documentation
4. Include citation info

**For publication**:
1. Share **Option 3** (Results Package)
2. GitHub + Zenodo for DOI
3. Include all documentation
4. Add license file

---

## 📞 Support Information

Tell your friend to:
1. Read `WINDOWED_VERSION_README.md` first
2. Check `QUICK_START.md` for quick setup
3. Contact you if issues arise
4. Cite your work if they use it

---

**Bottom Line**: Share the `src/hybrid_leiden/` folder, config files, requirements.txt, and run script. That's the minimum needed to run the model! 🚀
