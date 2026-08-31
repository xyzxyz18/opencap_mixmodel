<p align="center">
  <img src="demos/graph_abstract_v3_SDU.png" alt="OpenCap Monocular graphical abstract" width="100%">
</p>

<p align="center">
<a href="https://utahmobl.github.io/OpenCap-monocular-project-page" target="_blank"><img src="https://img.shields.io/badge/Project_Page-View-9B72F0?logo=book&logoColor=white" alt="Project page"></a>
<a href="https://arxiv.org/abs/2603.24733" title="Paper">
  <img src="https://img.shields.io/badge/Paper-arXiv-b31b1b.svg?logo=arxiv&logoColor=white" alt="Paper">
</a>
<a href="https://www.opencap.ai" title="Get Started"><img src="https://img.shields.io/badge/Get_Started-Try_OpenCap-00adff?logo=rocket&logoColor=white" alt="Get Started"></a>
</p>

# OpenCap Monocular

**3D Human Kinematics and Dynamics From a Single Smartphone Video**

> This checkout is the isolated `Gait2354 + MoBL-ARMS` adaptation. It keeps
> WHAM, `OptimizeExtrinsics`, and `OptimizePose`, but sends the refined
> SMPL/SMPL-X state directly to the merged model. It does not retarget a Lai
> motion. Upstream baseline: `e2d0b146533c8387ebfb823faaec0356c6175644`.

OpenCap-Monocular estimates 3D human movement kinematics and musculoskeletal kinetics from a single smartphone video, combining pose estimation, camera optimization, and biomechanical modeling.

## Features

- Single-camera processing
- Selectable 3D pose estimation (GVHMR or WHAM + OpenCap refinement)
- Camera and pose optimization
- OpenSim integration
- Activity classification (walking, sit-to-stand, squats, …)

---

## Installation

### Bare-metal conda

Requires Ubuntu 20.04/22.04, Python 3.9, NVIDIA driver ≥ 520.

```bash
git clone --recursive https://github.com/YOUR_NAME/opencap-mixmodel.git
cd opencap-mixmodel
```

Replace `YOUR_NAME` with the owner of your fork/private repository. The
original upstream is retained in the acknowledgements and baseline notes.

See **[installation/INSTALL_SLIM.md](installation/INSTALL_SLIM.md)** for step-by-step instructions.

### AutoDL GPU web deployment

For a server-hosted workflow where a local browser uploads videos and downloads
results, use the deployment package in
**[deployment/autodl/README.md](deployment/autodl/README.md)**. It provides:

- isolated WHAM/OpenCap/OpenSim and GVHMR CUDA environments;
- environment and model checks;
- persistent data-disk paths for uploads and results;
- a token-protected web server on AutoDL port 6006;
- both AutoDL Custom Service and SSH-tunnel access instructions.

---

## Pipeline

1. Video preprocessing & rotation correction
2. WHAM 3D pose estimation
3. Camera extrinsics & pose optimization
4. Documented 18-marker SMPL/SMPL-X contract (metres, OpenSim axes)
5. Direct merged-model Scale and IK with configurable quality rejection
6. Optional 118-muscle OpenSim Static Optimization
7. Visualization (`mono.json` for [OpenCap Visualizer](https://visualizer.opencap.ai))

Both `hmr_backend="wham"` and `hmr_backend="gvhmr"` use the same
`scripts/trc_to_opensim.py` backend. The WHAM path marks its canonical pose
source as `OptimizePose`; raw WHAM OpenSim export is disabled by default.
Every successful solve writes `opensim_result.json` with explicit model,
marker-set, scale setup, scaled model, TRC, IK setup, IK motion, and quality
paths. See `utils/opensim/marker_mapping.json` for source indices, anatomical
meaning, parent bodies, offsets, and observability limitations.

The merged model and its Geometry were copied from the read-only local
reference `opencap/utils/opensim/Model/finalmodel/`; the marker/IK seeds came
from the corresponding local OpenCap adaptation, and the bundled Static
Optimization runner was adapted from
`rgb_muscle/scripts/run_finalmodel_pipeline.py`. Runtime code resolves all of
these assets from this repository only.

Run contract tests and the model audit with:

```bash
python -m unittest discover -s tests -v
python scripts/audit_fullbody_model.py --output model_audit.json
OPENCAP_RUN_OPENSIM_INTEGRATION=1 /path/to/opensim-python -m unittest tests.test_opensim_integration -v
```

Set `OPENCAP_OPENSIM_PYTHON` (or pass `--opensim-python`) to a Python
environment containing OpenSim for real Scale, IK, and Static Optimization.
SMPL/SMPL-X and WHAM weights remain subject to their upstream licenses.

The GRF used for supported squat/sit-to-stand dynamics is a model estimate,
not force-plate data. Static Optimization activation is an estimate, not EMG.
Monocular pose and the custom mapping add uncertainty; this adaptation does
not automatically inherit validation accuracy reported for OpenCap or Lai.
Expert/novice differences are descriptive and do not by themselves establish
movement quality.

## Outputs

- `mono.json` — OpenCap viewer
- `*.trc`, `*.mot` — OpenSim formats
- `*_scaled.osim` — Scaled model

## Acknowledgments

[WHAM](https://github.com/yohanshin/WHAM) · [ViTPose](https://github.com/ViTAE-Transformer/ViTPose) · [SLAHMR](https://github.com/vye16/slahmr) · [OpenCap](https://opencap.ai) · [OpenSim](https://opensim.stanford.edu) · [VideoLLaMA3](https://github.com/DAMO-NLP-SG/VideoLLaMA3)

## License

This project is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE) — **non-commercial use only**.

Commercial use requires a separate agreement. Contact the authors for inquiries.

### Third-Party Licenses

This project depends on third-party components with their own licenses. Some impose additional restrictions:

| Component | License | Commercial Use |
|---|---|---|
| [WHAM](https://github.com/yohanshin/WHAM) | MIT | Allowed |
| [ViTPose](https://github.com/ViTAE-Transformer/ViTPose) | Apache 2.0 | Allowed |
| [DPVO](https://github.com/princeton-vl/DPVO) | MIT | Allowed |
| [SMPL / SMPL-X body models](https://smpl.is.tue.mpg.de/) | Custom (MPI) | **Not allowed** |

The SMPL body models required by this pipeline are licensed by the Max Planck Institute for non-commercial scientific research only. Users must agree to the [SMPL license](https://smpl.is.tue.mpg.de/modellicense) before downloading the model files. For commercial SMPL licensing, contact ps-license@tue.mpg.de.
