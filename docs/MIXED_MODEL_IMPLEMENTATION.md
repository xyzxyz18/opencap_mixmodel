# Mixed-model implementation record

## Reproducible baseline

- OpenCap Monocular: `e2d0b146533c8387ebfb823faaec0356c6175644`
- DPVO: `58338357611e7cf3563ed90f82168da7f8741d24`
- Pangolin: `93712f0666003f392ac8414bc2c0a009081e91c1`
- pybind11: `787d2c88cafa4d07fb38c9519c485a86323cfcf4`
- vcpkg: `e809a42f87565e803b2178a0c11263f462d1800a`
- ViTPose: `d5216452796c90c6bc29f5c5ec0bdba94366768a`

The merged `.osim` and Geometry were copied from the read-only local source
`/Users/xyz/Documents/code/jirou/opencap/utils/opensim/Model/finalmodel/`.
The 18-marker MarkerSet and IK task seed came from the corresponding paths in
that local OpenCap adaptation. The Static Optimization runner was adapted from
`/Users/xyz/Documents/code/jirou/rgb_muscle/scripts/run_finalmodel_pipeline.py`.
No runtime code imports or resolves files from either source project.

## Data and artifact contracts

The canonical WHAM flow is:

`WHAM -> OptimizeExtrinsics -> OptimizePose -> refined SMPL/SMPL-X -> 18-marker TRC -> merged-model Scale -> merged-model IK -> quality gate -> 118-muscle Static Optimization`.

The GVHMR adapter produces the same 18-marker order and calls the same
`scripts/trc_to_opensim.py`. Marker source indices, axes, parent bodies,
offsets, anatomical meaning, use, and observability limits are recorded in
`utils/opensim/marker_mapping.json`.

The 14 joint-centre markers are sampled from native SMPL/SMPL-X body joints;
OpenPose-regressed or hip-widened keypoints are not accepted by this contract.
The four foot markers are native SMPL-X surface vertices. `MidHip` and
`SmallToe` are retained as compatibility names: they mean the pelvis/root
joint and fifth-metatarsal surface respectively, not an OpenPose hip midpoint
or a toe-tip point.

Each successful OpenSim solve writes `opensim_result.json` with schema
`opencap.opensim-artifacts.v1`. Consumers use its explicit paths; cached Lai
models and MOT files are rejected. The mean marker-RMS threshold defaults to
0.05 m and peak-marker threshold to 0.10 m. Both are CLI-configurable and are
recorded in `ik_quality`, together with coordinate ranges, model limits, and
violations.

## Scaling

WHAM creates a beta-specific neutral Scale TRC. GVHMR chooses the least-moving
available frame as its static Scale TRC. Dynamic and static files use the same
marker definition. Paired femur, tibia, humerus, forearm, and foot marker
distances produce left/right ratios; the mean enforces symmetry. A side ratio
difference over 0.12 or any ratio outside 0.65--1.45 is rejected. Bodies that
cannot be independently observed use `height / 1.75`. The final mass is forced
to the input mass and inertia is adjusted with mass. ScaleSet and JSON summary
files are emitted beside the scaled model.

## Validation status

Run:

```bash
python -m unittest discover -s tests -v
python scripts/audit_fullbody_model.py --output model_audit.json
OPENCAP_RUN_OPENSIM_INTEGRATION=1 /path/to/opensim-python -m unittest tests.test_opensim_integration -v
```

The XML audit validates 35 bodies, 35 joints, 63 coordinates, 26 constraints,
118 muscles, all referenced Geometry, marker parents, mapping indices, Scale
pairs, IK tasks, and the 44 functional web groups. The available
`/opt/anaconda3/envs/opensim` environment also passed `initSystem` and a real
synthetic 10-frame Scale -> IK -> Static Optimization smoke test: final mass
was 70 kg within floating-point tolerance, IK mean/peak marker errors were
zero, no coordinate limits were violated, and the activation output contained
118 muscles and 10 rows. A licensed WHAM/SMPL real-video run still requires
authorized model weights and a representative video. This synthetic test is
not reported as a real-video end-to-end validation.

GRF is model-estimated, not measured. Static Optimization activation is not
EMG. Monocular expert/novice differences do not automatically indicate better
or worse movement, and this custom model does not inherit published validation
accuracy from another model.
