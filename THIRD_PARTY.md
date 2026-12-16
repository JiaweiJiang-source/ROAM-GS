# Third-party software

The [MIT License](LICENSE) covers original ROAM-GS code. Third-party code, datasets and visualizations remain subject to their respective terms below.

| Component | Use in this project | Source and license |
| --- | --- | --- |
| Active-GS | Adapted mapping, planning, simulation and configuration sources in `native/ActiveGS` | [dmar-bonn/active-gs](https://github.com/dmar-bonn/active-gs), [MIT notice](licenses/Active-GS.txt) |
| PyTorch3D | Quaternion conversion helpers inherited via Active-GS in `utils/operations.py` | [Rotation conversions](https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/transforms/rotation_conversions.py), [BSD notice](licenses/PyTorch3D.txt) |
| pixelSplat | Camera projection, unprojection, sampling and ray helpers inherited via Active-GS in `utils/operations.py` | [Projection code](https://github.com/dcharatan/pixelsplat/blob/main/src/geometry/projection.py), [MIT notice](licenses/pixelSplat.txt) |
| Habitat-Sim | Headless RGB-D simulation and Bullet physics. The installer builds the pinned fork at `3023da6e8617a3b676b3e9f8845788631f8377d5` | [Pinned fork](https://github.com/liren-jin/habitat-sim/tree/3023da6e8617a3b676b3e9f8845788631f8377d5), [MIT notice](licenses/Habitat-Sim.txt) |
| Differential Gaussian rasterizer | CUDA rendering and differentiation. The installer builds `diff_gaussian_rasterization_2d` at `53be5e91b2d81081ae0829d5b5c16d47b98293fb` | [Pinned fork](https://github.com/liren-jin/diff-gaussian-rasterization_2d/tree/53be5e91b2d81081ae0829d5b5c16d47b98293fb), [Gaussian-Splatting License](licenses/Gaussian-Splatting.md) |

The Gaussian-Splatting License grants use for non-commercial research and evaluation and sets conditions for redistribution and derivative works. The rasterizer fork credits *High-quality Surface Reconstruction using Gaussian Surfels* and *3D Gaussian Splatting for Real-Time Radiance Fields*. Its source checkout also carries the GLM license. Habitat-Sim dependencies, including Corrade, Magnum, OpenEXR and Bullet, retain their own notices in that checkout. Python packages listed in `environment.yml` and the NVIDIA toolkit are distributed by their respective providers.

## Scene data and visualizations

The cover and scene previews show ROAM-GS reconstructions generated from HSSD and HM3D. Download scene assets from the dataset providers. The source package excludes meshes, textures and benchmark caches.

- [Habitat Synthetic Scenes Dataset (HSSD)](https://huggingface.co/datasets/hssd/hssd-hab) is provided under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The previews show rendered reconstructions with camera paths added.
- [Habitat-Matterport 3D Research Dataset (HM3D)](https://github.com/matterport/habitat-matterport-3dresearch) is subject to the [Matterport academic use agreement](https://matterport.com/legal/matterport-end-user-license-agreement-academic-use-model-data). Retain the agreement or its link when distributing material derived from the dataset.
- [Replica](https://github.com/facebookresearch/Replica-Dataset) is available under the [Replica Dataset License](https://github.com/facebookresearch/Replica-Dataset/blob/main/LICENSE).
