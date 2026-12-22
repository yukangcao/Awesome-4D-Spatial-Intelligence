# Awesome-4D-Spatial-Intelligence

[![Paper](http://img.shields.io/badge/Paper-arxiv.2507.21045-B31B1B.svg)](https://arxiv.org/abs/2507.21045)

This repository collects summaries of over 500 recent studies on methods for reconstructing 4D spatial intelligence, and will be continuously updated.

If you have suggestions for new resources, improvements to methodologies, or corrections for broken links, please don't hesitate to open an [issue](https://github.com/yukangcao/Awesome-4D-Spatial-Intelligence/issues) or submit a [pull request](https://github.com/yukangcao/Awesome-4D-Spatial-Intelligence/pulls). Contributions of all kinds are welcome and greatly appreciated.

### Table of Contents

- [Level1 -- Low-level 3D cues](#level-1----low-level-3d-cues)
  - [Depth Estimation](#depth-estimation)
  - [Camera pose estimation](#camera-pose-estimation)
  - [3D tracking](#3d-tracking)
  - [Unifying depth and camera pose estimation](#unifying-depth-and-camera-pose-estimation)
  - [Unifying depth, camera pose, and 3D tracking](#unifying-depth-camera-pose-and-3d-tracking)

- [Level2 -- 3D scene components](#level-2----3d-scene-components)
  - [Small-scale 3D object/scene reconstruction](#small-scale-3d-objectscene-reconstruction)
  - [Large-scale 3D scene reconstruction](#large-scale-3d-scene-reconstruction)

- [Level3 -- 4D dynamic scenes](#level-3----4d-dynamic-scenes)
  - [General 4D scene reconstruction](#general-4d-scene-reconstruction)
  - [Human-centric dynamic modeling](#human-centric-dynamic-modeling---smpl)
    - [SMPL-based human mesh recovery and tracking](#human-centric-dynamic-modeling---smpl)
    - [Egocentric motion tracking](#human-centric-dynamic-modeling---egocentric)
    - [Appearance-rich dynamic human modeling](#human-centric-dynamic-modeling---appearance-rich)
    
- [Level 4 -- Interaction among scene components](#level-4----interaction-among-scene-components)
  - [SMPL-based human-centric interaction](#smpl-based-human-centric-interaction---hoi)
    - [Human-Object-Interaction (HOI)](#smpl-based-human-centric-interaction---hoi)
    - [Human-Scene-Interaction (HSI)](#smpl-based-human-centric-interaction---hsi)
    - [Human-Human-Interaction (HHI)](#smpl-based-human-centric-interaction---hhi)
  - [Appearance-rich human-centric interaction](#appearance-rich-human-centric-interaction)
  - [Egocentric human-centric interaction](#egocentric-human-centric-interaction)
  
- [Level 5 -- Incorporation of physical laws and constraints](#level-5----incorporation-of-physical-laws-and-constraints)
  - [Dynamic 4D human simulation with physics](#dynamic-4d-human-simulation-with-physics)
  - [3D scene reconstruction with physical plausibility](#3d-scene-reconstruction-with-physical-plausibility)

## Level 1 -- Low-level 3D cues
### Depth Estimation

| Year | Venue | Acronym | Paper | Project | GitHub |
|------|-------|---------|-------|---------|-------------|
| 2018 | CVPR       | GeoNet  | [GeoNet: Unsupervised learning of dense depth, optical flow and camera pose](https://openaccess.thecvf.com/content_cvpr_2018/papers/Yin_GeoNet_Unsupervised_Learning_CVPR_2018_paper.pdf) | – | [GitHub](https://github.com/yzcjtr/GeoNet) |
| 2019 | NeurIPS    | SC-SfMLearner | [Unsupervised scale-consistent depth and ego-motion learning from monocular video](https://proceedings.neurips.cc/paper_files/paper/2019/file/6364d3f0f495b6ab9dcf8d3b5c6e0b01-Paper.pdf) | – | [GitHub](https://github.com/JiawangBian/SC-SfMLearner-Release) |
| 2019 | ICCV       | –       | [Depth from videos in the wild: Unsupervised monocular depth learning from unknown cameras](https://openaccess.thecvf.com/content_ICCV_2019/papers/Gordon_Depth_From_Videos_in_the_Wild_Unsupervised_Monocular_Depth_Learning_ICCV_2019_paper.pdf) | – | [GitHub](https://github.com/bolianchen/pytorch_depth_from_videos_in_the_wild) |
| 2019 | ICCV       | –       | [Exploiting temporal consistency for real-time video depth estimation](https://openaccess.thecvf.com/content_ICCV_2019/papers/Zhang_Exploiting_Temporal_Consistency_for_Real-Time_Video_Depth_Estimation_ICCV_2019_paper.pdf) | – | [GitHub](https://github.com/hkzhang-git/ST-CLSTM) |
| 2019 | IEEE T‑ITS | FlowGRU | [Temporally consistent depth prediction with flow‑guided memory units](https://ieeexplore.ieee.org/document/8848860) | [Project](https://cvlab.yonsei.ac.kr/projects/FlowGRU/) | [GitHub](https://github.com/cvlab-yonsei/FlowGRU) |
| 2019 | ICCV | GLNet | [Self-supervised learning with geometric constraints in monocular video: Connecting flow, depth, and camera](https://openaccess.thecvf.com/content_ICCV_2019/papers/Chen_Self-Supervised_Learning_With_Geometric_Constraints_in_Monocular_Video_Connecting_Flow_ICCV_2019_paper.pdf) | | |
| 2020 | ICLR | DeepV2D | [DeepV2D: Video to Depth with Differentiable Structure from Motion](https://arxiv.org/abs/1812.04605) |  | [GitHub](https://github.com/princeton-vl/DeepV2D) |
| 2020 | SIGGRAPH |  | [Consistent Video Depth Estimation](https://arxiv.org/abs/2004.15021) | [Project](https://roxanneluo.github.io/Consistent-Video-Depth-Estimation/) | [GitHub](https://github.com/facebookresearch/consistent_depth) |
| 2020 | IEEE RA‑L  | –       | [Don’t forget the past: Recurrent depth estimation from monocular video](https://arxiv.org/pdf/2001.02613) | [Project](https://www.trace.ethz.ch/publications/2020/rec_depth_estimation/index.html) | – |
| 2020 | IROS       | FDNet   | [Video depth estimation by fusing flow‑to‑depth proposals](https://ieeexplore.ieee.org/document/9341191) | [Project](https://jiaxinxie97.github.io/Jiaxin-Xie/FDNet/FDNet) | [GitHub](https://github.com/jiaxinxie97/Video-depth-estimation) |
| 2021 | CVPR       | ESTDepth | [Multi‑view depth estimation using epipolar spatio‑temporal networks](https://openaccess.thecvf.com/content/CVPR2021/papers/Long_Multi-View_Depth_Estimation_Using_Epipolar_Spatio-Temporal_Networks_CVPR_2021_paper.pdf) | [Project](https://www.xxlong.site/ESTDepth/) | [GitHub](https://github.com/xxlong0/ESTDepth) |
| 2021 | CVPR       | ManyDepth | [The temporal opportunist: Self‑supervised multi‑frame monocular depth](https://arxiv.org/abs/2104.14540) | – | [GitHub](https://github.com/nianticlabs/manydepth) |
| 2021 | ECCV       | SimpleRecon | [Simplerecon: 3D reconstruction without 3D convolutions](https://arxiv.org/abs/2208.14743) | [Project](https://nianticlabs.github.io/simplerecon/) | [GitHub](https://github.com/nianticlabs/simplerecon) |
| 2021 | TOG |  | [Consistent depth of moving objects in video](https://dl.acm.org/doi/pdf/10.1145/3450626.3459871) | [Project](https://dynamic-video-depth.github.io/) | [GitHub](https://github.com/google/dynamic-video-depth) |
| 2022 | ACMMM | FMNet | [Less is More: Skip Connections in Video Depth Estimation](https://arxiv.org/pdf/2208.00380) |  | [GitHub](https://github.com/RaymondWang987/FMNet) |
| 2022 | CVPR       | DepthFormer | [Multi‑frame self‑supervised depth with transformers](https://openaccess.thecvf.com/content/CVPR2022/papers/Guizilini_Multi-Frame_Self-Supervised_Depth_With_Transformers_CVPR_2022_paper.pdf) | [Project](https://sites.google.com/tri.global/depthformer) | – |
| 2022 | 3DV        | MonoViT | [Monovit: Self‑supervised monocular depth estimation with a vision transformer](https://arxiv.org/abs/2208.03543) | – | [GitHub](https://github.com/zxcqlf/MonoViT) |
| 2023 | WACV | CODD | [Temporally consistent online depth estimation in dynamic scenes](https://arxiv.org/pdf/2111.09337) | [Project](https://mli0603.github.io/codd/) | [GitHub](https://github.com/facebookresearch/CODD) |
| 2023 | ICCV | MAMo | [Mamo: Leveraging memory and attention for monocular video depth estimation](https://arxiv.org/pdf/2307.14336) | | |
| 2023 | ICCV | NVDS | [Neural Video Depth Stabilizer](https://openaccess.thecvf.com/content/ICCV2023/papers/Wang_Neural_Video_Depth_Stabilizer_ICCV_2023_paper.pdf) | [Project](https://raymondwang987.github.io/NVDS/) | [GitHub](https://github.com/RaymondWang987/NVDS) |
| 2024 | T-PAMI | NVDS+ | [NVDS+: Towards Efficient and Versatile Neural Stabilizer for Video Depth Estimation](https://arxiv.org/pdf/2307.08695) | [Project](https://raymondwang987.github.io/NVDS/) | [GitHub](https://github.com/RaymondWang987/NVDS) |
| 2024 | ECCV       | FutureDepth | [FutureDepth: Learning to predict the future improves video depth estimation](https://arxiv.org/pdf/2403.12953) | – | – |
| 2025 | ICLR  | DepthAnyVideo | [Depth Any Video with Scalable Synthetic Data](https://arxiv.org/abs/2410.10815) | [Project](https://depthanyvideo.github.io/)  | [GitHub](https://github.com/Nightmare-n/DepthAnyVideo) |
| 2025 | CVPR | DepthCrafter | [DepthCrafter: Generating Consistent Long Depth Sequences for Open-world Videos](https://arxiv.org/abs/2409.02095) | [Project](https://depthcrafter.github.io/) | [GitHub](https://github.com/Tencent/DepthCrafter) |
| 2025 | CVPR | ChronoDepth | [Learning Temporally Consistent Video Depth from Video Diffusion Priors](https://arxiv.org/abs/2406.01493) | [Project](https://xdimlab.github.io/ChronoDepth/) | [GitHub](https://github.com/jiahao-shao1/ChronoDepth) |
| 2025 | CVPR | Video Depth Anything | [Video Depth Anything: Consistent Depth Estimation for Super-Long Videos](https://arxiv.org/abs/2501.12375) | [Project](https://videodepthanything.github.io/)  | [GitHub](https://github.com/DepthAnything/Video-Depth-Anything) |
| 2025 |  | StereoAdapter | [StereoAdapter: Adapting Stereo Depth Estimation to Underwater Scenes](https://arxiv.org/abs/2509.16415) | [Project](https://aigeeksgroup.github.io/StereoAdapter/)  | [GitHub](https://github.com/AIGeeksGroup/StereoAdapter) |
| 2025 |  | MDA | [Modeling Depth Ambiguity: A Mixture-Density Representation for Flying-Point-Free Depth Estimation](https://arxiv.org/abs/2606.02552) | [Project](https://biansy000.github.io/mda-site/#)  | [GitHub](https://github.com/biansy000/MDA) |


### Camera pose estimation

| Year | Venue | Acronym | Paper | Project | GitHub |
|------|-------|---------|-------|---------|-------------|
| 2014 | ECCV | LSD-SLAM | [LSD-SLAM: Large-scale direct monocular SLAM](https://jakobengel.github.io/pdf/engel14eccv.pdf) | [Project](https://cvg.cit.tum.de/research/vslam/lsdslam?redirect=1) | [GitHub](https://github.com/tum-vision/lsd_slam) |
| 2015 | TRO | ORB-SLAM | [ORB-SLAM: A Versatile and Accurate Monocular SLAM System](https://arxiv.org/abs/1502.00956) | [Project](https://webdiis.unizar.es/~raulmur/orbslam/) | [GitHub](https://github.com/raulmur/ORB_SLAM) |
| 2017 | T-PAMI | DSO | [Direct Sparse Odometry](https://arxiv.org/abs/1607.02565) | [Project](https://cvg.cit.tum.de/research/vslam/dso?redirect=1) | [GitHub](https://github.com/JakobEngel/dso) |
| 2017 | TRO | ORB-SLAM2 | [ORB-SLAM2: An open-source SLAM system for monocular, stereo, and RGB-D cameras](https://arxiv.org/abs/1610.06475) | | [GitHub](https://github.com/raulmur/ORB_SLAM2) |
| 2017 | ICRA | DeepVO | [DeepVO: Towards End-to-End Visual Odometry with Deep Recurrent Convolutional Neural Networks](https://arxiv.org/abs/1709.08429) | [Project](https://senwang.gitlab.io/DeepVO/) | |
| 2020 | CVPR | D3VO | [D3VO: Deep Depth, Deep Pose and Deep Uncertainty for Monocular Visual Odometry](https://arxiv.org/abs/2003.01060) | | [GitHub](https://github.com/as821/D3VO) |
| 2021 | CoRL | TartanVO | [TartanVO: A Generalizable Learning-based VO](https://arxiv.org/abs/2011.00359) | | [GitHub](https://github.com/castacks/tartanvo) |
| 2021 | TITS | DDSO | [Deep Direct Visual Odometry](https://arxiv.org/abs/1912.05101) | | |
| 2021 | T-RO | LF-SLAM | [Line Flow Based Simultaneous Localization and Mapping](https://ieeexplore.ieee.org/abstract/document/9393474) | | |
| 2022 | ICRA | EDPLVO | [EDPLVO: Efficient Direct Point-Line Visual Odometry](https://www.cs.cmu.edu/~kaess/pub/Zhou22icra.pdf) | | |
| 2022 | ECCV | ParticleSfM | [ParticleSfM: Exploiting Dense Point Trajectories for Localizing Moving Cameras in the Wild](https://arxiv.org/abs/2207.09137) | [Project](http://b1ueber2y.me/projects/ParticleSfM/) | [GitHub](https://github.com/bytedance/particle-sfm) |
| 2023 | ICCV | XVO | [XVO: Generalized Visual Odometry via Cross-Modal Self-Training](https://arxiv.org/abs/2309.16772) | [Project](https://genxvo.github.io/) | [GitHub](https://github.com/h2xlab/XVO) |
| 2023 | ICRA | DytanVO | [DytanVO: Joint Refinement of Visual Odometry and Motion Segmentation in Dynamic Environments](https://arxiv.org/abs/2209.08430) | | [GitHub](https://github.com/castacks/DytanVO) |
| 2023 | IROS | StereoVO | [Stereo VO with Point and Line Matching using Attention GNN](https://arxiv.org/abs/2308.01125) | | |
| 2023 | ICRA | Structure PLP-SLAM | [Structure PLP-SLAM: Efficient Sparse Mapping using Point, Line and Plane](https://arxiv.org/abs/2207.06058) | | [GitHub](https://github.com/PeterFWS/Structure-PLP-SLAM) |
| 2024 | CVPR | LEAP-VO | [LEAP-VO: Long-term Effective Any Point Tracking for Visual Odometry](https://arxiv.org/abs/2401.01887) | [Project](https://wrchen530.github.io/projects/leapvo/) | [GitHub](https://github.com/wrchen530/leapvo) |
| 2024 | CVPR | VGGSfM | [VGGSfM: Visual Geometry Grounded Deep Structure From Motion](https://arxiv.org/pdf/2312.04563.pdf) | [Project](https://vggsfm.github.io/) | [GitHub](https://github.com/facebookresearch/vggsfm) |
| 2024 | ECCV | DPV-SLAM | [Deep Patch Visual SLAM](https://arxiv.org/abs/2408.01654) | | [GitHub](https://github.com/princeton-vl/DPVO) |
| 2024 | ECCV | RLVO | [Reinforcement Learning Meets Visual Odometry](https://arxiv.org/abs/2407.15626) | | [GitHub](https://github.com/uzh-rpg/rl_vo) |
| 2024 | RA-L | | [Efficient Camera Exposure Control for VO via Deep RL](https://arxiv.org/abs/2408.17005) | | [GitHub](https://github.com/ShuyangUni/drl_exposure_ctrl) |
| 2024 | T-ASE | UL-SLAM | [UL-SLAM: A Universal Monocular Line-Based SLAM via Unifying Structural and Non-Structural Constraints](https://ieeexplore.ieee.org/document/10488029) | | [GitHub](https://github.com/jhch1995/UL-SLAM-Mono) |
| 2023 | NeurIPS | DPVO | [Deep Patch Visual Odometry](https://arxiv.org/abs/2208.04726) | | [GitHub](https://github.com/princeton-vl/DPVO) |
| 2025 | CVPR | AnyCam | [AnyCam: Learning to Recover Camera Poses and Intrinsics from Casual Videos](https://arxiv.org/abs/2503.23282) | [Project](https://fwmb.github.io/anycam/) | [GitHub](https://github.com/Brummi/anycam) |
| 2025 | CVPR | DynPose | [Dynamic Camera Poses and Where to Find Them](https://arxiv.org/abs/2504.17788) | [Project](https://research.nvidia.com/labs/dir/dynpose-100k/) | |
| 2025 | T-RO | AirSLAM | [AirSLAM: An Efficient and Illumination-Robust Point-Line SLAM System](https://arxiv.org/abs/2408.03520) | [Project](https://xukuanhit.github.io/airslam/) | [GitHub](https://github.com/sair-lab/AirSLAM) |
| 2025 | arXiv | Puffin | [Thinking with Camera: A Unified Multimodal Model for Camera-Centric Understanding and Generation](https://arxiv.org/abs/2510.08673) | [Project](https://kangliao929.github.io/projects/puffin/) | [GitHub](https://github.com/KangLiao929/Puffin) |
| 2026 | CVPR | EgoXtreme | [EgoXtreme: A Dataset for Robust Object Pose Estimation in Egocentric Views under Extreme Conditions](https://arxiv.org/abs/2603.25135) | [Project](https://taegyoun88.github.io/EgoXtreme/) | [GitHub](https://github.com/taegyoun88/EgoXtreme) |
| 2026 | CVPR | LA-Pose | [LA-Pose: Latent Action Pretraining Meets Pose Estimation](https://arxiv.org/abs/2604.27448) | [Project](https://la-pose.github.io/) |  |
| 2026 |  | PoseFM | [PoseFM: Relative Camera Pose Estimation Through Flow Matching](https://arxiv.org/abs/2604.22350) |  |  |

---

### 3D tracking

| Year | Venue | Acronym | Paper | Project | GitHub |
|------|-------|---------|-------|---------|-------------|
| 2023 | ICCV | OmniMotion | [Tracking Everything Everywhere All at Once](https://arxiv.org/abs/2306.05422) | [Project](https://omnimotion.github.io/) | [GitHub](https://github.com/qianqianwang68/omnimotion) |
| 2024 | ECCV | OmniTrackFast | [Track Everything Everywhere Fast and Robustly](https://arxiv.org/abs/2403.17931) | [Project](https://timsong412.github.io/FastOmniTrack/) | [GitHub](https://github.com/TimSong412/OmniTrackFast) |
| 2024 | CVPR | SpatialTracker | [SpatialTracker: Tracking Any 2D Pixels in 3D Space](https://arxiv.org/abs/2404.04319) | [Project](https://henry123-boy.github.io/SpaTracker/) | [GitHub](https://github.com/henry123-boy/SpaTracker) |
| 2025 |  WACV | EgoPoints | [EgoPoints: Advancing Point Tracking for Egocentric Videos](https://arxiv.org/abs/2412.04592) | [Project](https://ahmaddarkhalil.github.io/EgoPoints/) | [GitHub](https://github.com/AhmadDarKhalil/EgoPoints) |
| 2025 |  T-PAMI | SceneTracker | [SceneTracker: Long-term Scene Flow Estimation Network](https://arxiv.org/abs/2403.19924) | | [GitHub](https://github.com/wwsource/SceneTracker) |
| 2025 | ICLR | DELTA | [DELTA: Dense Efficient Long-range 3D Tracking for any video](https://arxiv.org/abs/2410.24211) | [Project](https://snap-research.github.io/DELTA/) | [GitHub](https://github.com/snap-research/) |
| 2025 | CVPR | Seurat | [Seurat: From Moving Points to Depth](https://arxiv.org/abs/2504.14687) | [Project](https://seurat-cvpr.github.io/) | [GitHub](https://github.com/cvlab-kaist/seurat) |
| 2025 | arXiv | TAPIP3D | [TAPIP3D: Tracking Any Point in Persistent 3D Geometry](https://arxiv.org/abs/2504.14717) | [Project](https://tapip3d.github.io/) | [GitHub](https://github.com/zbw001/TAPIP3D) |
| 2025 |  | SyncTrack4D | [SyncTrack4D: Cross-Video Motion Alignment and Video Synchronization for Multi-Video 4D Gaussian Splatting](https://arxiv.org/abs/2512.04315) |  |  |
| 2025 | NeurIPS | TrackingWorld | [TrackingWorld: World-centric Monocular 3D Tracking of Almost All Pixels](https://arxiv.org/abs/2512.08358) | [Project](https://igl-hkust.github.io/TrackingWorld.github.io/) | [GitHub](https://github.com/IGL-HKUST/TrackingWorld) |
| 2025 | | HybridSplat | [HybridSplat: Fast Reflection-baked Gaussian Tracing using Hybrid Splatting](https://arxiv.org/abs/2512.08334) | [Project](https://aetheryne.github.io/HybridSplat/) | |
| 2025 | | MatchAnything | [MatchAnything: Universal Cross-Modality Image Matching with Large-Scale Pre-Training](https://arxiv.org/abs/2501.07556) | [Project](https://zju3dv.github.io/MatchAnything/) | [GitHub](https://github.com/zju3dv/MatchAnything)|
| 2026 | | SSMB | [SSMB: Self-Supervised Local Feature Detection under Motion Blur](https://arxiv.org/abs/2608.27181) |  | |


---

### Unifying depth and camera pose estimation

| Year | Venue | Acronym | Paper | Project | GitHub |
|------|-------|---------|-------|---------|-------------|
| 2021 | CVPR  | Robust-CVD | [Robust consistent video depth estimation](https://arxiv.org/abs/2012.05901) | [Project](https://robust-cvd.github.io/) | [GitHub](https://github.com/facebookresearch/robust_cvd) |
| 2022 | ECCV  | CasualSAM | [Structure and motion from casual videos](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136930020.pdf) |         |             |
| 2025 | CVPR    | MegaSam | [Megasam: Accurate, fast, and robust structure and motion from casual dynamic videos](https://arxiv.org/abs/2412.04463) | [Project](https://mega-sam.github.io/) | [GitHub](https://github.com/mega-sam/mega-sam) |
| 2025 | 3DV    |  Spann3R | [3D reconstruction with spatial memory](https://arxiv.org/abs/2408.16061) | [Project](https://hengyiwang.github.io/projects/spanner) | [GitHub](https://github.com/HengyiWang/spann3r) |
| 2025 | ICLR    | MonST3R | [MonST3R: A Simple Approach for Estimating Geometry in the Presence of Motion](https://arxiv.org/abs/2410.03825) | [Project](https://monst3r-project.github.io/) | [GitHub](https://github.com/Junyi42/monst3r) |
| 2025 | CVPR    | Align3R | [Align3R: Aligned Monocular Depth Estimation for Dynamic Videos](https://arxiv.org/abs/2412.03079) | [Project](https://igl-hkust.github.io/Align3R.github.io/) | [GitHub](https://github.com/jiah-cloud/Align3R) |
| 2025 | CVPR    | CUT3R | [Continuous 3D Perception Model with Persistent State](https://arxiv.org/abs/2501.12387) | [Project](https://cut3r.github.io/) | [GitHub](https://github.com/CUT3R/CUT3R) |
| 2025 | ICCV    | Easi3R  | [Easi3R: Estimating Disentangled Motion from DUSt3R Without Training](https://arxiv.org/abs/2503.24391) | [Project](https://easi3r.github.io/) | [GitHub](https://github.com/Inception3D/Easi3R) |
| 2025 | ICCV    | Geometrycrafter | [Geometrycrafter: Consistent geometry estimation for open-world videos with diffusion priors](https://arxiv.org/abs/2504.01016) | [Project](https://geometrycrafter.github.io/) | [GitHub](https://github.com/TencentARC/GeometryCrafter) |
| 2025 | ICCV     | Aether  | [Aether: Geometric-aware unified world modeling](https://arxiv.org/abs/2503.18945) | [Project](https://aether-world.github.io/) | [GitHub](https://github.com/OpenRobotLab/Aether) |
| 2025 | ICCV    | Geo4D   | [Geo4d: Leveraging video generators for geometric 4D scene reconstruction](https://arxiv.org/abs/2504.07961) | [Project](https://geo4d.github.io/) | [GitHub](https://github.com/jzr99/Geo4D) |
| 2025 | arXiv    | UniGeo  | [UniGeo: Taming Video Diffusion for Unified Consistent Geometry Estimation](https://arxiv.org/abs/2505.24521) | [Project](https://sunyangtian.github.io/UniGeo-web/) | [GitHub](https://github.com/SunYangtian/UniGeo) |
| 2025 | arXiv    | Point3R  | [Point3R: Streaming 3D Reconstruction with Explicit Spatial Pointer Memory](https://arxiv.org/abs/2507.02863) | [Project](https://ykiwu.github.io/Point3R/) | [GitHub](https://github.com/YkiWu/Point3R) |
| 2025 | arXiv    | StreamVGGT  | [Streaming 4D Visual Geometry Transformer](https://arxiv.org/abs/2507.11539) | [Project](https://wzzheng.net/StreamVGGT/) | [GitHub](https://github.com/wzzheng/StreamVGGT) |
| 2025 | arXiv    | π$`^3`$  | [π$`^3`$: Scalable Permutation-Equivariant Visual Geometry Learning](https://arxiv.org/abs/2507.13347) | [Project](https://yyfz.github.io/pi3/) | [GitHub](https://github.com/yyfz/Pi3) |
| 2025 | arXiv    | STream3R  | [STream3R: Scalable Sequential 3D Reconstruction with Causal Transformer](https://arxiv.org/abs/2508.10893) | [Project](https://nirvanalan.github.io/projects/stream3r/) | [GitHub](https://github.com/NIRVANALAN/STream3R) |
| 2025 | arXiv    | ViPE  | [ViPE: Video Pose Engine for 3D Geometric Perception](https://research.nvidia.com/labs/toronto-ai/vipe/assets/paper.pdf) | [Project](https://research.nvidia.com/labs/toronto-ai/vipe/) | [GitHub](https://github.com/nv-tlabs/vipe) |
| 2025 | arXiv    | TUN3D  | [TUN3D: Towards Real-World Scene Understanding from Unposed Images](https://arxiv.org/abs/2509.21388) | | [GitHub](https://github.com/col14m/tun3d) |
| 2025 | arXiv    | MASt3R-Fusion  | [MASt3R-Fusion: Integrating Feed-Forward Visual Model with IMU, GNSS for High-Functionality SLAM](https://arxiv.org/abs/2509.20757) | | [GitHub](https://github.com/GREAT-WHU/MASt3R-Fusion) |
| 2025 |    | Lyra  | [Lyra: Generative 3D Scene Reconstruction via Video Diffusion Model Self-Distillation](https://arxiv.org/abs/2509.19296) | [Project](https://research.nvidia.com/labs/toronto-ai/lyra/) | [GitHub](https://github.com/nv-tlabs/lyra) |
| 2025 |    | WinT3R  | [WinT3R: Window-Based Streaming Reconstruction with Camera Token Pool](https://arxiv.org/abs/2509.05296) | [Project](https://lizizun.github.io/WinT3R.github.io/) | [GitHub](https://github.com/LiZizun/WinT3R) |
| 2025 |    | Dental3R  | [Dental3R: Geometry-Aware Pairing for Intraoral 3D Reconstruction from Sparse-View Photographs](https://arxiv.org/abs/2511.14315) |  |  |
| 2025 |    | OmniVGGT  | [OmniVGGT: Omni-Modality Driven Visual Geometry Grounded Transformer](https://arxiv.org/abs/2511.10560) | [Project](https://livioni.github.io/OmniVGGT-official/) | [GitHub](https://github.com/Livioni/OmniVGGT-official) |
| 2025 | ICLR   | Depth Anything 3  | [Depth Anything 3: Recovering the Visual Space from Any Views](https://arxiv.org/abs/2511.10647) | [Project](https://depth-anything-3.github.io/) | [GitHub](https://github.com/ByteDance-Seed/depth-anything-3) |
| 2025 |    | LiteVGGT | [LiteVGGT: Boosting Vanilla VGGT via Geometry-aware Cached Token Merging](https://arxiv.org/abs/2512.04939) | [Project](https://garlicba.github.io/LiteVGGT/) | [GitHub](https://github.com/GarlicBa/LiteVGGT-repo) |
| 2025 |    | MUT3R | [MUT3R: Motion-aware Updating Transformer for Dynamic 3D Reconstruction](https://arxiv.org/abs/2512.03939) |  |  |
| 2025 |    | AVGGT | [AVGGT: Rethinking Global Attention for Accelerating VGGT](https://arxiv.org/abs/2512.02541) |  |  |
| 2026 |    | VGGRPO | [VGGRPO: Towards World-Consistent Video Generation with 4D Latent Reward](https://arxiv.org/abs/2603.26599) | [Project](https://zhaochongan.github.io/projects/VGGRPO/) |  |
| 2026 |    | VGGT-X | [VGGT-X: When VGGT Meets Dense Novel View Synthesis](https://arxiv.org/abs/2509.25191) | [Project](https://dekuliutesla.github.io/vggt-x.github.io/) | [GitHub](https://github.com/Linketic/VGGT-X) |
| 2026 |    | Diff3R | [Diff3R: Feed-forward 3D Gaussian Splatting with Uncertainty-aware Differentiable Optimization](https://arxiv.org/abs/2604.01030) | [Project](https://liu115.github.io/diff3r) |  |
| 2026 |  CVPR  | PAGaS | [PAGaS: Pixel-Aligned 1DoF Gaussian Splatting for Depth Refinement](https://arxiv.org/abs/2604.22129) | [Project](https://davidrecasens.github.io/pagas/) | [GitHub](https://github.com/UZ-SLAMLab/pagas) |
| 2026 |  CVPR  | QVGGT | [QVGGT: Post-Training Quantized Visual Geometry Grounded Transformer](https://arxiv.org/abs/2605.31124) | [Project](https://ddsacu.github.io/QVGGT/) | [GitHub](https://github.com/DDsacu/QVGGT) |
| 2026 |  ECCV  | BLASt3R | [BLASt3R: Bundle Adjustment of Any Image Set with Multi-View Matching and Monocular Priors](https://arxiv.org/abs/2609.05210) | [Project](https://europe.naverlabs.com/research/publications/blast3r-bundle-adjustment-of-any-image-set-with-multi-view-matching-and-monocular-priors/) | [GitHub](https://github.com/naver/blast3r) |
| 2026 | arXiv | Ψ-0.6 | [Ψ-0.6: Adaptive Streams of Thought in a Unified Vision-Language World Model](https://arxiv.org/abs/2610.32177) | [Project](https://neuroailab.github.io/psi-website/blog/psi-0-6.html) | [GitHub](https://github.com/neuroailab/psi-0.6) |



### Unifying depth, camera pose, and 3D tracking

| Year | Venue | Acronym | Paper | Project | GitHub |
|------|-------|---------|-------|---------|-------------|
| 2024 | NeurIPS   | TracksTo4D | [Fast Encoder-Based 3D from Casual Videos via Point Track Processing](https://arxiv.org/abs/2404.07097)     | [Project](https://tracks-to-4d.github.io/) | [GitHub](https://github.com/NVlabs/tracks-to-4d) |
| 2025 | CVPR      | Uni4D       | [Uni4D: Unifying Visual Foundation Models for 4D Modeling from a Single Video](https://arxiv.org/abs/2503.21761)  | [Project](https://davidyao99.github.io/uni4d/) | [GitHub](https://github.com/Davidyao99/uni4d/tree/main) |
| 2025 | arXiv     | BA-Track | [Back on Track: Bundle Adjustment for Dynamic Scene Reconstruction](https://arxiv.org/abs/2504.14516)           | [Project](https://wrchen530.github.io/projects/batrack/) | |  
| 2025 | arXiv     | TrackingWorld | [TrackingWorld: World-centric Monocular 3D Tracking of Almost All Pixels](https://github.com/IGL-HKUST/TrackingWorld)           | [Project](https://github.com/IGL-HKUST/TrackingWorld) | [GitHub](https://github.com/IGL-HKUST/TrackingWorld) | 
| 2025 | CVPR     | Stereo4D    | [Stereo4D: Learning How Things Move in 3D from Internet Stereo Videos](https://arxiv.org/abs/2412.09621)       | [Project](https://stereo4d.github.io/) | [GitHub](https://github.com/Stereo4d/stereo4d-code) | 
| 2025 | arXiv     | DPM | [Dynamic Point Maps: A Versatile Representation for Dynamic 3D Reconstruction](https://arxiv.org/abs/2503.16318) | [Project](https://www.robots.ox.ac.uk/~vgg/research/dynamic-point-maps/) | |
| 2025 | ICCV     | St4RTrack   | [St4RTrack: Simultaneous 4D Reconstruction and Tracking in the World](https://arxiv.org/abs/2504.13152)         | [Project](https://st4rtrack.github.io/) | |
| 2025 | arXiv     | POMATO      | [POMATO: Marrying Pointmap Matching with Temporal Motion for Dynamic 3D Reconstruction](https://arxiv.org/abs/2504.05692) | | [GitHub](https://github.com/wyddmw/POMATO) |
| 2025 | arXiv     | D$`^2`$USt3R    | [D$`^2`$USt3R: Enhancing 3D Reconstruction with 4D Pointmaps for Dynamic Scenes](https://arxiv.org/abs/2504.06264)    | [Project](https://cvlab-kaist.github.io/DDUSt3R/) | |
| 2025 | CVPR      | VGGT        | [VGGT: Visual Geometry Grounded Transformer](https://arxiv.org/abs/2503.11651)  | [Project](https://vgg-t.github.io/) | [GitHub](https://github.com/facebookresearch/vggt) |
| 2025 | CVPR      | Zero-MSF | [Zero-Shot Monocular Scene Flow Estimation in the Wild](https://arxiv.org/abs/2501.10357)                        | [Project](https://research.nvidia.com/labs/lpr/zero_msf//) | [GitHub](https://github.com/SunYangtian/UniGeo) |
| 2025 | ICCV | SpatialTrackerV2 | [SpatialTrackerV2: 3D Point Tracking Made Easy](https://arxiv.org/abs/2507.12462) | [Project](https://spatialtracker.github.io/) | [GitHub](https://github.com/henry123-boy/SpaTrackerV2) |
| 2025 | ICCV | MVTracker | [Multi-View 3D Point Tracking](https://arxiv.org/abs/2508.21060) | [Project](https://ethz-vlg.github.io/mvtracker/) | [GitHub](https://github.com/ethz-vlg/mvtracker) |
| 2025 | ICLR | Trace Anything | [Trace Anything: Representing Any Video in 4D via Trajectory Fields](https://arxiv.org/abs/2510.13802) | [Project](https://trace-anything.github.io/) | [GitHub](https://github.com/ByteDance-Seed/TraceAnything) |
| 2025 | WACV | PointSt3R | [PointSt3R: Point Tracking through 3D Grounded Correspondence](https://www.arxiv.org/abs/2510.26443) | [Project](https://rhodriguerrier.github.io/PointSt3R/) | [GitHub](https://github.com/rhodriguerrier/PointSt3R) |
| 2025 | arXiv | Dens3R | [Dens3R: A Foundation Model for 3D Geometry Prediction](https://arxiv.org/abs/2507.16290v1) | [Project](https://g-1nonly.github.io/Dens3R/) | [GitHub](https://github.com/G-1nOnly/Dens3R?tab=readme-ov-file) |
| 2025 | arXiv | FlashVGGT | [FlashVGGT: Efficient and Scalable Visual Geometry Transformers with Compressed Descriptor Attention](https://arxiv.org/abs/2512.01540) | [Project](https://wzpscott.github.io/flashvggt_page/) | [GitHub](https://github.com/wzpscott/flashvggt) |
| 2025 | NeurIPS  | Fin3R | [Fin3R: Fine-tuning Feed-forward 3D Reconstruction Models via Monocular Knowledge Distillation](https://arxiv.org/abs/2511.22429) | [Project](https://visual-ai.github.io/fin3r/) | [GitHub](https://github.com/Visual-AI/Fin3R) |
| 2025 | arXiv | HTTM | [HTTM: Head-wise Temporal Token Merging for Faster VGGT](https://arxiv.org/abs/2511.21317) | |  |
| 2025 | arXiv  | AMB3R | [AMB3R: Accurate Feed-forward Metric-scale 3D Reconstruction with Backend](https://arxiv.org/abs/2511.20343) | [Project](https://hengyiwang.github.io/projects/amber) | [GitHub](https://github.com/HengyiWang/amb3r) |
| 2025 |  arXiv | Selfi | [Selfi: Self Improving Reconstruction Engine via 3D Geometric Feature Alignment](https://arxiv.org/abs/2512.08930) | [Project](https://denghilbert.github.io/selfi/) |  |
| 2025 | arXiv  | UniPR-3D | [UniPR-3D: Towards Universal Visual Place Recognition with Visual Geometry Grounded Transformer](https://arxiv.org/abs/2512.21078) |  | [GitHub](https://github.com/dtc111111/UniPR-3D) |
| 2025 |  arXiv | Any4D | [Any4D: Unified Feed-Forward Metric 4D Reconstruction](https://arxiv.org/abs/2512.10935) | [Project](https://any-4d.github.io/) | [GitHub](https://github.com/Any-4D/Any4D) |
| 2025 |  arXiv | D4RT | [Efficiently Reconstructing Dynamic Scenes One D4RT at a Time](https://arxiv.org/abs/2512.08924) | [Project](https://d4rt-paper.github.io/) | 
| 2025 | arXiv  | DePT3R | [DePT3R: Joint Dense Point Tracking and 3D Reconstruction of Dynamic Scenes in a Single Forward Pass](https://arxiv.org/abs/2512.13122) | 
| 2026 |  arXiv | V-DPM | [V-DPM: 4D Video Reconstruction with Dynamic Point Maps](https://arxiv.org/abs/2601.09499) | [Project](https://www.robots.ox.ac.uk/~vgg/research/vdpm/) | [GitHub](https://github.com/eldar/vdpm) |
| 2026 | arXiv  | 4RC | [4RC: 4D Reconstruction via Conditional Querying Anytime and Anywhere](https://arxiv.org/abs/2602.10094) | [Project](https://yihangluo.com/projects/4RC/) | 
| 2026 | CVPR  | MotionCrafter | [MotionCrafter: Dense Geometry and Motion Reconstruction with a 4D VAE](https://arxiv.org/abs/2602.08961) | [Project](https://ruijiezhu94.github.io/MotionCrafter_Page/) | [GitHub](https://github.com/TencentARC/MotionCrafter) |
| 2026 | arXiv  | Track4World | [Track4World: Feedforward World-centric Dense 3D Tracking of All Pixels](https://arxiv.org/abs/2603.02573) | [Project](https://jiah-cloud.github.io/Track4World.github.io/) | [GitHub](https://github.com/TencentARC/Track4World) |
| 2026 | CVPR  | VGGT-Det | [VGGT-Det: Mining VGGT Internal Priors for Sensor-Geometry-Free Multi-View Indoor 3D Object Detection](https://arxiv.org/abs/2603.00912) |  | [GitHub](https://github.com/yangcaoai/VGGT-Det-CVPR2026) |
| 2026 | ICLR  | Real-3DQA | [Do 3D Large Language Models Really Understand 3D Spatial Relationships?](https://arxiv.org/abs/2603.23523) | [Project](https://real-3dqa.github.io/) | [GitHub](https://github.com/xianzhengma/Real-3DQA) |
| 2026 | CVPR  | Speed3R | [Speed3R: Sparse Feed-forward 3D Reconstruction Models](https://arxiv.org/abs/2603.08055) | [Project](https://visual-ai.github.io/speed3r/) | [GitHub](https://github.com/Visual-AI/speed3r) |
| 2026 |  | HiSfM | [HiSfM: Disambiguating Structure-from-Motion via Scaffold-Anchored Hierarchical Reconstruction](https://arxiv.org/abs/2609.04718) |  | [GitHub](https://github.com/3dv-casia/HiSfM) |

## Level 2 -- 3D scene components

### Small-scale 3D object/scene reconstruction

| Year | Venue | Acronym | Paper | Project | GitHub |
|------|-------|---------|-------|---------|-------------|
| 2006 | Photogrammetric Computer Vision |  | [Bundle Adjustment Rules](https://www.isprs.org/proceedings/xxxvi/part3/singlepapers/O_24.pdf)     | |  |
| 2010 | ECCV |  | [Bundle adjustment in the large](https://homes.cs.washington.edu/~sagarwal/bal.pdf)     | [Project](https://grail.cs.washington.edu/projects/bal/) |  |
| 2016 | CVPR | COLMAP | [Structure-from-motion Revisited](https://openaccess.thecvf.com/content_cvpr_2016/papers/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.pdf)     |  |  [GitHub](https://github.com/colmap/colmap) |
| 2016 | ECCV |  | [Pixelwise View Selection for Unstructured Multi-View Stereo](https://demuc.de/papers/schoenberger2016mvs.pdf)     |  |  [GitHub](https://github.com/mitjap/pwmvs) |
| 2019 | ECCV | MVSNet | [MVSNet: Depth Inference for Unstructured Multi-view Stereo](https://arxiv.org/abs/1804.02505)     |  |  [GitHub](https://github.com/YoYo000/MVSNet) |
| 2020 | BMVC |  | [Visibility-aware Multi-view Stereo Network](https://arxiv.org/abs/2008.07928)     |  |  [GitHub](https://github.com/jzhangbs/Vis-MVSNet) |
| 2020 | CVPR |  | [Cost Volume Pyramid Based Depth Inference for Multi-View Stereo](https://arxiv.org/abs/1912.08329)     |  |  [GitHub](https://github.com/JiayuYANG/CVP-MVSNet) |
| 2020 | CVPR |  | [Cascade Cost Volume for High-Resolution Multi-View Stereo and Stereo Matching](https://arxiv.org/abs/1912.06378)     |  |  [GitHub](https://github.com/alibaba/cascade-stereo) |
| 2021 | ICCV | | [Pixel-Perfect Structure-from-Motion with Featuremetric Refinement](https://arxiv.org/abs/2108.08291)     |  |  [GitHub](https://github.com/cvg/pixel-perfect-sfm) |
| 2021 | NeurIPS | NeuS | [NeuS: Learning Neural Implicit Surfaces by Volume Rendering for Multi-view Reconstruction](https://arxiv.org/abs/2106.10689)     | [Project](https://lingjie0206.github.io/papers/NeuS/) |  [GitHub](https://github.com/Totoro97/NeuS?tab=readme-ov-file) |
| 2021 | NeurIPS | VolSDF | [Volume Rendering of Neural Implicit Surfaces](https://arxiv.org/abs/2106.12052)     | [Project](https://lioryariv.github.io/volsdf/) |  [GitHub](https://github.com/lioryariv/volsdf) |
| 2021 | CVPR | PatchMatchNet | [PatchmatchNet: Learned Multi-View Patchmatch Stereo](https://arxiv.org/abs/2108.08291)     |  |  [GitHub](https://github.com/FangjinhuaWang/PatchmatchNet) |
| 2022 | ECCV | SparseNeuS | [SparseNeuS: Fast Generalizable Neural Surface Reconstruction from Sparse Views](https://arxiv.org/abs/2206.05737)     | [Project](https://www.xxlong.site/SparseNeuS/) |  [GitHub](https://github.com/xxlong0/SparseNeuS) |
| 2023 | ICCV | C2F2NeUS | [C2F2NeUS: Cascade Cost Frustum Fusion for High Fidelity and Generalizable Neural Surface Reconstruction](https://arxiv.org/abs/2306.10003)     | | |
| 2023 | NeurIPS | GenS | [GenS: Generalizable Neural Surface Reconstruction from Multi-View Images](https://arxiv.org/abs/2406.02495)     | |  [GitHub](https://github.com/prstrive/GenS) |
| 2023 | CVPR | NeAT | [NeAT: Learning Neural Implicit Surfaces with Arbitrary Topologies from Multi-view Images](https://arxiv.org/abs/2303.12012)     | [Project](https://xmeng525.github.io/xiaoxumeng.github.io/projects/cvpr23_neat) |  [GitHub](https://github.com/xmeng525/NeAT) |
| 2023 | CVPR | Neuralangelo | [Neuralangelo: High-Fidelity Neural Surface Reconstruction](https://arxiv.org/abs/2306.03092)     | [Project](https://research.nvidia.com/labs/dir/neuralangelo/) |  [GitHub](https://github.com/NVlabs/neuralangelo) |
| 2024 | Siggraph | 2DGS | [2D Gaussian Splatting for Geometrically Accurate Radiance Fields](https://arxiv.org/abs/2403.17888)     | [Project](https://surfsplatting.github.io/) |  [GitHub](https://github.com/hbb1/2d-gaussian-splatting) |
| 2024 | TVCG | PGSR | [PGSR: Planar-based Gaussian Splatting for Efficient and High-Fidelity Surface Reconstruction](https://arxiv.org/abs/2406.06521)     | [Project](https://zju3dv.github.io/pgsr/) |  [GitHub](https://github.com/zju3dv/PGSR) |
| 2025 |  | SolidGS | [SolidGS: Consolidating Gaussian Surfel Splatting for Sparse-View Surface Reconstruction](https://arxiv.org/abs/2412.15400)     | [Project](https://mickshen7558.github.io/projects/SolidGS/) | |
| 2024 | CVPR | UFORecon | [UFORecon: Generalizable Sparse-View Surface Reconstruction from Arbitrary and UnFavOrable Sets](https://arxiv.org/abs/2403.05086)     | [Project](https://youngju-na.github.io/uforecon.github.io/) |  [GitHub](https://github.com/Youngju-Na/UFORecon/) |
| 2024 | CVPR | SuGaR | [SuGaR: Surface-Aligned Gaussian Splatting for Efficient 3D Mesh Reconstruction and High-Quality Mesh Rendering](https://arxiv.org/abs/2311.12775)     | [Project](https://anttwo.github.io/sugar/) |  [GitHub](https://github.com/Anttwo/SuGaR) |
| 2024 | ECCV | SuRF | [Surface-Centric Modeling for High-Fidelity Generalizable Neural Surface Reconstruction](https://arxiv.org/abs/2409.03634)     | |  [GitHub](https://github.com/prstrive/SuRF) |
| 2024 | ECCV | LaRa | [LaRa: Efficient Large-Baseline Radiance Fields](https://arxiv.org/abs/2407.04699)     | [Project](https://apchenstu.github.io/LaRa/) |  [GitHub](https://github.com/autonomousvision/LaRa) |
| 2024 | ECCV | SceneScript | [SceneScript: Reconstructing Scenes With An Autoregressive Structured Language Model](https://arxiv.org/abs/2403.13064)     | [Project](https://www.projectaria.com/scenescript/) |  [GitHub](https://github.com/facebookresearch/scenescript) |
| 2024 | ECCV | EgoLifter | [EgoLifter: Open-world 3D Segmentation for Egocentric Perception](https://arxiv.org/abs/2403.18118)     | [Project](https://egolifter.github.io/) |  [GitHub](https://github.com/facebookresearch/egolifter) |
| 2025 | TMM | Tri2Plane | [Tri2Plane: Advancing Neural Implicit Surface Reconstruction for Indoor Scenes](https://ieeexplore.ieee.org/document/10982030)     |  |  |
| 2025 | CVPR | GaussianUDF | [GaussianUDF: Inferring Unsigned Distance Functions through 3D Gaussian Splatting](https://arxiv.org/abs/2503.19458)     | [Project](https://lisj575.github.io/GaussianUDF/) | [GitHub](https://github.com/lisj575/GaussianUDF) |
| 2025 |  | SOF | [SOF: Sorted Opacity Fields for Fast Unbounded Surface Reconstruction](https://www.arxiv.org/abs/2506.19139)     |  | |
| 2025 |  | RNb-NeuS2 | [RNb-NeuS2: Multi-View Surface Reconstruction Using Normal and Reflectance Cues](https://robinbruneau.github.io/publications/rnb_neus2.html)     | | [GitHub](https://github.com/RobinBruneau/RNb-NeuS2) |
| 2025 |  | QuickSplat | [QuickSplat: Fast 3D Surface Reconstruction via Learned Gaussian Initialization](https://arxiv.org/abs/2505.05591)     | [Project](https://liu115.github.io/quicksplat) | |
| 2025 | CVPR | | [Geometry Field Splatting with Gaussian Surfels](https://arxiv.org/abs/2411.17067)     | | |
| 2025 | NeurIPS | ReTR | [ReTR: Modeling Rendering Via Transformer for Generalizable Neural Surface Reconstruction](https://arxiv.org/abs/2305.18832)     | [Project](https://yixunliang.github.io/ReTR/) | [GitHub](https://github.com/YixunLiang/ReTR) |
| 2025 |  | | [3D Gaussian Flats: Hybrid 2D/3D Photometric Scene Reconstruction](https://arxiv.org/abs/2509.16423)     |  |  |
| 2025 |  | VolSplat | [VolSplat: Rethinking Feed-Forward 3D Gaussian Splatting with Voxel-Aligned Prediction](https://arxiv.org/abs/2509.19297)     | [Project](https://lhmd.top/volsplat/) | [GitHub](https://github.com/ziplab/VolSplat) |
| 2025 | NeurIPS | HyRF | [HyRF: Hybrid Radiance Fields for Memory-efficient and High-quality Novel View Synthesis](https://arxiv.org/abs/2509.17083)     | [Project](https://wzpscott.github.io/hyrf/) | [GitHub](https://github.com/wzpscott/hybrid-radiance-fields) |
| 2025 | NeurIPS | GeoSVR | [GeoSVR: Taming Sparse Voxels for Geometrically Accurate Surface Reconstruction](https://arxiv.org/abs/2509.18090)     | [Project](https://fictionarry.github.io/GeoSVR-project/) | [GitHub](https://github.com/Fictionarry/GeoSVR) |
| 2025 |  | Distilled-3DGS | [Distilled-3DGS:Distilled 3D Gaussian Splatting](https://arxiv.org/abs/2508.14037)     | [Project](https://arxiv.org/abs/2508.14037) | [GitHub](https://github.com/lt-xiang/Distilled-3DGS) |
| 2025 |  | UP2You | [UP2You: Fast Reconstruction of Yourself from Unconstrained Photo Collections](https://arxiv.org/abs/2509.24817)     | [Project](https://zcai0612.github.io/UP2You/) | [GitHub](https://github.com/zcai0612/UP2You) |
| 2025 | NeurIPS | HoloScene | [HoloScene: Simulation-Ready Interactive 3D Worlds from a Single Video](https://arxiv.org/abs/2510.05560)     | [Project](https://xiahongchi.github.io/HoloScene/) | [GitHub](https://github.com/xiahongchi/HoloScene) |
| 2025 |  | OMG4 | [Optimized Minimal 4D Gaussian Splatting](https://arxiv.org/abs/2510.03857)     | [Project](https://minshirley.github.io/OMG4/) | [GitHub](https://github.com/MinShirley/OMG4) |
| 2025 |  | Triangle Splatting+ | [Triangle Splatting+: Differentiable Rendering with Opaque Triangles](https://arxiv.org/abs/2509.25122)     | [Project](https://trianglesplatting2.github.io/trianglesplatting2/) | [GitHub](https://github.com/trianglesplatting2/triangle-splatting2) |
| 2025 |  | VGGT-X | [VGGT-X: When VGGT Meets Dense Novel View Synthesis](https://arxiv.org/abs/2509.25191)     | [Project](https://dekuliutesla.github.io/vggt-x.github.io/) | [GitHub](https://github.com/Linketic/VGGT-X) |
| 2025 | NeurIPS | NExF | [Learning Neural Exposure Fields for View Synthesis](https://arxiv.org/abs/2510.08279)     | [Project](https://m-niemeyer.github.io/nexf/index.html) | |
| 2025 |  | IGGT | [IGGT: Instance-Grounded Geometry Transformer for Semantic 3D Reconstruction](https://arxiv.org/abs/2510.22706)     | | [GitHub](https://github.com/lifuguan/IGGT_official?tab=readme-ov-file) |
| 2025 |  |  | [Geometry Meets Vision: Revisiting Pretrained Semantics in Distilled Fields](https://arxiv.org/abs/2510.03104)     | [Project](https://spine-geo.github.io/) | [GitHub](https://github.com/irom-princeton/spine) |
| 2025 | TMLR | SCas4D | [SCas4D: Structural Cascaded Optimization for Boosting Persistent 4D Novel View Synthesis](https://arxiv.org/abs/2510.06694)     | [Project](https://github-tree-0.github.io/SCas4D-project-page/) |  |
| 2025 | NeurIPS | MaterialRefGS | [MaterialRefGS: Reflective Gaussian Splatting with Multi-view Consistent Material Inference](https://arxiv.org/abs/2510.11387)     | [Project](https://wen-yuan-zhang.github.io/MaterialRefGS) | |
| 2025 | ICCV | Liberated-GS | [Liberated-GS: 3D Gaussian Splatting Independent from SfM Point Clouds](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Pan_Liberated-GS_3D_Gaussian_ICCV_2025_supplemental.pdf)     |  |  |
| 2025 | | InstantSfM | [InstantSfM: Fully Sparse and Parallel Structure-from-Motion](https://arxiv.org/abs/2510.13310)     | [Project](https://cre185.github.io/InstantSfM/) | [GitHub](https://github.com/cre185/InstantSfM) |
| 2025 | | SaLon3R | [SaLon3R: Structure-aware Long-term Generalizable 3D Reconstruction from Unposed Images](https://arxiv.org/abs/2510.15072)     | [Project](https://wrld.github.io/SaLon3R/) | [GitHub](https://github.com/wrld/SaLon3R) |
| 2025 | | 2DGS-R | [2DGS-R: Revisiting the Normal Consistency Regularization in 2D Gaussian Splatting](https://www.arxiv.org/abs/2510.16837)     |  |  |
| 2025 | | ReAct-GS | [Re-Activating Frozen Primitives for 3D Gaussian Splatting](https://arxiv.org/abs/2510.19653)     | [Project](https://react-gs.github.io/) | [GitHub](https://github.com/react-gs/ReAct-GS) |
| 2025 | | EV3DGS | [Extreme Views: 3DGS Filter for Novel View Synthesis from Out-of-Distribution Camera Poses](https://arxiv.org/abs/2510.20027)     | [Project](https://damian-bowness.github.io/EV3DGS/) | |
| 2025 | NeurIPS | PLANA3R | [PLANA3R: Zero-shot Metric Planar 3D Reconstruction via Feed-Forward Planar Splatting](https://arxiv.org/abs/2510.18714)     | [Project](https://lck666666.github.io/plana3r/) | [GitHub](https://github.com/lck666666/plana3r) |
| 2025 | NeurIPS | PlanarGS | [PlanarGS: High-Fidelity Indoor 3D Gaussian Splatting Guided by Vision-Language Planar Priors](https://arxiv.org/abs/2510.23930)     | [Project](https://planargs.github.io/) | [GitHub](https://github.com/SJTU-ViSYS-team/PlanarGS) |
| 2025 |  | ZeroGS | [ZeroGS: Training 3D Gaussian Splatting from Unposed Images](https://arxiv.org/pdf/2411.15779)     | [Project](https://aibluefisher.github.io/ZeroGS/) | [GitHub](https://github.com/AIBluefisher/DeepGfM?tab=readme-ov-file) |
| 2025 |  |  | [Optimizing 3D Gaussian Splattering for Mobile GPUs](https://arxiv.org/abs/2511.16298)     | |  |
| 2025 | AAAI | | [Gaussian Blending: Rethinking Alpha Blending in 3D Gaussian Splatting](https://arxiv.org/abs/2511.15102)     | [Project](https://1207koo.github.io/html/gaussianblending/) | [GitHub](https://github.com/1207koo/gaussian_blending) |
| 2025 |  | | [Reconstructing 3D Scenes in Native High Dynamic Range](https://arxiv.org/abs/2511.12895)     |  | |
| 2025 | 3DV | ConeGS | [ConeGS: Error-Guided Densification Using Pixel Cones for Improved Reconstruction with Fewer Primitives](https://arxiv.org/abs/2511.06810)     | [Project](https://baranowskibrt.github.io/conegs/) | [GitHub](https://github.com/baranowskibrt/conegs) |
| 2025 |  | YoNoSplat | [YoNoSplat: You Only Need One Model for Feedforward 3D Gaussian Splatting](https://arxiv.org/abs/2511.07321)     | [Project](https://botaoye.github.io/yonosplat/) |  |
| 2025 |  | | [Improving Multi-View Reconstruction via Texture-Guided Gaussian-Mesh Joint Optimization](https://arxiv.org/abs/2511.03950)     |  |  |
| 2025 | NeurIPS | IBGS | [IBGS: Image-Based Gaussian Splatting](https://arxiv.org/abs/2511.14357)     |  |  |
| 2025 | | CuriGS | [CuriGS: Curriculum-Guided Gaussian Splatting for Sparse View Synthesis](https://arxiv.org/abs/2511.16030)     | [Project](https://zijian1026.github.io/CuriGS/)  |  |
| 2025 | Eurographics | OUGS | [OUGS: Active View Selection via Object-aware Uncertainty Estimation in 3DGS](https://arxiv.org/abs/2511.09397)     |   |  |
| 2025 | | JOGS | [JOGS: Joint Optimization of Pose Estimation and 3D Gaussian Splatting](https://arxiv.org/abs/2510.26117)     |   |  |
| 2025 | NeurIPS | AtlasGS | [AtlasGS: Atlanta-world Guided Surface Reconstruction with Implicit Structured Gaussians](https://arxiv.org/abs/2510.25129)     | [Project](https://zju3dv.github.io/AtlasGS/)  | [GitHub](https://github.com/xyzhang77/AtlasGS) |
| 2025 |  | ItG-GS | [Initialize to Generalize: A Stronger Initialization Pipeline for Sparse-View 3DGS](https://arxiv.org/abs/2510.17479)     |  | [GitHub](https://github.com/zss171999645/ItG-GS) |
| 2025 |  | MuSASplat | [MuSASplat: Efficient Sparse-View 3D Gaussian Splats via Lightweight Multi-Scale Adaptation](https://arxiv.org/abs/2512.07165)     |  |  |
| 2025 | ICCV | RobustSplat | [RobustSplat: Decoupling Densification and Dynamics for Transient-Free 3DGS](https://arxiv.org/abs/2506.02751)     | [Project](https://fcyycf.github.io/RobustSplat/) | [GitHub](https://github.com/fcyycf/RobustSplat) |
| 2025 |  | RobustSplat++ | [RobustSplat: Decoupling Densification and Dynamics for Transient-Free 3DGS](https://arxiv.org/abs/2512.04815)     |  |  |
| 2025 |  | UTrice | [UTrice: Unifying Primitives in Differentiable Ray Tracing and Rasterization via Triangles for Particle-Based 3D Scenes](https://arxiv.org/abs/2512.04421)     |  |  |
| 2025 |  |  | [Radiance Meshes for Volumetric Reconstruction](https://arxiv.org/abs/2512.04076)     | [Project](https://half-potato.gitlab.io/rm/) | [GitHub](https://github.com/half-potato/radiance_meshes) |
| 2025 |  | EGGS | [EGGS: Exchangeable 2D/3D Gaussian Splatting for Geometry-Appearance Balanced Novel View Synthesis](https://arxiv.org/abs/2512.02932)     | [Project](https://fobow.github.io/eggs.github.io/) | [GitHub](https://github.com/Fobow/EGGS) |
| 2025 | NeurIPS | SV2CGS | [Novel View Synthesis from A Few Glimpses via Test-Time Natural Video Completion](https://arxiv.org/abs/2511.17932)     | [Project](https://decayale.github.io/project/SV2CGS/) |  |
| 2025 | Siggraph Asia | DeMapGS | [DeMapGS: Simultaneous Mesh Deformation and Surface Attribute Mapping via Gaussian Splatting](https://arxiv.org/abs/2512.10572)     | [Project](https://shuyizhou495.github.io/DeMapGS-project-page/) |  |
| 2025 | | GaMO | [GaMO: Geometry-aware Multi-view Diffusion Outpainting for Sparse-View 3D Reconstruction](https://arxiv.org/abs/2512.25073)     | [Project](https://yichuanh.github.io/GaMO/) | [GitHub](https://github.com/yichuanH/GaMO_official) |
| 2025 | | EcoSplat | [EcoSplat: Efficiency-controllable Feed-forward 3D Gaussian Splatting from Multi-view Images](https://arxiv.org/abs/2512.18692)     | [Project](https://kaist-viclab.github.io/ecosplat-site/) | [GitHub](https://github.com/KAIST-VICLab/EcoSplat) |
| 2025 | | MVInverse | [MVInverse: Feed-forward Multi-view Inverse Rendering in Seconds](https://arxiv.org/abs/2512.21003)     | [Project](https://maddog241.github.io/mvinverse-page/) | [GitHub](https://github.com/Maddog241/mvinverse) |
| 2026 | | GSM-GS | [GSM-GS: Geometry-Constrained Single and Multi-view Gaussian Splatting for Surface Reconstruction](https://arxiv.org/abs/2602.12796)     | [Project](https://aislab-sustech.github.io/GSM-GS/) | [GitHub](https://github.com/AISLAB-sustech/GSM-GS) |
| 2026 | | 4RC | [4RC: 4D Reconstruction via Conditional Querying Anytime and Anywhere](https://arxiv.org/abs/2602.10094)     | [Project](https://yihangluo.com/projects/4RC/) | [GitHub](https://github.com/Luo-Yihang/4RC) |
| 2026 | | Faster-GS | [Faster-GS: Analyzing and Improving Gaussian Splatting Optimization](https://arxiv.org/abs/2602.09999)     | [Project](https://fhahlbohm.github.io/faster-gaussian-splatting/) | [GitHub](https://github.com/nerficg-project/faster-gaussian-splatting) |
| 2026 | | Wid3R | [Wid3R: Wide Field-of-View 3D Reconstruction via Camera Model Conditioning](https://arxiv.org/abs/2602.05321)     |  |  |
| 2026 | | S-MUSt3R | [S-MUSt3R: Sliding Multi-view 3D Reconstruction](https://arxiv.org/abs/2602.04517)     |  |  |
| 2026 | | Pi-GS | [Pi-GS: Sparse-View Gaussian Splatting with Dense π^3 Initialization](https://arxiv.org/abs/2602.03327)     |  |  |
| 2026 | | 3DGS^2-TR | [3DGS^2-TR: Scalable Second-Order Trust-Region Method for 3D Gaussian Splatting](https://arxiv.org/abs/2602.00395)     |  |  |
| 2026 | ICLR | SurfSplat | [SurfSplat: Conquering Feedforward 2D Gaussian Splatting with Surface Continuity Priors](https://arxiv.org/abs/2602.02000)     | [Project](https://hebing-sjtu.github.io/SurfSplat-website/)  | [GitHub](https://github.com/hebing-sjtu/SurfSplat) |
| 2026 |  | TTSA3R | [TTSA3R: Training-Free Temporal-Spatial Adaptive Persistent State for Streaming 3D Reconstruction](https://arxiv.org/abs/2601.22615)     |   | [GitHub](https://github.com/anonus2357/ttsa3r) |
| 2026 |  | GVGS | [GVGS: Gaussian Visibility-Aware Multi-View Geometry for Accurate Surface Reconstruction](https://arxiv.org/abs/2601.20331)     |   | [GitHub](https://github.com/GVGScode/GVGS) |
| 2026 | 3DV | FreeFix | [FreeFix: Boosting 3D Gaussian Splatting via Fine-Tuning-Free Diffusion Models](https://arxiv.org/abs/2601.20857)     | [Project](https://xdimlab.github.io/freefix/)  | [GitHub](https://github.com/hyzhou404/FreeFix) |
| 2026 |  |  | [Geometry-Grounded Gaussian Splatting](https://arxiv.org/abs/2601.17835)     | [Project](https://baowenz.github.io/geometry_grounded_gaussian_splatting/)  | [GitHub](https://github.com/HKUST-SAIL/Geometry-Grounded-Gaussian-Splatting/tree/main) |
| 2026 |  | AnyView | [AnyView: Synthesizing Any Novel View in Dynamic Scenes](https://arxiv.org/abs/2601.16982)     | [Project](https://tri-ml.github.io/AnyView/)  |  |
| 2026 | ICLR | MEGS^2 | [MEGS2: Memory-Efficient Gaussian Splatting via Spherical Gaussians and Unified Pruning](https://arxiv.org/abs/2509.07021)     | [Project](https://megs-2.github.io/)  | [GitHub](https://github.com/IGL-HKUST/MEGS-2) |
| 2026 |  | Fast-SAM3D | [Fast-SAM3D: 3Dfy Anything in Images but Faster](https://www.arxiv.org/abs/2602.05293)     |  | [GitHub](https://github.com/wlfeng0509/Fast-SAM3D) |
| 2026 |  | GaussianPOP | [GaussianPOP: Principled Simplification Framework for Compact 3D Gaussian Splatting via Error Quantification](https://arxiv.org/abs/2602.06830)     |  |  |
| 2026 |  | MeMix | [MeMix: Writing Less, Remembering More for Streaming 3D Reconstruction](https://arxiv.org/abs/2603.15330)     | [Project](https://dongjiacheng06.github.io/MeMix/) | [GitHub](https://github.com/dongjiacheng06/MeMix) |
| 2026 | CVPR | GGPT | [GGPT: Geometry-Grounded Point Transformer](https://arxiv.org/abs/2603.11174)     | [Project](https://chenyutongthu.github.io/research/ggpt/) | [GitHub](https://github.com/ChenYutongTHU/GGPT) |
| 2026 | CVPR | RetimeGS | [RetimeGS: Continuous-Time Reconstruction of 4D Gaussian Splatting](https://arxiv.org/abs/2603.13783)     | [Project](https://william-wang2.github.io/RetimeGS/) |  |
| 2026 |  | GaussianGPT | [GaussianGPT: Towards Autoregressive 3D Gaussian Scene Generation](https://arxiv.org/abs/2603.26661)     | [Project](https://nicolasvonluetzow.github.io/GaussianGPT/) |  |
| 2026 |  | Fus3D | [Fus3D: Decoding Consolidated 3D Geometry from Feed-forward Geometry Transformer Latents](https://arxiv.org/abs/2603.25827)     | [Project](https://lorafib.github.io/fus3d/) | [GitHub](https://github.com/lorafib/fus3d) |
| 2026 |  | LightHarmony3D | [LightHarmony3D: Harmonizing Illumination and Shadows for Object Insertion in 3D Gaussian Splatting](https://arxiv.org/abs/2603.29209)     |  |  |
| 2026 |  | Seen2Scene | [Seen2Scene: Completing Realistic 3D Scenes with Visibility-Guided Flow](https://arxiv.org/abs/2603.28548)     | [Project](https://quan-meng.github.io/projects/seen2scene/)  | [GitHub](https://github.com/quan-meng/seen2scene) |
| 2026 |  | Know3D | [Know3D: Prompting 3D Generation with Knowledge from Vision-Language Models](https://arxiv.org/abs/2603.22782)     | [Project](https://xishuxishu.github.io/Know3D.github.io/)  | [GitHub](https://github.com/xishuxishu/Know3D) |
| 2026 |  | Complete4R | [Complet4R: Geometric Complete 4D Reconstruction](https://arxiv.org/abs/2603.27300)     |   |  |
| 2026 |  | GA-GS | [GA-GS: Generation-Assisted Gaussian Splatting for Static Scene Reconstruction](https://arxiv.org/abs/2604.04331)     |   |  |
| 2026 | CVPR |  | [Learning 3D Reconstruction with Priors in Test Time](https://arxiv.org/abs/2604.03878)     |   | [GitHub](https://github.com/cvlab-stonybrook/TCO) |
| 2026 |  | FullCircle | [FullCircle: Effortless 3D Reconstruction from Casual 360∘ Captures](https://arxiv.org/abs/2603.22572)     |   | [GitHub](https://github.com/theialab/fullcircle) |
| 2026 |  | RecGen | [Reconstruction by Generation: 3D Multi-Object Scene Reconstruction from Sparse Observations](https://arxiv.org/abs/2604.27106)     | [Project](https://reconstruction-by-generation.github.io/)  | [GitHub](https://github.com/TRI-ML/recgen) |
| 2026 |  | Softmax-GS | [Softmax-GS: Generalized Gaussians Learning When to Blend or Bound](https://arxiv.org/abs/2604.27437)     | [Project](https://arthurhero.github.io/projects/smgs/)  |  |
| 2026 |  | PowerFoam | [Power Foam: Unifying Real-Time Differentiable Ray Tracing and Rasterization](https://arxiv.org/abs/2604.24994)     | [Project](https://powerfoam.github.io/)  | [GitHub](https://github.com/theialab/powerfoam) |
| 2026 | CVPR | SparseSplat | [Power Foam: Unifying Real-Time Differentiable Ray Tracing and Rasterization](https://arxiv.org/abs/2604.03069)     | [Project](https://victkk.github.io/SparseSplat-page/)  | [GitHub](https://github.com/victkk/SparseSplat-page) |
| 2026 |  | PointSplat | [PointSplat: Efficient Geometry-Driven Pruning and Transformer Refinement for 3D Gaussian Splatting](https://arxiv.org/abs/2604.09903)     |  | [GitHub](https://github.com/anhthuan1999/pointsplat) |
| 2026 |  | GenRecon | [GenRecon: Bridging Generative Priors for Multi-View 3D Scene Reconstruction](https://arxiv.org/abs/2605.23888)     | [Project](https://kasothaphie.github.io/GenRecon/) |  |
| 2026 |  | IVGT | [IVGT: Implicit Visual Geometry Transformer for Neural Scene Representation](https://arxiv.org/abs/2605.16258)     | [Project](https://wzzheng.net/IVGT/) | [GitHub](https://github.com/wzzheng/IVGT/) |
| 2026 |  |  | [Triangle Splatting SLAM](https://arxiv.org/abs/2605.31419)     | [Project](https://nmjfry.github.io/triangle-splatting-slam/) |  |
| 2026 |  | MLP Splatting | [MLP Splatting: Object-Centric Neural Fields](https://arxiv.org/abs/2606.03877)     | [Project](https://www.shinjeongkim.com/mlp-splatting/) |  |
| 2026 |  | HiGS | [HiGS: A Hierarchical Rendering Architecture for Real-Time 3D Gaussian Splatting](https://arxiv.org/abs/2606.00352)     | [Project](https://research.nvidia.com/labs/sil/projects/higs/) | [GitHub](https://github.com/nerfstudio-project/gsplat#inference-rendering) |
| 2026 |  |  | [Immediate 3D Gaussian Splat Reconstruction of Unordered Input with Global Consistency](https://arxiv.org/abs/2607.14481)     |  |  |
| 2026 | ECCV | FoundationGeo | [FoundationGeo: Learning Spatial Pixel-Wise Fields for Monocular Metric Geometry](https://arxiv.org/abs/2607.11588)     | [Project](https://mx-liu6.github.io/FoundationGeo-web/) | [GitHub](https://github.com/mx-liu6/FoundationGeo) |
| 2026 | ECCV | WildSplat | [WildSplat: Feedforward Gaussian Splatting from Unposed In-the-Wild Images](https://arxiv.org/abs/2607.11588)     | [Project](https://arxiv.org/abs/2607.05347) | |
| 2026 |  | ZipMVS | [ZipMVS: Multi-View Stereo with Compressed Cost Volumes](https://arxiv.org/abs/2608.28033)     |  | [GitHub](https://github.com/JihnGlyn/ZipMVS) |



---

### Large-scale 3D scene reconstruction

| Year | Venue | Acronym | Paper | Project | GitHub |
|------|-------|---------|-------|---------|-------------|
| 2021 | CVPR | NeRF++ | [NeRF++: Analyzing and Improving Neural Radiance Fields](https://arxiv.org/abs/2010.07492)     | |  [GitHub](https://github.com/Kai-46/nerfplusplus) |
| 2021 | CVPR | NeuralRecon | [NeuralRecon: Real-Time Coherent 3D Reconstruction from Monocular Video](https://arxiv.org/abs/2104.00681)     | [Project](https://zju3dv.github.io/neuralrecon/) |  [GitHub](https://github.com/zju3dv/NeuralRecon) |
| 2021 | NeurIPS | TransformerFusion | [TransformerFusion: Monocular RGB Scene Reconstruction using Transformers](https://arxiv.org/abs/2107.02191)     | |  [GitHub](https://github.com/AljazBozic/TransformerFusion) |
| 2022 | CVPR | Block-NeRF | [Block-NeRF: Scalable Large Scene Neural View Synthesis](https://arxiv.org/abs/2202.05263)     | [Project](https://waymo.com/research/block-nerf/) | |
| 2022 | CVPR | Mega-NeRF | [Mega-NeRF: Scalable Construction of Large-Scale NeRFs for Virtual Fly-Throughs](https://arxiv.org/abs/2112.10703)     | [Project](https://meganerf.cmusatyalab.org/) | [GitHub](https://github.com/cmusatyalab/mega-nerf) |
| 2022 | ECCV | BungeeNeRF | [BungeeNeRF: Progressive Neural Radiance Field for Extreme Multi-scale Scene Rendering](https://arxiv.org/abs/2112.05504)     | [Project](https://city-super.github.io/citynerf/) | [GitHub](https://github.com/city-super/BungeeNeRF) |
| 2022 | NeurIPS | MonoSDF | [MonoSDF: Exploring Monocular Geometric Cues for Neural Implicit Surface Reconstruction](https://arxiv.org/abs/2206.00665)     | [Project](https://niujinshuchong.github.io/monosdf/) | [GitHub](https://github.com/autonomousvision/monosdf) |
| 2023 | ICCV | FineRecon | [FineRecon: Depth-aware Feed-forward Network for Detailed 3D Reconstruction](https://arxiv.org/abs/2304.01480)     |  |  [GitHub](https://github.com/apple/ml-finerecon) |
| 2023 | ICCV | CVRecon | [CVRecon: Rethinking 3D Geometric Feature Learning For Neural Reconstruction](https://arxiv.org/abs/2304.14633)     | [Project](https://cvrecon.ziyue.cool/) |  [GitHub](https://github.com/fengziyue/CVRecon) |
| 2023 | ICCV | Zip-NeRF | [Zip-NeRF: Anti-Aliased Grid-Based Neural Radiance Fields](https://arxiv.org/abs/2304.06706)     | [Project](https://jonbarron.info/zipnerf/) |  [GitHub](https://github.com/SuLvXiangXin/zipnerf-pytorch) |
| 2023 | CVPR | F2-NeRF | [F2-NeRF: Fast Neural Radiance Field Training with Free Camera Trajectories](https://arxiv.org/abs/2303.15951)     | [Project](https://totoro97.github.io/projects/f2-nerf/) |  [GitHub](https://github.com/Totoro97/f2-nerf) |
| 2023 | CVPR | DG-Recon | [DG-Recon: Depth-Guided Neural 3D Scene Reconstruction](https://openaccess.thecvf.com/content/ICCV2023/papers/Ju_DG-Recon_Depth-Guided_Neural_3D_Scene_Reconstruction_ICCV_2023_paper.pdf)     | | |
| 2023 | CVPR | VisFusion | [VisFusion: Visibility-aware Online 3D Scene Reconstruction from Videos](https://arxiv.org/abs/2304.10687)     | [Project](https://huiyu-gao.github.io/visfusion/) |  [GitHub](https://github.com/huiyu-gao/VisFusion) |
| 2023 | AAAI | Flora | [Flora: Dual-Frequency LOss-Compensated ReAl-Time Monocular 3D Video Reconstruction](https://ojs.aaai.org/index.php/AAAI/article/view/25358)     | |  |
| 2023 | ICLR | Switch-NeRF | [Switch-nerf: Learning scene decomposition with mixture of experts for large-scale neural radiance fields](https://openreview.net/forum?id=PQ2zoIZqvm)     | [Project](https://mizhenxing.github.io/switchnerf/) |  [GitHub](https://github.com/MiZhenxing/Switch-NeRF) |
| 2024 | ECCV | CityGaussian | [CityGaussian: Real-time High-quality Large-Scale Scene Rendering with Gaussians](https://arxiv.org/abs/2404.01133)     | [Project](https://dekuliutesla.github.io/citygs/) |  [GitHub](https://github.com/Linketic/CityGaussian) |
| 2024 |  | Octree-GS | [Octree-GS: Towards Consistent Real-time Rendering with LOD-Structured 3D Gaussians](https://arxiv.org/abs/2403.17898)     | [Project](https://city-super.github.io/octree-gs/) |  [GitHub](https://github.com/city-super/Octree-GS) |
| 2024 |  | SCALAR-NeRF | [SCALAR-NeRF: SCAlable LARge-scale Neural Radiance Fields for Scene Reconstruction](https://arxiv.org/abs/2311.16657)     |  |  |
| 2024 | Siggraph Asia | | [Gaussian Opacity Fields: Efficient Adaptive Surface Reconstruction in Unbounded Scenes](https://arxiv.org/abs/2404.10772)     | [Project](https://niujinshuchong.github.io/gaussian-opacity-fields/) |  [GitHub](https://github.com/autonomousvision/gaussian-opacity-fields) |
| 2024 | CVPR | Scaffold-GS | [Scaffold-GS: Structured 3D Gaussians for View-Adaptive Rendering](https://arxiv.org/abs/2312.00109)     | [Project](https://city-super.github.io/scaffold-gs/) |  [GitHub](https://github.com/city-super/Scaffold-GS) |
| 2024 | CVPR | MonoSelfRecon | [MonoSelfRecon: Purely Self-Supervised Explicit Generalizable 3D Reconstruction of Indoor Scenes from Monocular RGB Views](https://arxiv.org/abs/2404.06753)     |  |  [GitHub](https://github.com/BlarkLee/MonoSelfRecon) |
| 2025 |  | CityGS-X | [CityGS-X: A Scalable Architecture for Efficient and Geometrically Accurate Large-Scale Scene Reconstruction](https://arxiv.org/abs/2503.23044)     | [Project](https://lifuguan.github.io/CityGS-X/) |  [GitHub](https://github.com/gyy456/CityGS-X) |
| 2025 |  | LODGE | [LODGE: Level-of-Detail Large-Scale Gaussian Splatting with Efficient Rendering](https://arxiv.org/abs/2505.23158)     | [Project](https://lodge-gs.github.io/) |  |
| 2025 | ICLR | CityGaussianV2 | [CityGaussianV2: Efficient and Geometrically Accurate Reconstruction for Large-Scale Scenes](https://arxiv.org/abs/2411.00771)     | [Project](https://dekuliutesla.github.io/CityGaussianV2/) | [GitHub](https://github.com/Linketic/CityGaussian) |
| 2025 | TMM | DetailRecon | [Focusing on Detailed Regions for Online Monocular 3D Reconstruction](https://ieeexplore.ieee.org/document/10855550)     |  |  |
| 2025 | IROS |  | [3D Gaussian Splatting for Fine-Detailed Surface Reconstruction in Large-Scale Scene](https://arxiv.org/abs/2506.17636)     |  |  |
| 2025 | EGSR |  | [Multiview Geometric Regularization of Gaussian Splatting for Accurate Radiance Fields](https://arxiv.org/abs/2506.13508)     |  |  |
| 2025 | Siggraph | | [Photoreal Scene Reconstruction from an Egocentric Device](https://arxiv.org/abs/2506.04444)     | [Project](https://www.projectaria.com/photoreal-reconstruction/) | [GitHub](https://github.com/facebookresearch/egocentric_splats) |
| 2025 |  | ARTDECO | [ARTDECO: Towards Efficient and High-Fidelity On-the-Fly 3D Reconstruction with Structured Scene Representation](https://arxiv.org/abs/2510.08551)     | [Project](https://city-super.github.io/artdeco/) | [GitHub](https://github.com/InternRobotics/ARTDECO) |
| 2025 |  | ReSplat | [ReSplat: Learning Recurrent Gaussian Splats](https://arxiv.org/abs/2510.08575)     | [Project](https://haofeixu.github.io/resplat/) | |
| 2025 |  | NVSim | [NVSim: Novel View Synthesis Simulator for Large Scale Indoor Navigation](https://arxiv.org/abs/2510.24335)     | [Project](https://www.youtube.com/watch?v=tTiIQt6nXC8&feature=youtu.be) | |
| 2025 |  | FastGS | [FastGS: Training 3D Gaussian Splatting in 100 Seconds](https://arxiv.org/abs/2511.04283)     | [Project](https://fastgs.github.io/) | [GitHub](https://github.com/fastgs/FastGS) |
| 2025 |   | SwiftVGGT | [SwiftVGGT: A Scalable Visual Geometry Grounded Transformer for Large-Scale Scenes](https://arxiv.org/abs/2511.18290) | [Project](https://jho-yonsei.github.io/SwiftVGGT/) | [GitHub](https://github.com/Jho-Yonsei/SwiftVGGT) |
| 2025 |   | MetroGS | [MetroGS: Efficient and Stable Reconstruction of Geometrically Accurate High-Fidelity Large-Scale Scenes](https://arxiv.org/abs/2511.19172) | [Project](https://m3phist0.github.io/MetroGS/) | [GitHub](https://github.com/M3phist0/MetroGS) |
| 2025 |   | G3Splat | [G3Splat: Geometrically Consistent Generalizable Gaussian Splatting](https://arxiv.org/abs/2512.17547) | [Project](https://m80hz.github.io/g3splat/) | |
| 2025 |   | WorldWarp | [WorldWarp: Propagating 3D Geometry with Asynchronous Video Diffusion](https://arxiv.org/abs/2512.19678) | [Project](https://hyokong.github.io/worldwarp-page/) | [GitHub](https://github.com/HyoKong/WorldWarp) |
| 2025 |   | Nexels | [Nexels: Neurally-Textured Surfels for Real-Time Novel View Synthesis with Sparse Geometries](https://arxiv.org/abs/2512.13796) | [Project](https://lessvrong.com/cs/nexels/) | [GitHub](https://github.com/victor-rong/nexels) |
| 2025 |   |  | [On-the-fly Large-scale 3D Reconstruction from Multi-Camera Rigs](https://arxiv.org/abs/2512.08498) |  |  |
| 2025 | OpenSource Studio  | LightField Studio | [LightField Studio: A high-performance C++ and CUDA implementation of 3D Gaussian Splatting](https://github.com/MrNeRF/LichtFeld-Studio/tree/nightly?tab=readme-ov-file) | [Project](https://lichtfeld.io/) |  |
| 2026 | | VGGT-Motion | [VGGT-Motion: Motion-Aware Calibration-Free Monocular SLAM for Long-Range Consistency](https://arxiv.org/abs/2602.05508)     |  |  |
| 2026 | ICLR | UrbanGS | [UrbanGS: A Scalable and Efficient Architecture for Geometrically Accurate Large-Scene Reconstruction](https://arxiv.org/abs/2602.02089)     |  |  |
| 2026 | |  | [World Reconstruction From Inconsistent Views](https://arxiv.org/abs/2603.16736)     | [Project](https://lukashoel.github.io/video_to_world/) | [GitHub](https://github.com/lukasHoel/video_to_world) |
| 2026 | | GeoNVS | [GeoNVS: Geometry Grounded Video Diffusion for Novel View Synthesis](https://arxiv.org/abs/2603.14965)     | [Project](https://sites.google.com/view/minjun-kang/geonvs-arxiv26) |  |
| 2026 | | | [Scene Grounding In the Wild](https://arxiv.org/abs/2603.26584)     | [Project](https://tau-vailab.github.io/SceneGround/) |  |
| 2026 | CVPR | GaussFusion | [GaussFusion: Improving 3D Reconstruction in the Wild with A Geometry-Informed Video Generator](https://arxiv.org/abs/2603.25053)     | [Project](http://research.zhuliyuan.net/projects/GaussFusion/) |  |
| 2026 |  | AirSplat | [AirSplat: Alignment and Rating for Robust Feed-Forward 3D Gaussian Splatting](https://arxiv.org/abs/2603.25129)     | [Project](https://kaist-viclab.github.io/airsplat-site/) |  |
| 2026 |  | ReSplat | [ReSplat: Learning Recurrent Gaussian Splatting](https://arxiv.org/abs/2510.08575)     | [Project](https://haofeixu.github.io/resplat/) | [GitHub](https://github.com/cvg/resplat) |
| 2026 |  | NAS3R | [From None to All: Self-Supervised 3D Reconstruction via Novel View Synthesis](https://arxiv.org/abs/2603.27455)     | [Project](https://ranrhuang.github.io/nas3r/) | [GitHub](https://github.com/ranrhuang/NAS3R?tab=readme-ov-file) |
| 2026 |  | Fisheye3R | [Fisheye3R: Adapting Unified 3D Feed-Forward Foundation Models to Fisheye Lenses](https://arxiv.org/abs/2603.28896)     | |  |
| 2026 |  | StereoVGGT | [StereoVGGT: A Training-Free Visual Geometry Transformer for Stereo Vision](https://arxiv.org/abs/2603.29368)     | [Project](https://stereovggt.github.io/) |  |
| 2026 | CVPR |  | [Long-tail Internet photo reconstruction](https://arxiv.org/abs/2604.22714)     | [Project](https://megadepth-x.github.io/) |  |
| 2026 |  | LingBot-Map | [Geometric Context Transformer for Streaming 3D Reconstruction](https://arxiv.org/abs/2604.14141)     | [Project](https://technology.robbyant.com/lingbot-map) | [GitHub](https://github.com/Robbyant/lingbot-map) |
| 2026 |  | AnyRecon | [AnyRecon: Arbitrary-View 3D Reconstruction with Video Diffusion Model](https://arxiv.org/pdf/2604.19747)     | [Project](https://yutian10.github.io/AnyRecon/) | [GitHub](https://github.com/OpenImagingLab/AnyRecon) |
| 2026 | CVPR | Scal3R | [Scal3R: Scalable Test-Time Training for Large-Scale 3D Reconstruction](https://arxiv.org/abs/2604.08542)     | [Project](https://zju3dv.github.io/scal3r/) | [GitHub](https://zju3dv.github.io/scal3r/) |
| 2026 |  | SyncFix | [SyncFix: Fixing 3D Reconstructions via Multi-View Synchronization](https://arxiv.org/abs/2604.11797)     | [Project](https://syncfix.github.io/) | [GitHub](https://github.com/Deming77/SyncFix) |
| 2026 | CVPR | GenWildSplat | [Generalizable Sparse-View 3D Reconstruction from Unconstrained Images](https://arxiv.org/abs/2604.28193)     | [Project](https://genwildsplat.github.io/) | [GitHub](https://github.com/Vinayak-VG/GenWildSplat) |
| 2026 |  | WildSplatter | [WildSplatter: Feed-forward 3D Gaussian Splatting with Appearance Control from Unconstrained Images](https://arxiv.org/abs/2604.21182)     | | [GitHub](https://github.com/yfujimura/WildSplatter) |
| 2026 | CVPR | TokenGS | [TokenGS: Decoupling 3D Gaussian Prediction from Pixels with Learnable Tokens](https://arxiv.org/abs/2604.15239)     | [Project](https://research.nvidia.com/labs/toronto-ai/tokengs/) | [GitHub](https://github.com/nv-tlabs/TokenGS) |
| 2026 |  | GlobalSplat | [GlobalSplat: Efficient Feed-Forward 3D Gaussian Splatting via Global Scene Tokens](https://arxiv.org/abs/2604.15284)     | [Project](https://r-itk.github.io/globalsplat/) |  |
| 2026 |  | FullCircle | [FullCircle: Effortless 3D Reconstruction from Casual 360∘ Captures](https://arxiv.org/abs/2603.22572)     | [Project](https://theialab.github.io/fullcircle/) | [GitHub](https://github.com/theialab/fullcircle) |
| 2026 |  | VGG-T3 | [VGG-T3: Offline Feed-Forward 3D Reconstruction at Scale](https://arxiv.org/abs/2602.23361)     | [Project](https://research.nvidia.com/labs/dvl/projects/vgg-ttt/) | [GitHub](https://github.com/nv-dvl/vgg-ttt) |
| 2026 |  | R3 | [R3: 3D Reconstruction via Relative Regression](https://arxiv.org/abs/2605.26519)     | [Project](https://kevinxu02.github.io/r3-site/) | [GitHub](https://github.com/KevinXu02/R3) |
| 2026 |  | RayDer | [RayDer: Scalable Self-Supervised Novel View Synthesis from Real-World Video](https://arxiv.org/abs/2605.31535)     | [Project](https://compvis.github.io/rayder/) | [GitHub](https://github.com/CompVis/rayder) |
| 2026 |  | Déjà View | [Déjà View: Looping Transformers for Multi-View 3D Reconstruction](https://arxiv.org/abs/2605.30215)     | [Project](https://research.nvidia.com/labs/dvl/projects/dvlt/) | [GitHub](https://github.com/nv-tlabs/dvlt) |
| 2026 | ACM MM | SalientGS | [SalientGS: Unified SfM-to-3DGS with Importance-Guided MCMC Gaussian Allocation](https://arxiv.org/abs/2605.30215)     | [Project](https://arxiv.org/abs/2607.11285) | [GitHub](https://github.com/Six-Bit-TX/SalientGS) |
| 2026 |  |  | [Bake It Till You Make It: Ultrafast Spatial Texture-Atlas Splatting](https://arxiv.org/abs/2607.13808)     | [Project](https://nilkel.github.io/bitymi/) | [GitHub](https://github.com/Six-Bit-TX/SalientGS) |
| 2026 | ACM MM | VGGT-Align | [VGGT-Align: Bridging Local Reconstruction and Global Consistency for Long-Sequence 3D Reconstruction](https://arxiv.org/abs/2608.15260)     |  | [GitHub](https://github.com/WZ-CS/VGGT-Align) |
| 2026 | Siggraph Asia | InfiniSplat | [InfiniSplat: Implicit Gaussian Decoding for Large-Baseline Monocular View Synthesis](https://arxiv.org/abs/2608.02437)     | [Project](https://zju3dv.github.io/InfiniSplat/) | [GitHub](https://github.com/zju3dv/InfiniSplat) |
| 2026 |  | Glob3R | [Glob3R: Global Structure-from-Motion with 3D Foundation Models](https://arxiv.org/abs/2607.09225)     | [Project](https://junyuandeng.github.io/Glob3r/) | [GitHub](https://github.com/aigc3d/Glob3R) |
| 2026 |  | ReCal3R | [ReCal3R: Reliability-Calibrated Learning Rates for Streaming 3D Reconstruction](https://arxiv.org/abs/2607.05356)     | [Project](https://powertony102.github.io/recal3r.github.io/) | [GitHub](https://github.com/Powertony102/ReCal3R) |
| 2026 | ECCV | Scal3R | [Scal3R: Learning Efficient Multi-Relative Pose Query for Scalable Online 3D Reconstruction](https://arxiv.org/abs/2609.04201)     | [Project](https://linjohnss.github.io/scal3r/) | [GitHub](https://github.com/NVlabs/scal3r) |
| 2026 | ECCV | ReconSplat | [ReconSplat: Generalizable 3D Scene Reconstruction Beyond Observed Views](https://arxiv.org/abs/2608.28895)     | [Project](https://visinf.github.io/reconsplat/) | [GitHub](https://github.com/visinf/reconsplat) |
| 2026 |  | VGGT-Align | [VGGT-Align: Bridging Local Reconstruction and Global Consistency for Long-Sequence 3D Reconstruction](https://arxiv.org/abs/2608.15260)     |  | [GitHub](https://github.com/WZ-CS/VGGT-Align) |
| 2026 |  | LightFuse | [LightFuse: Relightable Interactive Gaussian Scene Reconstruction via Multi-Scan Fusion and 2D Gaussian Ray Tracing](https://arxiv.org/abs/2608.29269)     | [Project](https://zhn202.github.io/LightFuse/)  |  |


## Level 3 -- 4D dynamic scenes

### General 4D scene reconstruction

| Year | Venue | Acronym | Paper | Project | GitHub |
|------|-------|---------|-------|---------|-------------|
| 2005 | Siggraph | | [Video-based rendering](https://dl.acm.org/doi/10.1145/1128923.1128969)     |  |  |
| 2017 | CVPR | | [3D Menagerie: Modeling the 3D shape and pose of animals](https://arxiv.org/abs/1611.07700)     |  |  |
| 2020 | NeurIPS | | [Online adaptation for consistent mesh reconstruction in the wild](https://arxiv.org/abs/2012.03196)     |  |  |
| 2020 | CVPR | | [Novel View Synthesis of Dynamic Scenes with Globally Coherent Depths from a Monocular Camera](https://arxiv.org/abs/2004.01294)     | [Project](https://research.nvidia.com/publication/2020-06_novel-view-synthesis-dynamic-scenes-globally-coherent-depths) | |
| 2021 | | DCT-NeRF | [Neural Trajectory Fields for Dynamic Novel View Synthesis](https://arxiv.org/abs/2105.05994)     | | |
| 2021 | IJCV | | [The Isowarp: The Template-Based Visual Geometry of Isometric Surfaces](https://link.springer.com/article/10.1007/s11263-021-01472-w)     | | |
| 2021 | CVPR | | [Space-time Neural Irradiance Fields for Free-Viewpoint Video](https://arxiv.org/abs/2011.12950)     | [Project](https://video-nerf.github.io/) | |
| 2021 | CVPR | LASR | [LASR: Learning Articulated Shape Reconstruction from a Monocular Video](https://arxiv.org/abs/2105.02976)     | [Project](https://lasr-google.github.io/) | [GitHub](https://github.com/google/lasr) |
| 2021 | CVPR | | [Neural Scene Flow Fields for Space-Time View Synthesis of Dynamic Scenes](https://arxiv.org/abs/2011.13084)     | [Project](https://www.cs.cornell.edu/~zl548/NSFF/) | [GitHub](https://github.com/zhengqili/Neural-Scene-Flow-Fields) |
| 2021 | ICCV | | [Neural radiance flow for 4d view synthesis and video processing](https://arxiv.org/abs/2012.09790)     | [Project](https://yilundu.github.io/nerflow/) | [GitHub](https://github.com/yilundu/nerflow) |
| 2021 | ICCV | Nerfies | [Nerfies: Deformable Neural Radiance Fields](https://arxiv.org/abs/2011.12948)     | [Project](https://nerfies.github.io/) | [GitHub](https://github.com/google/nerfies) |
| 2021 | ICCV | | [Dynamic View Synthesis from Dynamic Monocular Video](https://arxiv.org/abs/2105.06468)     | [Project](https://free-view-video.github.io/) | [GitHub](https://github.com/gaochen315/DynamicNeRF) |
| 2021 | ICCV | | [Non-Rigid Neural Radiance Fields: Reconstruction and Novel View Synthesis of a Dynamic Scene From Monocular Video](https://arxiv.org/abs/2012.12247)     | [Project](https://vcai.mpi-inf.mpg.de/projects/nonrigid_nerf/) | [GitHub](https://github.com/facebookresearch/nonrigid_nerf) |
| 2021 | Siggraph Asia | HyperNeRF | [HyperNeRF: A Higher-Dimensional Representation for Topologically Varying Neural Radiance Fields](https://arxiv.org/abs/2106.13228)     | [Project](https://hypernerf.github.io/) | [GitHub](https://github.com/google/hypernerf) |
| 2021 | CVPR | D-NeRF | [D-NeRF: Neural Radiance Fields for Dynamic Scenes](https://arxiv.org/abs/2011.13961)     | [Project](https://www.albertpumarola.com/research/D-NeRF/index.html) | [GitHub](https://github.com/albertpumarola/D-NeRF) |
| 2022 | CVPR | | [ϕ-SfT: Shape-from-Template with a Physics-Based Deformation Model](https://arxiv.org/abs/2203.11938)     | [Project](https://4dqv.mpi-inf.mpg.de/phi-SfT/) | [GitHub](https://github.com/navamikairanda/phi_sft) |
| 2022 | CVPR | BANMo | [BANMo: Building Animatable 3D Neural Models from Many Casual Videos](https://arxiv.org/abs/2112.12761)     | [Project](https://banmo-www.github.io/) | [GitHub](https://github.com/facebookresearch/banmo) |
| 2022 | CVPR | | [Revealing Occlusions with 4D Neural Fields](https://arxiv.org/abs/2204.10916)     | [Project](https://occlusions.cs.columbia.edu/) | [GitHub](https://github.com/basilevh/occlusions-4d) |
| 2023 | | EmerNeRF | [EmerNeRF: Emergent Spatial-Temporal Scene Decomposition via Self-Supervision](https://arxiv.org/abs/2311.02077)     | [Project](https://emernerf.github.io/) | [GitHub](https://github.com/NVlabs/EmerNeRF) |
| 2023 | | DeformGS | [DeformGS: Scene Flow in Highly Deformable Scenes for Deformable Object Manipulation](https://arxiv.org/abs/2312.00583)     | [Project](https://md-splatting.github.io/) | [GitHub](https://github.com/momentum-robotics-lab/deformgs) |
| 2023 | | | [Dynamic 3D Gaussians: Tracking by Persistent Dynamic View Synthesis](https://arxiv.org/abs/2308.09713)     | [Project](https://dynamic3dgaussians.github.io/) | [GitHub](https://github.com/JonathonLuiten/Dynamic3DGaussians?tab=readme-ov-file) |
| 2023 | | | [An Efficient 3D Gaussian Representation for Monocular/Multi-view Dynamic Scenes](https://openreview.net/forum?id=EcGS75uziT)     | | [GitHub](https://github.com/raven38/EfficientDynamic3DGaussian) |
| 2023 | CVPR | Tensor4D | [Tensor4D : Efficient Neural 4D Decomposition for High-fidelity Dynamic Reconstruction and Rendering](https://arxiv.org/abs/2211.11610)     | [Project](https://liuyebin.com/tensor4d/tensor4d.html) | [GitHub](https://github.com/DSaurus/Tensor4D) |
| 2023 | CVPR | | [Unbiased 4D: Monocular 4D Reconstruction with a Neural Deformation Model](https://arxiv.org/abs/2206.08368)     | [Project](https://4dqv.mpi-inf.mpg.de/Ub4D/) | [GitHub](https://github.com/ecmjohnson/ub4d) |
| 2023 | CVPR | DyLiN | [DyLiN: Making Light Field Networks Dynamic](https://arxiv.org/abs/2303.14243)     | [Project](https://dylin2023.github.io/) | [GitHub](https://github.com/Heng14/DyLiN) |
| 2023 | CVPR | HexPlane | [HexPlane: A Fast Representation for Dynamic Scenes](https://arxiv.org/abs/2301.09632)     | | [GitHub](https://github.com/Caoang327/HexPlane) |
| 2023 | CVPR | K-Planes | [K-Planes: Explicit Radiance Fields in Space, Time, and Appearance](https://arxiv.org/abs/2301.10241)     | [Project](https://sarafridov.github.io/K-Planes/) | [GitHub](https://github.com/sarafridov/K-Planes) |
| 2023 | CVPR | | [Flow supervision for Deformable NeRF](https://arxiv.org/abs/2303.16333)     | [Project](https://mightychaos.github.io/projects/fsdnerf/) | [GitHub](https://github.com/MightyChaos/fsdnerf) |
| 2023 | CVPR | | [Neural Scene Chronology](https://arxiv.org/abs/2306.07970)     | [Project](https://zju3dv.github.io/neusc/) | [GitHub](https://github.com/zju3dv/NeuSC) |
| 2023 | CVPR | | [Spacetime Surface Regularization for Neural Dynamic Scene Reconstruction](https://openaccess.thecvf.com/content/ICCV2023/papers/Choe_Spacetime_Surface_Regularization_for_Neural_Dynamic_Scene_Reconstruction_ICCV_2023_paper.pdf)     | | |
| 2023 | CVPR | | [Robust Dynamic Radiance Fields](https://arxiv.org/abs/2301.02239)     | [Project](https://robust-dynrf.github.io/) | [GitHub](https://github.com/facebookresearch/robust-dynrf) |
| 2023 | ICCV | PPR | [PPR: Physically Plausible Reconstruction from Monocular Videos](https://openaccess.thecvf.com/content/ICCV2023/html/Yang_PPR_Physically_Plausible_Reconstruction_from_Monocular_Videos_ICCV_2023_paper.html)     | [Project](https://gengshan-y.github.io/ppr/) | [GitHub](https://github.com/gengshan-y/ppr?tab=readme-ov-file) |
| 2023 | ICCV | MonoNeRF | [MonoNeRF: Learning a Generalizable Dynamic Radiance Field from Monocular Videos](https://arxiv.org/abs/2212.13056)     | | [GitHub](https://github.com/tianfr/MonoNeRF) |
| 2023 | TVCG | NeRFPlayer | [NeRFPlayer: A Streamable Dynamic Scene Representation with Decomposed Neural Radiance Fields](https://arxiv.org/pdf/2210.15947)     | [Project](https://lsongx.github.io/projects/nerfplayer.html) | [GitHub](https://github.com/nerfstudio-project/nerfstudio) |
| 2024 | CVPR | REACTO | [REACTO: Reconstructing Articulated Objects from a Single Video](https://arxiv.org/abs/2404.11151)     | [Project](https://chaoyuesong.github.io/REACTO/) | [GitHub](https://github.com/ChaoyueSong/REACTO) |
| 2024 | CVPR | | [Spacetime Gaussian Feature Splatting for Real-Time Dynamic View Synthesis](https://arxiv.org/abs/2312.16812)     | [Project](https://oppo-us-research.github.io/SpacetimeGaussians-website/) | [GitHub](https://github.com/oppo-us-research/SpacetimeGaussians) |
| 2024 | CVPR | 3DGStream | [3DGStream: On-the-Fly Training of 3D Gaussians for Efficient Streaming of Photo-Realistic Free-Viewpoint Videos](https://arxiv.org/abs/2403.01444)     | [Project](https://sjojok.top/3dgstream/) | [GitHub](https://github.com/SJoJoK/3DGStream) |
| 2024 | CVPR | | [4D Gaussian Splatting for Real-Time Dynamic Scene Rendering](https://arxiv.org/abs/2310.08528)     | [Project](https://guanjunwu.github.io/4dgs/index.html) | [GitHub](https://github.com/hustvl/4DGaussians) |
| 2024 | CVPR | | [Deformable 3D Gaussians for High-Fidelity Monocular Dynamic Scene Reconstruction](https://arxiv.org/abs/2309.13101)     | [Project](https://ingra14m.github.io/Deformable-Gaussians/) | [GitHub](https://github.com/ingra14m/Deformable-3D-Gaussians) |
| 2024 | CVPR | DaReNeRF | [DaReNeRF: Direction-aware Representation for Dynamic Scenes](https://arxiv.org/abs/2309.13101)     | | |
| 2024 | CVPR | | [Neural Parametric Gaussians for Monocular Non-Rigid Object Reconstruction](https://arxiv.org/abs/2312.01196)     | [Project](https://geometric-rl.mpi-inf.mpg.de/npg/) | [GitHub](https://github.com/DevikalyanDas/npgs) |
| 2024 | CVPR | | [3D Geometry-aware Deformable Gaussian Splatting for Dynamic View Synthesis](https://arxiv.org/abs/2404.06270)     | [Project](https://npucvr.github.io/GaGS/) | [GitHub](https://github.com/zhichengLuxx/GaGS) |
| 2024 | CVPR | SC-GS | [SC-GS: Sparse-Controlled Gaussian Splatting for Editable Dynamic Scenes](https://arxiv.org/abs/2312.14937)     | [Project](https://yihua7.github.io/SC-GS-web/) | [GitHub](https://github.com/CVMI-Lab/SC-GS) |
| 2024 | CVPRW | FlowIBR | [FlowIBR: Leveraging Pre-Training for Efficient Neural Image-Based Rendering of Dynamic Scenes](https://arxiv.org/abs/2309.05418)     | [Project](https://flowibr.github.io/) | |
| 2024 | ICLR | | [Real-time Photorealistic Dynamic Scene Representation and Rendering with 4D Gaussian Splatting](https://arxiv.org/abs/2310.10642)     | [Project](https://fudan-zvg.github.io/4d-gaussian-splatting/) | [GitHub](https://github.com/fudan-zvg/4d-gaussian-splatting) |
| 2024 | Siggraph | | [4D-Rotor Gaussian Splatting: Towards Efficient Novel View Synthesis for Dynamic Scenes](https://arxiv.org/abs/2402.03307)     | [Project](https://weify627.github.io/4drotorgs/) | [GitHub](https://github.com/weify627/4D-Rotor-Gaussians) |
| 2024 | Siggraph Asia | | [Dynamic Gaussian Marbles for Novel View Synthesis of Casual Monocular Videos](https://arxiv.org/abs/2406.18717)     | [Project](https://geometry.stanford.edu/projects/dynamic-gaussian-marbles.github.io/) | [GitHub](https://github.com/coltonstearns/dynamic-gaussian-marbles) |
| 2024 |  | MoSca | [MoSca: Dynamic Gaussian Fusion from Casual Videos via 4D Motion Scaffolds](https://arxiv.org/abs/2405.17421)     | [Project](https://www.cis.upenn.edu/~leijh/projects/mosca/) | [GitHub](https://github.com/JiahuiLei/MoSca) |
| 2024 |  | Das3R | [DAS3R: Dynamics-Aware Gaussian Splatting for Static Scene Reconstruction](https://arxiv.org/abs/2412.19584)     | | [GitHub](https://github.com/kai422/DAS3R) |
| 2024 |  | | [Feed-Forward Bullet-Time Reconstruction of Dynamic Scenes from Monocular Videos](https://arxiv.org/abs/2412.03526)     | [Project](https://research.nvidia.com/labs/toronto-ai/bullet-timer/) |  |
| 2024 |  | | [Shape of Motion: 4D Reconstruction from a Single Video](https://arxiv.org/abs/2407.13764)     | [Project](https://shape-of-motion.github.io/) | [GitHub](https://github.com/vye16/shape-of-motion) |
| 2024 | TVCG |  | [Decoupling Dynamic Monocular Videos for Dynamic View Synthesis](https://arxiv.org/abs/2304.01716)     | | |
| 2024 | TMLR  | GaussianFlow | [GaussianFlow: Splatting Gaussian Dynamics for 4D Content Creation](https://arxiv.org/abs/2403.12365)     | [Project](https://zerg-overmind.github.io/GaussianFlow.github.io/) | [GitHub](https://github.com/Zerg-Overmind/GaussianFlow) |
| 2024 | ECCV | | [Per-Gaussian Embedding-Based Deformation for Deformable 3D Gaussian Splatting](https://arxiv.org/abs/2404.03613)     | [Project](https://jeongminb.github.io/e-d3dgs/) | [GitHub](https://github.com/JeongminB/E-D3DGS) |
| 2024 | NeurIPS | DN-4DGS | [DN-4DGS: Denoised Deformable Network with Temporal-Spatial Aggregation for Dynamic Scene Rendering](https://arxiv.org/abs/2410.13607)     | | [GitHub](https://github.com/peoplelu/DN-4DGS) |
| 2024 | NeurIPS | MotionGS | [MotionGS: Exploring Explicit Motion Guidance for Deformable 3D Gaussian Splatting](https://arxiv.org/abs/2410.07707)     | [Project](https://ruijiezhu94.github.io/MotionGS_page/) | [GitHub](https://github.com/RuijieZhu94/MotionGS) |
| 2024 | ICLR |  | [Neural SDF Flow for 3D Reconstruction of Dynamic Scenes](https://openreview.net/forum?id=rzF0R6GOd4)     | | [GitHub](https://github.com/wei-mao-2019/SDFFlow) |
| 2024 | ICLR |  | [Pseudo-Generalized Dynamic View Synthesis from a Video](https://arxiv.org/abs/2310.08587)     | [Project](https://xiaoming-zhao.github.io/projects/pgdvs/) | [GitHub](https://github.com/apple/ml-pgdvs) |
| 2024 | | DynaSurfGS | [DynaSurfGS: Dynamic Surface Reconstruction with Planar-based Gaussian Splatting](https://arxiv.org/abs/2408.13972)     | [Project](https://open3dvlab.github.io/DynaSurfGS/) | [GitHub](https://github.com/Open3DVLab/DynaSurfGS) |
| 2024 | | st-2dgs | [Space-time 2D Gaussian Splatting for Accurate Surface Reconstruction under Complex Dynamic Scenes](https://arxiv.org/abs/2409.18852)     | [Project](https://tb2-sy.github.io/st-2dgs/) | [GitHub](https://github.com/tb2-sy/st-2dgs) |
| 2024 | | DGNS | [DGNS: Deformable Gaussian Splatting and Dynamic Neural Surface for Monocular Dynamic 3D Reconstruction](https://arxiv.org/abs/2412.03910)     |  | |
| 2024 | | Trans4D | [Trans4D: Realistic Geometry-Aware Transition for Compositional Text-to-4D Synthesis](https://arxiv.org/abs/2412.03910)     | |[GitHub](https://github.com/YangLing0818/Trans4D) |
| 2025 | ICLR | DG-Mesh  | [Dynamic Gaussians Mesh: Consistent Mesh Reconstruction from Dynamic Scenes](https://arxiv.org/abs/2404.12379)     | [Project](https://www.liuisabella.com/DG-Mesh/) | [GitHub](https://github.com/Isabella98Liu/DG-Mesh) |
| 2025 | ICLR | MoDGS  | [MoDGS: Dynamic Gaussian Splatting from Casually-captured Monocular Videos with Depth Priors](https://arxiv.org/abs/2406.00434)     | [Project](https://modgs.github.io/) | [GitHub](https://github.com/MobiusLqm/MoDGS) |
| 2025 | WACV | AT-GS  | [Adaptive and Temporally Consistent Gaussian Surfels for Multi-view Dynamic Reconstruction](https://arxiv.org/abs/2411.06602)     | [Project](https://fraunhoferhhi.github.io/AT-GS/) | [GitHub](https://github.com/fraunhoferhhi/AT-GS) |
| 2025 | CVPR | SpectroMotion  | [SpectroMotion: Dynamic 3D Reconstruction of Specular Scenes](https://arxiv.org/abs/2410.17249)     | [Project](https://cdfan0627.github.io/spectromotion/) | [GitHub](https://github.com/cdfan0627/SpectroMotion) |
| 2025 |  |  | [Light of Normals: Unified Feature Representation for Universal Photometric Stereo](https://arxiv.org/abs/2506.18882)     | [Project](https://houyuanchen111.github.io/lino.github.io/) | [GitHub](https://github.com/houyuanchen111/LINO_UniPS) |
| 2025 |  | WideRange4D | [WideRange4D: Enabling High-Quality 4D Reconstruction with Wide-Range Movements and Scenes](https://arxiv.org/abs/2503.13435)     |  | [GitHub](https://github.com/Gen-Verse/WideRange4D) |
| 2025 |  | MoVieS | [MoVieS: Motion-Aware 4D Dynamic View Synthesis in One Second](https://arxiv.org/abs/2507.10065)     | [Project](https://chenguolin.github.io/projects/MoVieS/) | [GitHub](https://github.com/chenguolin/MoVieS) |
| 2025 | CVPR | Instruct-4DGS | [Instruct-4DGS: Efficient Dynamic Scene Editing via 4D Gaussian-based Static-Dynamic Separation](https://arxiv.org/pdf/2502.02091)     | [Project](https://hanbyelcho.info/instruct-4dgs/) | [GitHub](https://github.com/juhyeon-kwon/efficient_4d_gaussian_editing) |
| 2025 |  | Pixie | [Pixie: Fast and Generalizable Supervised Learning of 3D Physics from Pixels](https://arxiv.org/abs/2508.17437)     | [Project](https://pixie-3d.github.io/) | [GitHub](https://github.com/vlongle/pixie) |
| 2025 |  | MeshSplat | [MeshSplat: Generalizable Sparse-View Surface Reconstruction via Gaussian Splatting](https://arxiv.org/abs/2508.17811)     | [Project](https://hanzhichang.github.io/meshsplat_web/) | [GitHub](https://github.com/HanzhiChang/MeshSplat) |
| 2025 | ICCV | LongSplat | [LongSplat: Robust Unposed 3D Gaussian Splatting for Casual Long Videos](https://arxiv.org/abs/2508.14041)     | [Project](https://linjohnss.github.io/longsplat/) | [GitHub](https://github.com/NVlabs/LongSplat) |
| 2025 | NeurIPS | Instant4D | [Instant4D: 4D Gaussian Splatting in Minutes](https://arxiv.org/abs/2510.01119)     | [Project](https://instant4d.github.io/) | [GitHub](https://github.com/Zhanpeng1202/Instant4D) |
| 2025 |  | Human3R | [Human3R: Everyone Everywhere All at Once](https://arxiv.org/abs/2510.06219)     | [Project](https://fanegg.github.io/Human3R/) | [GitHub](https://github.com/fanegg/Human3R) |
| 2025 |  | TTT3R | [TTT3R: 3D Reconstruction as Test-Time Training](https://arxiv.org/abs/2509.26645)     | [Project](https://rover-xingyu.github.io/TTT3R/) | [GitHub](https://github.com/Inception3D/TTT3R) |
| 2025 |  | Mono4DGS-HDR | [Mono4DGS-HDR: High Dynamic Range 4D Gaussian Splatting from Alternating-exposure Monocular Videos](https://arxiv.org/abs/2510.18489)     | [Project](https://liujf1226.github.io/Mono4DGS-HDR/) | [GitHub](https://github.com/LiuJF1226/Mono4DGS-HDR) |
| 2025 |  | MoE-GS | [MoE-GS: Mixture of Experts for Dynamic Gaussian Splatting](https://www.arxiv.org/abs/2510.19210)     | [Project](https://anonymous.4open.science/w/MoE-GS-68BA/) |  |
| 2025 |  | TrackerSplat | [TrackerSplat: Exploiting Point Tracking for Fast and Robust Dynamic 3D Gaussians Reconstruction](http://profile.yindaheng98.top/TrackerSplat2025SIGGRAPHAsia.pdf)     |  | [GitHub](https://github.com/yindaheng98/TrackerSplat?tab=readme-ov-file) |
| 2025 |  | Diff4Splat | [Diff4Splat: Controllable 4D Scene Generation with Latent Dynamic Reconstruction Models](https://arxiv.org/abs/2511.00503)     | [Project](https://paulpanwang.github.io/Diff4Splat/) | |
| 2025 |  | CogNVS | [Reconstruct, Inpaint, Finetune: Dynamic Novel-view Synthesis from Monocular Videos](https://arxiv.org/abs/2507.12646)     | [Project](https://cog-nvs.github.io/) | [GitHub](https://github.com/Kaihua-Chen/cog-nvs) |
| 2025 | NeurIPS | 4D3R | [4D3R: Motion-Aware Neural Reconstruction and Rendering of Dynamic Scenes from Monocular Videos](https://arxiv.org/abs/2511.05229)     |  |  |
| 2025 |  | | [Dynamic Visual SLAM using a General 3D Prior](https://arxiv.org/abs/2512.06868)     |  |  |
| 2025 | NeurIPS | Flux4D |[Flux4D: Flow-based Unsupervised 4D Reconstruction](https://arxiv.org/abs/2512.03210)     | [Project](https://waabi.ai/research/flux4d) |  |
| 2025 |  | VGGT4D |[VGGT4D: Mining Motion Cues in Visual Geometry Transformers for 4D Scene Reconstruction](https://arxiv.org/abs/2511.19971)     | [Project](https://3dagentworld.github.io/vggt4d/) | [GitHub](https://github.com/3DAgentWorld/VGGT4D) |
| 2025 |  | 4D-VGGT |[4D-VGGT: A General Foundation Model with SpatioTemporal Awareness for Dynamic Scene Geometry Estimation](https://arxiv.org/abs/2511.18416)     |  |  |
| 2025 |  | Any4D |[Any4D: Unified Feed-Forward Metric 4D Reconstruction](https://arxiv.org/abs/2512.10935)     | [Project](https://any-4d.github.io/) | [GitHub](https://github.com/Any-4D/Any4D) |
| 2025 |  | D2GSLAM |[D2GSLAM: 4D Dynamic Gaussian Splatting SLAM](https://arxiv.org/abs/2512.09411)     |  | |
| 2025 |  | Play4D |[Play4D: Accelerated and Interactive Free-viewpoint Video Streaming for Virtual Reality and Light Field Displays](https://research.nvidia.com/labs/amri/projects/play4d/media/pdf/play4d.pdf)     | [Project](https://research.nvidia.com/labs/amri/projects/play4d/) | |
| 2025 | Siggraph Asia  |  |[Prior-Enhanced Gaussian Splatting for Dynamic Scene Reconstruction from Casual Video](https://dl.acm.org/doi/10.1145/3757377.3763910)     | [Project](https://priorenhancedgaussian.github.io/) | |
| 2025 |  | MoRel |[MoRel: Long-Range Flicker-Free 4D Motion Modeling via Anchor Relay-based Bidirectional Blending with Hierarchical Densification](https://arxiv.org/abs/2512.09270)     | [Project](https://cmlab-korea.github.io/MoRel/) | [GitHub](https://github.com/CMLab-Korea/MoRel-arXiv) |
| 2026 |  | UniSH |[UniSH: Unifying Scene and Human Reconstruction in a Feed-Forward Pass](https://arxiv.org/abs/2601.01222)     | [Project](https://murphylmf.github.io/UniSH/) | [GitHub](https://github.com/murphylmf/UniSH) |
| 2026 |  | V-DPM |[V-DPM: 4D Video Reconstruction with Dynamic Point Maps](https://arxiv.org/abs/2601.09499)     | [Project](https://www.robots.ox.ac.uk/~vgg/research/vdpm/) | [GitHub](https://github.com/eldar/vdpm) |
| 2026 |  | Flow4R |[Flow4R: Unifying 4D Reconstruction and Tracking with Scene Flow](https://arxiv.org/abs/2602.14021)     | [Project](https://shenhanqian.github.io/flow4r) |  |
| 2026 |  |  |[Grow with the Flow: 4D Reconstruction of Growing Plants with Gaussian Flow Fields](https://arxiv.org/abs/2602.08958)     | [Project](https://weihanluo.ca/growflow/) | [GitHub](https://github.com/weihan1/growflow) |
| 2026 |  | LoGeR |[LoGeR: Long-Context Geometric Reconstruction with Hybrid Memory](https://arxiv.org/abs/2603.03269)     | [Project](https://loger-project.github.io/) | [GitHub](https://github.com/Junyi42/LoGeR) |
| 2026 |  | FILT3R |[FILT3R: Latent State Adaptive Kalman Filter for Streaming 3D Reconstruction](https://arxiv.org/abs/2603.18493)     |  | [GitHub](https://github.com/jinotter3/FILT3R) |
| 2026 |  | VGGT-World |[VGGT-World: Transforming VGGT into an Autoregressive Geometry World Model](https://arxiv.org/abs/2603.12655)     |  |  |
| 2026 | ICLR | PAGE-4D | [PAGE-4D: Disentangled Pose and Geometry Estimation for 4D Perception](https://arxiv.org/abs/2510.17568)     | [Project](https://page4d.github.io/) | [GitHub](https://github.com/kaichen-z/PAGE4D) |
| 2026 |  | CAM3R | [CAM3R: Camera-Agnostic Model for 3D Reconstruction](https://arxiv.org/abs/2603.22631)     | [Project](https://nam1410.github.io/cam3r/) |  |
| 2026 | CVPR | 4C4D | [4C4D: 4 Camera 4D Gaussian Splatting](https://arxiv.org/abs/2604.04063)     | [Project](https://junshengzhou.github.io/4C4D/) | [GitHub](https://github.com/yangzf-1023/4C4D) |
| 2026 |  | TRiGS | [TRiGS: Temporal Rigid-Body Motion for Scalable 4D Gaussian Splatting](https://arxiv.org/abs/2604.00538)     | [Project](https://wwwjjn.github.io/TRiGS-project_page/) |  |
| 2026 | CVPR | Vista4D | [Vista4D: Video Reshooting with 4D Point Clouds](https://arxiv.org/abs/2604.21915)     | [Project](https://eyeline-labs.github.io/Vista4D/) | [GitHub](https://github.com/Eyeline-Labs/Vista4D) |
| 2026 | CVPR | Flow4DGS-SLAM | [Flow4DGS-SLAM: Optical Flow-Guided 4D Gaussian Splatting SLAM](https://arxiv.org/abs/2604.22339)     | [Project](https://eyeline-labs.github.io/Vista4D/) | [GitHub](https://github.com/Eyeline-Labs/Vista4D) |
| 2026 |  |  | [Robust 4D Visual Geometry Transformer with Uncertainty-Aware Priors](https://arxiv.org/abs/2604.09366)     |  |  |
| 2026 |  | NoPo4D | [No Pose, No Problem in 4D: Feed-Forward Dynamic Gaussians from Unposed Multi-View Videos](https://arxiv.org/abs/2605.22190)     | [Project](https://bralani.github.io/nopo4d_html/) | [GitHub](https://github.com/bralani/NoPo4D) |
| 2026 | CVPR | VGGT-Ω | [VGGT-Ω](https://arxiv.org/abs/2605.15195)     | [Project](https://vggt-omega.github.io/) | [GitHub](https://github.com/facebookresearch/vggt-omega) |
| 2026 | CVPR | NeuROK | [NeuROK: Generative 4D Neural Object Kinematics](https://arxiv.org/abs/2605.30347)     | [Project](https://chen-geng.com/neurok) |  |
| 2026 |  | IGGT4D | [IGGT4D: Streaming 4D Instance-Grounded Geometry Transformer](https://arxiv.org/abs/2607.19228)     | [Project](https://iggt4d.github.io/) | [GitHub](https://github.com/HorizonRobotics/IGGT4D) |
| 2026 |  |  | [Beyond Pixels: From Video Priors to 4D Worlds](https://arxiv.org/abs/2608.10744)     | [Project](https://hayd-zju.github.io/Beyond-Pixels/) | [GitHub](https://github.com/hayd-zju/Beyond-Pixels) |
| 2026 | ECCV | MAGiSt3R | [MAGiSt3R: Multi-Agent Feed-forward 3D Reconstruction from Monocular RGB Videos](https://arxiv.org/abs/2607.15211)     | [Project](https://zorangong.github.io/magist3r_page/) | |
| 2026 | ECCV | OmniX | [OmniX: Any-view and Any-time 4D Reconstruction via Feed-forward Trajectory Fields](https://arxiv.org/abs/2607.10840)     | [Project](https://omnix4d.github.io/) | [GitHub](https://github.com/yanqinJiang/OmniX) |
| 2026 |  | ATGS | [ATGS: Anchored Temporal Gaussian Splatting for Long Volumetric Video Representation](https://arxiv.org/abs/2608.30184)     | [Project](https://wujh2001.github.io/ATGS/) | [GitHub](https://github.com/WuJH2001/ATGS) |



---

### Human-centric dynamic modeling - SMPL


| Year | Venue | Acronym | Paper | Project | GitHub |
|------|-------|---------|-------|---------|-------------|
| 2015 | TOG | SMPL | [Smpl: A skinned multi-person linear model](https://dl.acm.org/doi/10.1145/2816795.2818013)     | [Project](https://smpl.is.tue.mpg.de/)  |  |
| 2016 | ECCV | SMPLify | [Keep it SMPL: Automatic Estimation of 3D Human Pose and Shape from a Single Image](https://arxiv.org/abs/1607.08128)     | [Project](https://smplify.is.tue.mpg.de/)  | [GitHub](https://github.com/vchoutas/smplify-x) |
| 2018 | CVPR | HMR | [End-to-end Recovery of Human Shape and Pose](https://arxiv.org/abs/1712.06584)     | [Project](https://akanazawa.github.io/hmr/)  | [GitHub](https://github.com/akanazawa/hmr)  |
| 2018 | CVPR | | [Learning to Estimate 3D Human Pose and Shape from a Single Color Image](https://arxiv.org/abs/1805.04092)     |   | |
| 2019 | CVPR | GraphCMR | [Convolutional Mesh Regression for Single-Image Human Shape Reconstruction](https://arxiv.org/abs/1905.03244)     | [Project](https://www.nikoskolot.com/projects/cmr/)  | [GitHub](https://github.com/nkolot/GraphCMR)  |
| 2019 | CVPR | SMPL-X | [Expressive Body Capture: 3D Hands, Face, and Body from a Single Image](https://arxiv.org/abs/1904.05866)     | [Project](https://smpl-x.is.tue.mpg.de/)  | [GitHub](https://github.com/vchoutas/smplify-x)  |
| 2019 | CVPR | HoloPose | [HoloPose: Holistic 3D Human Reconstruction In-The-Wild](https://openaccess.thecvf.com/content_CVPR_2019/papers/Guler_HoloPose_Holistic_3D_Human_Reconstruction_In-The-Wild_CVPR_2019_paper.pdf)     |   |  |
| 2019 | CVPR | | [Learning 3D Human Dynamics from Video](https://arxiv.org/abs/1812.01601)     | [Project](https://akanazawa.github.io/human_dynamics/)  | [GitHub](https://github.com/akanazawa/human_dynamics)  |
| 2019 | ICCV | SPIN | [Learning to Reconstruct 3D Human Pose and Shape via Model-fitting in the Loop](https://arxiv.org/abs/1909.12828)     | [Project](https://www.nikoskolot.com/projects/spin/)  | [GitHub](https://github.com/nkolot/SPIN)  |
| 2019 | ICCV | DenseRaC | [DenseRaC: Joint 3D Pose and Shape Estimation by Dense Render-and-Compare](https://arxiv.org/abs/1910.00116)     |   |   |
| 2019 | MM | DaNet | [DaNet: Decompose-and-aggregate Network for 3D Human Shape and Pose Estimation](https://zhanghongwen.cn/pdf/acmmm19DaNet.pdf)     |   |   |
| 2019 | NeurIPS | | [Sim2real transfer learning for 3D human pose estimation: motion to the rescue](https://arxiv.org/abs/1907.02499)     |   |   |
| 2020 | CVPR | DecoMR | [3D Human Mesh Regression with Dense Correspondence](https://arxiv.org/pdf/2006.05734)     |  | [GitHub](https://github.com/zengwang430521/DecoMR?tab=readme-ov-file)  |
| 2020 | CVPR | VIBE | [VIBE: Video Inference for Human Body Pose and Shape Estimation](https://arxiv.org/abs/1912.05656)     |  | [GitHub](https://github.com/mkocabas/VIBE)  |
| 2020 | TOG | PhysCap | [PhysCap: Physically Plausible Monocular 3D Motion Capture in Real Time](https://arxiv.org/abs/2008.08880)     | [Project](https://vcai.mpi-inf.mpg.de/projects/PhysCap/)  | [GitHub](https://github.com/soshishimada/PhysCap_demo_release)  |
| 2020 | ECCV | | [Human Body Model Fitting by Learned Gradient Descent](https://arxiv.org/abs/2008.08474)     |  | [GitHub](https://github.com/InpatientJam/Learned-Gradient-Descent)  |
| 2020 | ECCV | HKMR | [Hierarchical Kinematic Human Mesh Recovery](https://arxiv.org/abs/2003.04232)     |  |  |
| 2020 | ECCV | I2L-MeshNet | [I2L-MeshNet: Image-to-Lixel Prediction Network for Accurate 3D Human Pose and Mesh Estimation from a Single RGB Image](https://arxiv.org/abs/2008.03713)     |  | [GitHub](https://github.com/mks0601/I2L-MeshNet_RELEASE)  |
| 2021 | CVPR | METRO | [End-to-End Human Pose and Mesh Reconstruction with Transformers](https://arxiv.org/abs/2012.09760)     |  | [GitHub](https://github.com/microsoft/MeshTransformer)  |
| 2021 | CVPR | HybrIK | [HybrIK: A Hybrid Analytical-Neural Inverse Kinematics Solution for 3D Human Pose and Shape Estimation](https://arxiv.org/abs/2011.14672)     | [Project](https://jeffli.site/HybrIK/) | [GitHub](https://github.com/jeffffffli/HybrIK)  |
| 2021 | ICCV | MAED | [Encoder-decoder with Multi-level Attention for 3D Human Shape and Pose Estimation](https://arxiv.org/abs/2109.02303)     |  | [GitHub](https://github.com/ziniuwan/maed)  |
| 2021 | ICCV | SPEC | [SPEC: Seeing People in the Wild with an Estimated Camera](https://arxiv.org/abs/2110.00620)     | [Project](https://spec.is.tue.mpg.de/)  | [GitHub](https://github.com/mkocabas/SPEC)  |
| 2021 | ICCV | PyMAF | [PyMAF: 3D Human Pose and Shape Regression with Pyramidal Mesh Alignment Feedback Loop](https://arxiv.org/abs/2103.16507)     | [Project](https://zhanghongwen.cn/pymaf/)  | [GitHub](https://github.com/HongwenZhang/PyMAF)  |
| 2021 | ICCV | HuMoR | [HuMoR: 3D Human Motion Model for Robust Pose Estimation](https://arxiv.org/abs/2105.04668)     | [Project](https://geometry.stanford.edu/projects/humor/) | [GitHub](https://github.com/davrempe/humor)  |
| 2021 | ICCV | PARE | [PARE: Part Attention Regressor for 3D Human Body Estimation](https://arxiv.org/abs/2104.08527)     | [Project](https://pare.is.tue.mpg.de/)  | [GitHub](https://github.com/mkocabas/PARE)  |
| 2022 | CVPR | GLAMR | [GLAMR: Global Occlusion-Aware Human Mesh Recovery with Dynamic Cameras](https://arxiv.org/abs/2112.01524)     | [Project](https://nvlabs.github.io/GLAMR/)  | [GitHub](https://github.com/NVlabs/GLAMR)  |
| 2022 | ECCV | CLIFF | [CLIFF: Carrying Location Information in Full Frames into Human Pose and Shape Estimation](https://arxiv.org/abs/2208.00571)     |  | [GitHub](https://github.com/huawei-noah/noah-research/tree/master/CLIFF)  |
| 2022 | ECCV | D&D | [D&D: Learning Human Dynamics from Dynamic Camera](https://arxiv.org/abs/2209.08790)     | | [GitHub](https://github.com/jeffffffli/DnD)  |
| 2023 | TPAMI | PyMAF-X | [PyMAF-X: Towards Well-aligned Full-body Model Regression from Monocular Images](https://arxiv.org/abs/2207.06400)     | [Project](https://www.liuyebin.com/pymaf-x/)  | [GitHub](https://github.com/HongwenZhang/PyMAF-X)  |
| 2023 | CVPR | TRACE | [TRACE: 5D Temporal Regression of Avatars with Dynamic Cameras in 3D Environments](https://arxiv.org/abs/2306.02850)     | [Project](https://www.yusun.work/TRACE/TRACE.html)  | [GitHub](https://github.com/Arthur151/ROMP)  |
| 2023 | CVPR | SLAHMR | [Decoupling Human and Camera Motion from Videos in the Wild](https://arxiv.org/abs/2302.12827)     | [Project](https://vye16.github.io/slahmr/)  | [GitHub](https://github.com/vye16/slahmr)  |
| 2023 | CVPR | IPMAN | [3D Human Pose Estimation via Intuitive Physics](https://arxiv.org/abs/2303.18246)     | [Project](https://ipman.is.tue.mpg.de/)  | [GitHub](https://github.com/sha2nkt/ipman-r)  |
| 2023 | CVPR | NIKI | [NIKI: Neural Inverse Kinematics with Invertible Neural Networks for 3D Human Pose and Shape Estimation](https://arxiv.org/abs/2305.08590)     | | [GitHub](https://github.com/jeffffffli/NIKI)
| 2023 | ICCV | HMR2.0 | [Humans in 4D: Reconstructing and Tracking Humans with Transformers](https://arxiv.org/abs/2305.20091)     | [Project](https://shubham-goel.github.io/4dhumans/)  | [GitHub](https://github.com/shubham-goel/4D-Humans)  |
| 2023 | NeurIPS | SMPLer-X | [SMPLer-X: Scaling Up Expressive Human Pose and Shape Estimation](https://arxiv.org/abs/2309.17448)     | [Project](https://caizhongang.com/projects/SMPLer-X/)  | [GitHub](https://github.com/SMPLCap/SMPLer-X)  |
| 2024 | CVPR | TokenHMR | [TokenHMR: Advancing Human Mesh Recovery with a Tokenized Pose Representation](https://arxiv.org/abs/2404.16752)     | [Project](https://tokenhmr.is.tue.mpg.de/)  | [GitHub](https://github.com/saidwivedi/TokenHMR)  
| 2024 | CVPR | WHAM | [WHAM: Reconstructing World-grounded Humans with Accurate 3D Motion](https://arxiv.org/abs/2312.07531)     | [Project](https://wham.is.tue.mpg.de/)  | [GitHub](https://github.com/yohanshin/WHAM)  
| 2024 | ECCV | TRAM | [TRAM: Global Trajectory and Motion of 3D Humans from in-the-wild Videos](https://arxiv.org/abs/2403.17346)     | [Project](https://yufu-wang.github.io/tram4d/)  | [GitHub](https://github.com/yufu-wang/tram)
| 2024 | ECCV | COIN | [COIN: Control-Inpainting Diffusion Prior for Human and Camera Motion Estimatio](https://arxiv.org/abs/2408.16426)     | [Project](https://nvlabs.github.io/COIN/)  |
| 2024 | NeurIPS | NLF | [Neural Localizer Fields for Continuous 3D Human Pose and Shape Estimation](https://arxiv.org/abs/2407.07532)     | [Project](https://istvansarandi.com/nlf/)  | [GitHub](https://github.com/isarandi/nlf)  |
| 2024 | Siggraph Asia | GVHMR | [World-Grounded Human Motion Recovery via Gravity-View Coordinates](https://arxiv.org/abs/2409.06662)     | [Project](https://zju3dv.github.io/gvhmr/)  | [GitHub](https://github.com/zju3dv/GVHMR)  |
| 2025 | 3DV | CameraHMR | [CameraHMR: Aligning People with Perspective](https://arxiv.org/abs/2411.08128)     | [Project](https://camerahmr.is.tue.mpg.de/)  | [GitHub](https://github.com/pixelite1201/CameraHMR/) |
| 2025 | AAAI | GenHMR | [GenHMR: Generative Human Mesh Recovery](https://arxiv.org/abs/2412.14444)     | [Project](https://m-usamasaleem.github.io/publication/GenHMR/GenHMR.html)  |  |
| 2025 | ICLR | CoMotion | [CoMotion: Concurrent Multi-person 3D Motion](https://arxiv.org/abs/2504.12186)     | | [GitHub](https://github.com/apple/ml-comotion) |
| 2025 | CVPR | BLADE | [BLADE: Single-view Body Mesh Learning through Accurate Depth Estimation](https://arxiv.org/abs/2412.08640)     | [Project](https://research.nvidia.com/labs/amri/projects/blade/)  |  |
| 2025 | CVPR | HSMR | [Reconstructing Humans with a Biomechanically Accurate Skeleton](https://arxiv.org/abs/2503.21751)     | [Project](https://isshikihugh.github.io/HSMR/)  | [GitHub](https://github.com/IsshikiHugh/HSMR) |
| 2025 | ICCV | GENMO | [GENMO: A GENarlist Model for Human MOtion](https://arxiv.org/abs/2505.01425)     | [Project](https://research.nvidia.com/labs/dair/genmo/)  |  |
| 2025 |  | FastHMR | [FastHMR: Accelerating Human Mesh Recovery via Token and Layer Merging with Diffusion Decoding](https://arxiv.org/abs/2510.10868)     | [Project](https://soroushmehraban.github.io/FastHMR/)  | [GitHub](https://github.com/TaatiTeam/FastHMR/) |
| 2025 | WACV | SkelSplat | [SkelSplat: Robust Multi-view 3D Human Pose Estimation with Differentiable Gaussian Rendering](https://arxiv.org/abs/2511.08294)     | [Project](https://skelsplat.github.io/)  | [GitHub](https://github.com/laurabragagnolo/SkelSplat) |
| 2025 |  | SAM 3D | [SAM 3D: 3Dfy Anything in Images](https://arxiv.org/abs/2511.16624)     | [Project](https://ai.meta.com/sam3d/)  | [GitHub](https://github.com/facebookresearch/sam-3d-objects) |
| 2026 | CVPR | AvatarPointillist | [AvatarPointillist: AutoRegressive 4D Gaussian Avatarization](https://arxiv.org/abs/2604.04787)     | [Project](https://kumapowerliu.github.io/AvatarPointillist/)  | [GitHub](https://github.com/KumapowerLIU/AvatarPointillist) |
| 2026 | | SAM 3D Body | [SAM 3D Body: Robust Full-Body Human Mesh Recovery](https://arxiv.org/abs/2602.15989)     | [Project](https://ai.meta.com/blog/sam-3d/)  | [GitHub](https://github.com/facebookresearch/sam-3d-body) |

---

### Human-centric dynamic modeling - Egocentric


| Year | Venue | Acronym | Paper | Project | GitHub |
|------|-------|---------|-------|---------|-------------|
| 2022 | ICCV | Ego-Fusion | [EPIC-Fusion: Audio-Visual Temporal Binding for Egocentric Action Recognition](https://arxiv.org/abs/1908.08498)     |[Project](https://ekazakos.github.io/TBN/) | [GitHub](https://github.com/ekazakos/temporal-binding-network) |
| 2022 | ECCV | AvatarPoser | [Avatarposer: Articulated full-body pose tracking from sparse motion sensing](https://arxiv.org/abs/2207.13784)     |[Project](https://siplab.org/projects/AvatarPoser) | [GitHub](https://github.com/eth-siplab/AvatarPoser) |
| 2022 | NeurIPS | Epic-Kitchens | [EPIC-KITCHENS VISOR Benchmark: VIdeo Segmentations and Object Relations](https://arxiv.org/abs/2209.13064)     |[Project](https://epic-kitchens.github.io/VISOR/) | |
| 2023 | CVPR | EgoEgo | [Ego-Body Pose Estimation via Ego-Head Pose Estimation](https://arxiv.org/abs/2212.04636)     | [Project](https://lijiaman.github.io/projects/egoego/)  | [GitHub](https://github.com/lijiaman/egoego_release) |
| 2023 | CVPR | BoDiffusion | [BoDiffusion: Diffusing Sparse Observations for Full-Body Human Motion Synthesis](https://arxiv.org/abs/2304.11118)     |  | [GitHub](https://github.com/BCV-Uniandes/BoDiffusion) |
| 2023 | CVPR | SeceneEgo | [Scene-aware egocentric 3d human pose estimation](https://arxiv.org/abs/2212.11684)     |  | [GitHub](https://github.com/jianwang-mpi/SceneEgo) |
| 2023 | CVPR | AGRoL | [Avatars Grow Legs: Generating Smooth Human Motion from Sparse Tracking Inputs with Diffusion Model](https://arxiv.org/abs/2304.08577)     | [Project](https://dulucas.github.io/agrol/)  | [GitHub](https://github.com/facebookresearch/AGRoL) |
| 2023 | NeurIPS | Epic Fields | [EPIC Fields: Marrying 3D Geometry and Video Understanding](https://arxiv.org/abs/2306.08731)     | [Project](https://epic-kitchens.github.io/epic-fields/)  | [GitHub](https://github.com/epic-kitchens/epic-Fields-code) |
| 2024 | ECCV | EgoPoser | [EgoPoser: Robust Real-Time Egocentric Pose Estimation from Sparse and Intermittent Observations Everywhere](https://arxiv.org/abs/2308.06493)     |[Project](https://siplab.org/projects/EgoPoser) | [GitHub](https://github.com/eth-siplab/EgoPoser) |
| 2024 | ECCV | MANIKIN | [MANIKIN: Biomechanically Accurate Neural Inverse Kinematics for Human Motion Estimation](https://static.siplab.org/papers/eccv2024-manikin.pdf)     |[Project](https://siplab.org/projects/MANIKIN) |  |
| 2024 | ECCV | AMEGO | [AMEGO: Active Memory from long EGOcentric videos](https://arxiv.org/abs/2409.10917)     |[Project](https://gabrielegoletto.github.io/AMEGO/) | [GitHub](https://github.com/gabrielegoletto/AMEGO) |
| 2024 | CVPR | EgoWholeBody | [Egocentric Whole-Body Motion Capture with FisheyeViT and Diffusion-Based Motion Refinement](https://arxiv.org/abs/2311.16495)     |  | [GitHub](https://github.com/jianwang-mpi/egowholemocap) |
| 2024 | CVPR | EventEgo3D | [EventEgo3D: 3D Human Motion Capture from Egocentric Event Streams](https://arxiv.org/abs/2404.08640)     | [Project](https://4dqv.mpi-inf.mpg.de/EventEgo3D/) | [GitHub](https://github.com/Chris10M/EventEgo3D) |
| 2024 | CVPR | HMD-Poser | [HMD-Poser: On-Device Real-time Human Motion Tracking from Scalable Sparse Observations](https://arxiv.org/abs/2403.03561)     | [Project](https://pico-ai-team.github.io/hmd-poser) | [GitHub](https://github.com/Pico-AI-Team/HMD-Poser) |
| 2024 | arXiv | HOI-Ref | [HOI-Ref: Hand-Object Interaction Referral in Egocentric Vision](https://arxiv.org/abs/2404.09933)    | [Project](https://sid2697.github.io/hoi-ref/) | [GitHub](https://github.com/Sid2697/HOI-Ref) |
| 2025 | 3DV | HMD$`^2`$ | [HMD$`^2`$: Environment-aware Motion Generation from Single Egocentric Head-Mounted Device](https://arxiv.org/abs/2409.13426)     | [Project](https://hmdsquared.github.io/) | |
| 2025 | 3DV | OSNOM | [Spatial Cognition from Egocentric Video: Out of Sight, Not Out of Mind](https://arxiv.org/abs/2404.05072)     | [Project](https://dimadamen.github.io/OSNOM/) | [GitHub](https://github.com/Chiaraplizz/OSNOM) |
| 2025 | IJCV | EventEgo3D++ | [EventEgo3D++: 3D Human Motion Capture from a Head Mounted Event Camera](https://arxiv.org/abs/2502.07869)     | [Project](https://eventego3d.mpi-inf.mpg.de/)  | [GitHub](https://github.com/Chris10M/EventEgo3D_plus_plus) |
| 2025 | CVPR | EgoLM | [Egolm: Multi-modal language model of egocentric motions](https://arxiv.org/pdf/2409.18127)     | [Project](https://hongfz16.github.io/projects/EgoLM)  |  |
| 2025 | CVPR | EgoAllo | [Estimating Body and Hand Motion in an Ego-sensed World](https://arxiv.org/abs/2410.03665)     | [Project](https://egoallo.github.io/)  | [GitHub](https://github.com/brentyi/egoallo)  |
| 2025 | CVPR | Ego4o | [Ego4o: Egocentric Human Motion Capture and Understanding from Multi-Modal Input](https://arxiv.org/abs/2504.08449)     | [Project](https://jianwang-mpi.github.io/ego4o/)  | |
| 2025 | CVPR | FRAME | [FRAME: Floor-aligned Representation for Avatar Motion from Egocentric Video](https://arxiv.org/abs/2503.23094)     | [Project](https://vcai.mpi-inf.mpg.de/projects/FRAME/)  | [GitHub](https://github.com/abcamiletto/frame) |
| 2025 | arXiv | EgoH4 | [The Invisible EgoHand: 3D Hand Forecasting through EgoBody Pose Estimation](https://arxiv.org/abs/2504.08654)     | [Project](https://masashi-hatano.github.io/EgoH4/)  | [GitHub](https://github.com/masashi-hatano/EgoH4) |
| 2025 | ICCV | UniEgoMotion | [UniEgoMotion: A Unified Model for Egocentric Motion Reconstruction, Forecasting, and Generation](https://arxiv.org/abs/2508.01126)     | [Project](https://chaitanya100100.github.io/UniEgoMotion/)  | [GitHub](https://github.com/chaitanya100100/UniEgoMotion) |
| 2025 | ICCVW | EgoInstruct | [EgoInstruct: An Egocentric Video Dataset of Face-to-face Instructional Interactions with Multi-modal LLM Benchmarking](https://arxiv.org/abs/2509.22019)     |  |  |
| 2025 | | EgoTwin | [EgoTwin: Dreaming Body and View in First Person](https://arxiv.org/abs/2508.13013)     | [Project](https://egotwin.pages.dev/) |  |


---

### Human-centric dynamic modeling - Appearance-rich


| Year | Venue | Acronym | Paper | Project | GitHub |
|------|-------|---------|-------|---------|-------------|
| 2018 | TOG | MonoPerfCap | [MonoPerfCap: Human Performance Capture from Monocular Video](https://arxiv.org/abs/1708.02136)     | | |
| 2018 | CVPR | VideoAvatars | [Video Based Reconstruction of 3D People Models](https://arxiv.org/abs/1803.04758)     | | [GitHub](https://github.com/thmoa/videoavatars) |
| 2018 | TOG | LiveCap | [LiveCap: Real-time Human Performance Capture from Monocular Video](https://arxiv.org/abs/1810.02648)     | |  |
| 2021 | 3DV |  | [Human Performance Capture from Monocular Video in the Wild](https://arxiv.org/abs/2111.14672)     | [Project](https://ait.ethz.ch/human-performance-capture) | [GitHub](https://github.com/MoyGcc/hpcwild) |
| 2021 | NeurIPS | A-NeRF | [A-NeRF: Articulated Neural Radiance Fields for Learning Human Shape, Appearance, and Pose](https://arxiv.org/abs/2102.06199)     | [Project](https://lemonatsu.github.io/anerf/) | [GitHub](https://github.com/LemonATsu/A-NeRF) |
| 2021 | NeurIPS | ViSER | [ViSER: Video-Specific Surface Embeddings for Articulated 3D Shape Reconstruction](https://openreview.net/forum?id=-JJy-Hw8TFB)     | [Project](https://viser-shape.github.io/) | [GitHub](https://github.com/gengshan-y/viser) |
| 2022 | CVPR | SelfRecon | [SelfRecon: Self Reconstruction Your Digital Avatar from Monocular Video](https://arxiv.org/abs/2201.12792)     | [Project](https://jby1993.github.io/SelfRecon/) | [GitHub](https://github.com/jby1993/SelfReconCode) |
| 2022 | ECCV | DANBO | [DANBO: Disentangled Articulated Neural Body Representations via Graph Neural Networks](https://arxiv.org/abs/2205.01666)     | [Project](https://lemonatsu.github.io/danbo/) | [GitHub](https://github.com/LemonATsu/DANBO-pytorch) |
| 2022 | ECCV | AvatarPoser | [Avatarposer: Articulated full-body pose tracking from sparse motion sensing](https://arxiv.org/abs/2207.13784)     | | [GitHub](https://github.com/eth-siplab/AvatarPoser) |
| 2022 | NeurIPS | FOF | [FOF: Learning Fourier Occupancy Field for Monocular Real-time Human Reconstruction](https://arxiv.org/abs/2206.02194)     | [Project](https://cic.tju.edu.cn/faculty/likun/projects/FOFX/index.html) | [GitHub](https://github.com/fengq1a0/FOF) |
| 2023 | CVPR | Vid2Avatar | [Vid2Avatar: 3D Avatar Reconstruction from Videos in the Wild via Self-supervised Scene Decomposition](https://arxiv.org/abs/2302.11566)     | [Project](https://moygcc.github.io/vid2avatar/) | [GitHub](https://github.com/MoyGcc/vid2avatar) |
| 2024 | CVPR | HUGS  | [HUGS: Human Gaussian Splats](https://arxiv.org/abs/2311.17910)     | [Project](https://machinelearning.apple.com/research/hugs)  | [GitHub](https://github.com/apple/ml-hugs)  |
| 2024 | CVPR | GaussianAvatar  | [GaussianAvatar: Towards Realistic Human Avatar Modeling from a Single Video via Animatable 3D Gaussians](https://arxiv.org/abs/2312.02134)     | [Project](https://huliangxiao.github.io/GaussianAvatar)  | [GitHub](https://github.com/aipixel/GaussianAvatar)  |
| 2024 | CVPR | Animatable Gaussians  | [Animatable Gaussians: Learning Pose-dependent Gaussian Maps for High-fidelity Human Avatar Modeling](https://arxiv.org/pdf/2311.16096)     | [Project](https://animatable-gaussians.github.io/)  | [GitHub](https://github.com/lizhe00/AnimatableGaussians?tab=readme-ov-file)  |
| 2024 | CVPR | GPS-Gaussian  | [GPS-Gaussian: Generalizable Pixel-wise 3D Gaussian Splatting for Real-time Human Novel View Synthesis](https://arxiv.org/abs/2312.02155)     | [Project](https://shunyuanzheng.github.io/GPS-Gaussian)  | [GitHub](https://github.com/aipixel/GPS-Gaussian)  |
| 2024 | CVPR | 3DGS-Avatar  | [3DGS-Avatar: Animatable Avatars via Deformable 3D Gaussian Splatting](https://arxiv.org/abs/2312.09228)     | [Project](https://neuralbodies.github.io/3DGS-Avatar/)  | [GitHub](https://github.com/mikeqzy/3dgs-avatar-release)  |
| 2025 | CVPR | GauSTAR  | [GauSTAR: Gaussian Surface Tracking and Reconstruction](https://arxiv.org/abs/2501.10283)     | [Project](https://eth-ait.github.io/GauSTAR/) | [GitHub](https://github.com/eth-ait/GauSTAR) |
| 2025 | Siggraph Asia |  | [Detail Enhanced Gaussian Splatting for Large-Scale Volumetric Capture](https://eyeline-labs.github.io/DEGS/degs_static/pdfs/DEGS.pdf)     | [Project](https://eyeline-labs.github.io/DEGS/) | [GitHub](https://github.com/eth-ait/GauSTAR) |
| 2025 |  | AHA | [AHA! Animating Human Avatars in Diverse Scenes with Gaussian Splatting](https://arxiv.org/abs/2511.09827)     |  |  |
| 2025 | IROS | STG-Avatar | [STG-Avatar: Animatable Human Avatars via Spacetime Gaussian](https://arxiv.org/abs/2510.22140)     |  | [GitHub](https://github.com/jiangguangan/STG-Avatar) |
| 2026 | TVCG | VRGaussianAvatar | [VRGaussianAvatar: Integrating 3D Gaussian Avatars into VR](https://arxiv.org/abs/2602.01674)     | [Project](https://vrgaussianavatar.github.io/) | [GitHub](https://github.com/hailsong/VRGaussianAvatar) |
| 2026 | CVPR | MATCH | [Feed-forward Gaussian Registration for Head Avatar Creation and Editing](https://arxiv.org/abs/2603.15811)     | [Project](https://malteprinzler.github.io/projects/match/) |  |
| 2026 |  | D-Rex | [D-Rex : Diffusion Rendering for Relightable Expressive Avatars](https://arxiv.org/abs/2604.27871)     | [Project](https://vcai.mpi-inf.mpg.de/projects/DRex/) |  |


## Level 4 -- Interaction among scene components

### SMPL-based human-centric interaction - HOI

| Year | Venue | Acronym | Paper | Project | GitHub |
|------|-------|---------|-------|---------|-------------|
| 2016 | TOG | PiGraphs | [PiGraphs: learning interaction snapshots from observations](https://dl.acm.org/doi/10.1145/2897824.2925867)     | [Project](http://graphics.stanford.edu/projects/pigraphs/) | [GitHub](https://github.com/msavva/pigraphs) |
| 2020 | ECCV | PHOSA | [Perceiving 3D Human-Object Spatial Arrangements from a Single Image in the Wild](https://arxiv.org/abs/2007.15649)     | [Project](https://jasonyzhang.com/phosa/) | [GitHub](https://github.com/facebookresearch/phosa) |
| 2021 | arXiv | D3D-HOI | [3d-hoi: Dynamic 3d human-object interactions from videos](https://arxiv.org/abs/2108.08420)     | | [GitHub](https://github.com/facebookresearch/d3d-hoi) |
| 2021 | CVPR | GraviCap | [Gravity-Aware Monocular 3D Human-Object Reconstruction](https://arxiv.org/abs/2108.08844)     | [Project](https://4dqv.mpi-inf.mpg.de/GraviCap/) | [GitHub](https://github.com/rishabhdabral/gravicap) |
| 2022 | CVPR | BEHAVE | [BEHAVE: Dataset and Method for Tracking Human Object Interactions](https://arxiv.org/abs/2204.06950)     | [Project](https://virtualhumans.mpi-inf.mpg.de/behave/) | [GitHub](https://github.com/xiexh20/behave-dataset) |
| 2022 | ECCV | CHORE | [CHORE: Contact, Human and Object REconstruction from a single RGB image](https://arxiv.org/abs/2204.02445)     | [Project](https://virtualhumans.mpi-inf.mpg.de/chore/) | [GitHub](https://github.com/xiexh20/CHORE) |
| 2023 | ICCV | CHAIRS | [Full-Body Articulated Human-Object Interaction](https://arxiv.org/abs/2212.10621)     | [Project](https://yzhu.io/publication/hoi2023iccv/) | [GitHub](https://github.com/jnnan/chairs) |
| 2023 | IJCAI | StackFLOW | [StackFLOW: Monocular Human-Object Reconstruction by Stacked Normalizing Flow with Offset](https://arxiv.org/abs/2407.20545)     | [Project](https://huochf.github.io/StackFLOW/) | [GitHub](https://github.com/huochf/StackFLOW) |
| 2023 | CVPR | VisTracker | [Visibility Aware Human-Object Interaction Tracking from Single RGB Camera](https://arxiv.org/abs/2303.16479)     | [Project](https://virtualhumans.mpi-inf.mpg.de/VisTracker/) | [GitHub](https://github.com/xiexh20/VisTracker) |
| 2024 | IJCV | InterCap | [InterCap: Joint Markerless 3D Tracking of Humans and Objects in Interaction](https://arxiv.org/abs/2209.12354)     | [Project](https://intercap.is.tue.mpg.de/) | [GitHub](https://github.com/YinghaoHuang91/InterCap/tree/master) |
| 2024 | MM | WildHOI | [Monocular Human-Object Reconstruction in the Wild](https://arxiv.org/abs/2407.20566)     | [Project](https://huochf.github.io/WildHOI/) | [GitHub](https://github.com/huochf/WildHOI) |
| 2024 | CVPR | I'M HOI | [I'M HOI: Inertia-aware Monocular Capture of 3D Human-Object Interactions](https://arxiv.org/abs/2312.08869)     | [Project](https://afterjourney00.github.io/IM-HOI.github.io/) | [GitHub](https://github.com/AfterJourney00/IMHD-Dataset) |
| 2024 | CVPR | HDM | [Template Free Reconstruction of Human-object Interaction with Procedural Interaction Generation](https://arxiv.org/abs/2312.07063)     | [Project](https://virtualhumans.mpi-inf.mpg.de/procigen-hdm/) | [GitHub](https://github.com/xiexh20/HDM) |
| 2024 | NeurIPS | InterDreamer | [InterDreamer: Zero-Shot Text to 3D Dynamic Human-Object Interaction](https://arxiv.org/abs/2403.19652)     | [Project](https://sirui-xu.github.io/InterDreamer/) | |
| 2025 | 3DV | InterTrack | [InterTrack: Tracking Human Object Interaction without Object Templates](https://arxiv.org/abs/2408.13953)     | [Project](https://virtualhumans.mpi-inf.mpg.de/InterTrack/) | [GitHub](https://github.com/xiexh20/InterTrack) |
| 2025 | CVPR | InteractVLM | [InteractVLM: 3D Interaction Reasoning from 2D Foundational Models](https://arxiv.org/abs/2504.05303)     | [Project](https://interactvlm.is.tue.mpg.de) | [GitHub](https://github.com/saidwivedi/InteractVLM) |



### SMPL-based human-centric interaction - HSI

| Year | Venue | Acronym | Paper | Project | GitHub |
|------|-------|---------|-------|---------|-------------|
| 2019 | ICCV | PROX | [Resolving 3D Human Pose Ambiguities with 3D Scene Constraints](https://arxiv.org/abs/1908.06963)     | [Project](https://prox.is.tue.mpg.de/) | [GitHub](https://github.com/mohamedhassanmus/prox) |
| 2020 | ECCV | HMP | [Long-term Human Motion Prediction with Scene Context](https://arxiv.org/abs/2007.03672)     | [Project](https://zhec.github.io/hmp/) | [GitHub](https://github.com/ZheC/GTA-IM-Dataset) |
| 2022 | CVPR | RICH | [Capturing and Inferring Dense Full-Body Human-Scene Contact](https://arxiv.org/abs/2206.09553)     | [Project](https://rich.is.tue.mpg.de/) | [GitHub](https://github.com/paulchhuang/bstro) |
| 2022 | ECCV | SitComs3D | [The One Where They Reconstructed 3D Humans and Environments in TV Shows](https://arxiv.org/abs/2204.06950)     | [Project](https://ethanweber.me/sitcoms3D/) | [GitHub](https://github.com/ethanweber/sitcoms3D) |
| 2023 | CVPR | CIRCLE | [CIRCLE: Capture In Rich Contextual Environments](https://arxiv.org/abs/2303.17912)     | | [GitHub](https://github.com/Stanford-TML/circle_dataset) |
| 2024 | CVPR | TRUMANS | [Scaling Up Dynamic Human-Scene Interaction Modeling](https://arxiv.org/pdf/2403.08629)     | [Project](https://jnnan.github.io/trumans/) | [GitHub](https://github.com/jnnan/trumans_utils) |
| 2025 | arXiv | JOSH | [Joint Optimization for 4D Human-Scene Reconstruction in the Wild](https://arxiv.org/abs/2501.02158)     | [Project](https://genforce.github.io/JOSH/) | [GitHub](https://github.com/genforce/JOSH) |
| 2025 | CVPR | ODHSR | [ODHSR: Online Dense 3D Reconstruction of Humans and Scenes from Monocular Videos](https://arxiv.org/abs/2504.13167)     | [Project](https://eth-ait.github.io/ODHSR/) | |
| 2025 |  | GUSH3R | [GUSH3R: Everyone Everywhere All at Once as Gaussians](https://arxiv.org/abs/2607.05243)     | [Project](https://abkeito.github.io/gush3r-page/) | [GitHub](https://github.com/abkeito/GUSH3R)|



### SMPL-based human-centric interaction - HHI

| Year | Venue | Acronym | Paper | Project | GitHub |
|------|-------|---------|-------|---------|-------------|
| 2021 | ICCV | ROMP | [Monocular, One-stage, Regression of Multiple 3D People](https://arxiv.org/abs/2008.12272)     | | [GitHub](https://github.com/Arthur151/ROMP) |
| 2022 | CVPR | BEV | [Putting People in their Place: Monocular Regression of 3D People in Depth](https://arxiv.org/abs/2112.08274)     | [Project](https://www.yusun.work/BEV/BEV.html) | [GitHub](https://github.com/Arthur151/ROMP) |
| 2023 | Siggraph Asia | CloseMoCap | [Reconstructing Close Human Interactions from Multiple Views](https://arxiv.org/abs/2401.16173)     | | [GitHub](https://github.com/zju3dv/CloseMoCap) |
| 2023 | CVPR| Hi4D | [Hi4D: 4D Instance Segmentation of Close Human Interaction](https://arxiv.org/abs/2303.15380)     | [Project](https://yifeiyin04.github.io/Hi4D/) | [GitHub](https://github.com/yifeiyin04/Hi4D) |
| 2024 | CVPR | BUDDI | [Generative Proxemics: A Prior for 3D Social Interaction from Images](https://arxiv.org/abs/2306.09337)     | [Project](https://muelea.github.io/buddi/) | [GitHub](https://github.com/muelea/buddi) |
| 2024 | CVPR | CloseInt | [Closely Interactive Human Reconstruction with Proxemics and Physics-Guided Adaption](https://arxiv.org/abs/2404.11291)     | | [GitHub](https://github.com/boycehbz/HumanInteraction) |
| 2024 | CVPR | MultiPhys | [MultiPhys: Multi-Person Physics-aware 3D Motion Estimation](https://arxiv.org/abs/2404.11987)     | [Project](https://www.iri.upc.edu/people/nugrinovic/multiphys/) | [GitHub](https://github.com/nicolasugrinovic/multiphys) |
| 2024 | ECCV | AvatarPose | [AvatarPose: Avatar-guided 3D Pose Estimation of Close Human Interaction from Sparse Multi-view Videos](https://arxiv.org/abs/2408.02110)     | [Project](https://eth-ait.github.io/AvatarPose/) | [GitHub](https://github.com/eth-ait/AvatarPose) |
| 2024 | NeurIPS | Harmony4D | [Harmony4D: A Video Dataset for In-The-Wild Close Human Interactions](https://arxiv.org/abs/2410.20294)     | [Project](https://jyuntins.github.io/harmony4d/) | [GitHub](https://github.com/jyuntins/harmony4d) |

---

### Appearance-rich human-centric interaction

| Year | Venue | Acronym | Paper | Project | GitHub |
|------|-------|---------|-------|---------|-------------|
| 2022 | ECCV | NeuMan | [NeuMan: Neural Human Radiance Field from a Single Video](https://arxiv.org/abs/2203.12575)     | [Project](https://machinelearning.apple.com/research/neural-human-radiance-field) | [GitHub](https://github.com/apple/ml-neuman) |
| 2023 | ICCV | HOSNeRF | [HOSNeRF: Dynamic Human-Object-Scene Neural Radiance Fields from a Single Video](https://arxiv.org/abs/2304.12281)     | [Project](https://showlab.github.io/HOSNeRF/) | [GitHub](https://github.com/TencentARC/HOSNeRF) |

---

### Egocentric human-centric interaction

| Year | Venue | Acronym | Paper | Project | GitHub |
|------|-------|---------|-------|---------|-------------|
| 2021 | ICCV | H2O | [H2O: Two Hands Manipulating Objects for First Person Interaction Recognition](https://arxiv.org/abs/2104.11181)     |  | |
| 2022 | CVPR | HOI4D | [HOI4D: A 4D Egocentric Dataset for Category-Level Human-Object Interaction](https://arxiv.org/abs/2203.01577)     |  | |
| 2023 |  | Aria | [Project Aria: A New Tool for Egocentric Multi-Modal AI Research](https://arxiv.org/abs/2308.13561)     |  | |
| 2023 | MICCAI  | POV-Surgery | [POV-Surgery: A Dataset for Egocentric Hand and Tool Pose Estimation During Surgical Activities](https://arxiv.org/abs/2307.10387)     | [Project](https://batfacewayne.github.io/POV_Surgery_io/)  | [GitHub](https://github.com/BatFaceWayne/POV_Surgery) |
| 2024 | CVPR  | Ego-Exo4D | [Ego-Exo4D: Understanding Skilled Human Activity from First- and Third-Person Perspectives](https://arxiv.org/abs/2311.18259)     | [Project](https://ego-exo4d-data.org/)  | |
| 2024 |   | Nymeria | [Nymeria: A Massive Collection of Multimodal Egocentric Daily Motion in the Wild](https://arxiv.org/abs/2406.09905)     | [Project](https://www.projectaria.com/datasets/nymeria/)  | |
| 2025 | CVPR | HOT3D | [Introducing HOT3D: An Egocentric Dataset for 3D Hand and Object Tracking](https://arxiv.org/abs/2406.09598)     | [Project](https://facebookresearch.github.io/hot3d/)  | |



## Level 5 -- Incorporation of physical laws and constraints


### Dynamic 4D human simulation with physics

| Year | Venue | Acronym | Paper | Project | GitHub |
|------|-------|---------|-------|---------|-------------|
| 1995 | Siggraph  | | [Animating human athletics](https://arxiv.org/abs/2302.06108)     | | |
| 2002 | TOG   | | [Interactive control of avatars animated with human motion data](https://graphics.cs.cmu.edu/projects/Avatar/avatar.pdf)     | | |
| 2007 | TOG  | SIMBICON | [Simbicon: Simple biped locomotion control](https://dl.acm.org/doi/10.1145/1276377.1276509)     | | |
| 2007 | Siggraph  | | [Construction and optimal search of interpolated motion graphs](https://dl.acm.org/doi/abs/10.1145/1276377.1276510)     | | |
| 2007 | Siggraph  | | [Near-optimal Character Animation with Continuous Control](https://dl.acm.org/doi/10.1145/1276377.1276386)     | | |
| 2010 | Siggraph Asia   | | [Motion fields for interactive character locomotion](https://dl.acm.org/doi/10.1145/1882261.1866160)     | | |
| 2010 | TOG  | | [Generalized biped walking control](https://dl.acm.org/doi/10.1145/1778765.1781156)     | | |
| 2010 | TOG  | | [Spatial relationship preserving character motion adaptation](https://dl.acm.org/doi/10.1145/1778765.1778770)     | | |
| 2012 | TOG   | | [Continuous character control with low-dimensional embeddings](https://dl.acm.org/doi/abs/10.1145/2185520.2185524)     | | |
| 2014 | TOG   | | [Learning bicycle stunts](https://dl.acm.org/doi/10.1145/2601097.2601121)     | | |
| 2016 | NeurIPS   | GAIL | [Generative Adversarial Imitation Learning](https://arxiv.org/abs/1606.03476)     | | |
| 2017 | TOG   | PFNN | [Phase-functioned neural networks for character control](https://dl.acm.org/doi/10.1145/3072959.3073663)     | | [GitHub](http://github.com/sreyafrancis/PFNN) |
| 2017 | TOG   | | [Learning to schedule control fragments for physics-based characters using deep q-learning](https://dl.acm.org/doi/10.1145/3083723)     | | |
| 2018 | TOG   | MANN | [Mode-adaptive neural networks for quadruped motion control](https://dl.acm.org/doi/10.1145/3197517.3201366)     | | [GitHub](https://github.com/cghezhang/MANN) |
| 2018 | TOG   | | [Learning basketball dribbling skills using trajectory optimization and deep reinforcement learning](https://dl.acm.org/doi/10.1145/3197517.3201315)     | | |
| 2018 | TOG   | DeepMimic | [DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based Character Skills](https://arxiv.org/abs/1804.02717)     | | [GitHub](https://github.com/xbpeng/DeepMimic) |
| 2020 | | UniCon | [UniCon: Universal Neural Controller For Physics-based Character Motion](https://arxiv.org/abs/2011.15119)     | [Project](https://research.nvidia.com/labs/toronto-ai/unicon/) | |
| 2020 | TOG | ScaDiver | [A scalable approach to control diverse behaviors for physically simulated characters](https://dl.acm.org/doi/10.1145/3386569.3392381)     | [Project](https://research.facebook.com/publications/a-scalable-approach-to-control-diverse-behaviors-for-physically-simulated-characters/) | [GitHub](https://github.com/facebookresearch/ScaDiver) |
| 2020 | Siggraph   | MotionVAEs | [Character Controllers using Motion VAEs](https://arxiv.org/abs/2103.14274)     | | [GitHub](https://github.com/electronicarts/character-motion-vaes) |
| 2021 | TOG | AMP | [AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control](https://arxiv.org/abs/2104.02180)     |  |  |
| 2022 | NeurIPS | MoCapAct | [MoCapAct: A Multi-Task Dataset for Simulated Humanoid Control](https://arxiv.org/abs/2208.07363)     | [Project](https://microsoft.github.io/MoCapAct/) | [GitHub](https://github.com/microsoft/MoCapAct) |
| 2022 | Siggraph Asia | PADL | [PADL: Language-Directed Physics-Based Character Control](https://arxiv.org/abs/2301.13868)     | | [GitHub](https://github.com/nv-tlabs/PADL) |
| 2022 | TOG | ASE | [ASE: Large-Scale Reusable Adversarial Skill Embeddings for Physically Simulated Characters](https://arxiv.org/abs/2205.01906)     | [Project](https://xbpeng.github.io/projects/ASE/index.html) | [GitHub](https://github.com/nv-tlabs/ASE) |
| 2022 | TOG | ControlVAE | [ControlVAE: Model-Based Learning of Generative Controllers for Physics-Based Characters](https://arxiv.org/abs/2210.06063)     | [Project](https://heyuanyao-pku.github.io/Control-VAE/) | [GitHub](https://github.com/heyuanYao-pku/Control-VAE) |
| 2023 | Siggraph | CALM | [CALM: Conditional Adversarial Latent Models for Directable Virtual Characters](https://arxiv.org/abs/2305.02195)     | [Project](https://research.nvidia.com/labs/par/calm/) | [GitHub](https://github.com/NVlabs/CALM) |
| 2023 | Siggraph | | [Simulation and Retargeting of Complex Multi-Character Interactions](https://arxiv.org/abs/2305.20041)     | | [GitHub](https://github.com/JackZhouSz/InteractionGraph) |
| 2023 | Siggraph | PMP | [PMP: Learning to Physically Interact with Environments using Part-wise Motion Priors](https://arxiv.org/abs/2305.03249)     | | [GitHub](https://github.com/jinseokbae/pmp) |
| 2023 | CVPR   | | [Trace and Pace: Controllable Pedestrian Animation via Guided Trajectory Diffusion](https://arxiv.org/abs/2304.01893)     | [Project](https://research.nvidia.com/labs/toronto-ai/trace-pace/) | [GitHub](https://github.com/nv-tlabs/trace) |
| 2023 | TOG   | | [Learning Physically Simulated Tennis Skills from Broadcast Videos](https://dl.acm.org/doi/10.1145/3592408)     | [Project](https://research.nvidia.com/labs/toronto-ai/vid2player3d/) | [GitHub](https://github.com/nv-tlabs/vid2player3d) |
| 2024 | 3DV   | | [Physically Plausible Full-Body Hand-Object Interaction Synthesis](https://arxiv.org/abs/2309.07907)     | [Project](https://eth-ait.github.io/phys-fullbody-grasp/) | |
| 2024 | NeurIPS   | Omnigrasp | [Omnigrasp: Grasping Diverse Objects with Simulated Humanoids](https://arxiv.org/abs/2407.11385)     | | [GitHub](https://github.com/ZhengyiLuo/Omnigrasp) |
| 2024 | Siggraph   | SuperPADL | [SuperPADL: Scaling Language-Directed Physics-Based Control with Progressive Supervised Distillation](https://arxiv.org/abs/2407.10481)     | [Project](https://xbpeng.github.io/projects/SuperPADL/) | |
| 2024 | Siggraph Asia  | PDP | [PDP: Physics-Based Character Animation via Diffusion Policy](https://arxiv.org/abs/2406.00960)     |  | |
| 2024 | TOG   | MaskedMimic | [MaskedMimic: Unified Physics-Based Character Control Through Masked Motion Inpainting](https://arxiv.org/abs/2409.14393)     | [Project](https://research.nvidia.com/labs/par/maskedmimic/) | [GitHub](https://github.com/NVlabs/ProtoMotions) |
| 2024 | CVPR   | PACER++ | [PACER+: On-Demand Pedestrian Animation Controller in Driving Scenarios](https://arxiv.org/abs/2404.19722)     | | [GitHub](https://github.com/IDC-Flash/PacerPlus) |
| 2025 | ICLR   | CLoSD | [CLoSD: Closing the Loop between Simulation and Diffusion for multi-task character control](https://arxiv.org/abs/2410.03441)     | [Project](https://guytevet.github.io/CLoSD-page/) | [GitHub](https://github.com/GuyTevet/CLoSD) |
| 2025 | ICLR   | | [Hierarchical World Models as Visual Whole-Body Humanoid Controllers](https://arxiv.org/abs/2405.18418)     | [Project](https://www.nicklashansen.com/rlpuppeteer/) | [GitHub](https://github.com/nicklashansen/puppeteer) |
| 2025 | CVPR   | SkillMimic | [SkillMimic: Learning Basketball Interaction Skills from Demonstrations](https://arxiv.org/abs/2408.15270)     | [Project](https://ingrid789.github.io/SkillMimic/) | [GitHub](https://github.com/wyhuai/SkillMimic) |
| 2025 | ICRA   | HOVER | [HOVER: Versatile Neural Whole-Body Controller for Humanoid Robots](https://arxiv.org/abs/2410.21229)     | [Project](https://hover-versatile-humanoid.github.io/) | [GitHub](https://github.com/NVlabs/HOVER/) |
| 2025 | RSS   | ASAP | [ASAP: Aligning Simulation and Real-World Physics for Learning Agile Humanoid Whole-Body Skills](https://arxiv.org/abs/2502.01143)     | [Project](https://agile.human2humanoid.com/) | [GitHub](https://github.com/LeCAR-Lab/ASAP) |
| 2025 |   | UniPhys | [UniPhys: Unified Planner and Controller with Diffusion for Flexible Physics-Based Character Control](https://arxiv.org/abs/2504.12540)     | [Project](https://wuyan01.github.io/uniphys-project/) | |
| 2025 |   | VisualMimic | [VisualMimic: Visual Humanoid Loco-Manipulation via Motion Tracking and Generation](https://arxiv.org/abs/2509.20322)     | [Project](https://visualmimic.github.io/) | [GitHub](https://github.com/visualmimic/VisualMimic) |
| 2025 | NeurIPS  | EgoBridge | [EgoBridge: Domain Adaptation for Generalizable Imitation from Egocentric Human Data](https://arxiv.org/abs/2509.19626)     | [Project](https://ego-bridge.github.io/) |  |


---

### 3D scene reconstruction with physical plausibility
| Year | Venue | Acronym | Paper | Project | GitHub |
|------|-------|---------|-------|---------|-------------|
| 2022 | CVPR   | AugNeRF | [Aug-NeRF: Training Stronger Neural Radiance Fields with Triple-Level Physically-Grounded Augmentations](https://arxiv.org/abs/2207.01164)     | | [GitHub](https://github.com/VITA-Group/Aug-NeRF) |
| 2024 | ECCV   | PhysDreamer | [PhysDreamer: Physics-Based Interaction with 3D Objects via Video Generation](https://arxiv.org/abs/2404.13026)     | [Project](https://physdreamer.github.io/) | [GitHub](https://github.com/a1600012888/PhysDreamer) |
| 2024 | Siggraph Asia   | | [Planar Reflection-Aware Neural Radiance Fields](https://arxiv.org/abs/2411.04984)     | | |
| 2024 | NeurIPS   | PhyRecon | [Phyrecon: Physically plausible neural scene reconstruction](https://arxiv.org/abs/2404.16666)     | [Project](https://phyrecon.github.io/) | [GitHub](https://github.com/PhyRecon/PhyRecon) |
| 2025 | ICML   | PhysicsNeRF | [PhysicsNeRF: Physics-Guided 3D Reconstruction from Sparse Views](https://arxiv.org/abs/2505.23481)     | | [GitHub](https://github.com/bmrayan/PhysicsNeRF) |
| 2025 | CVPR   | PBR-NeRF | [PBR-NeRF: Inverse Rendering with Physics-Based Neural Fields](https://arxiv.org/abs/2505.23481)     | | [GitHub](https://github.com/s3anwu/pbrnerf) |
| 2025 |   | CAST | [CAST: Component-Aligned 3D Scene Reconstruction from an RGB Image](https://arxiv.org/abs/2502.12894)     | [Project](https://sites.google.com/view/cast4) | |
