<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="Muhammad Ali Khan — Machine Learning Researcher" src="assets/hero-dark.svg" width="100%">
  </picture>
</div>

<br/>

<div align="center">
  <a href="https://openreview.net/forum?id=VGyjG8Gy29"><img src="https://img.shields.io/badge/OpenReview-NeurIPS_2026_BeNTo-2563eb?style=flat-square&labelColor=0b0f14" alt="OpenReview Paper"/></a>
  <a href="https://orcid.org/0009-0006-0542-3522"><img src="https://img.shields.io/badge/ORCID-0009--0006--0542--3522-a6ce39?style=flat-square&logo=orcid&logoColor=white&labelColor=0b0f14" alt="ORCID"/></a>
  <a href="https://www.linkedin.com/in/muhammad-ali-khan-7a3464216"><img src="https://img.shields.io/badge/LinkedIn-Muhammad_Ali_Khan-0a66c2?style=flat-square&logo=linkedin&logoColor=white&labelColor=0b0f14" alt="LinkedIn"/></a>
  <a href="mailto:alikhan232002@gmail.com"><img src="https://img.shields.io/badge/Email-alikhan232002%40gmail.com-334155?style=flat-square&logo=gmail&logoColor=white&labelColor=0b0f14" alt="Email"/></a>
  <img src="https://img.shields.io/badge/London-UK-1e293b?style=flat-square&labelColor=0b0f14" alt="London, UK"/>
</div>

<br/>

<div align="center">

**Machine learning researcher working on reinforcement learning, masked discrete diffusion, and probabilistic generative modelling.**

<sub>MSc Data Science &amp; ML, UCL (71.5% dissertation) · First-Class BSc CS with AI, KCL · NeurIPS 2026 BeNTo Workshop (equal first author)</sub><br/>
<sub>Currently exploring policy gradients for discrete diffusion, learned world models, and uncertainty-aware decision-making.</sub>

</div>

---

## Featured Research

### Return-Weighted ELBO Fine-Tuning Degrades Masked Diffusion Planners

<sub>**Muhammad Ali Khan\***, **Mathis Weil\***, Ahmet H. Güzel, Jack Parker-Holder, Ilija Bogunovic · *NeurIPS 2026 Workshop: Beyond Next-Token Prediction (BeNTo)* · \*Equal contribution</sub>

<br/>

<a href="https://openreview.net/forum?id=VGyjG8Gy29">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/remdm-bento-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/remdm-bento-light.svg">
    <img alt="Return-Weighted ELBO Fine-Tuning Degrades Masked Diffusion Planners" src="assets/remdm-bento-dark.svg" width="100%">
  </picture>
</a>

A 25-condition × 3-seed empirical and mechanistic study of return-weighted denoising fine-tuning for Remasking Discrete Diffusion (ReMDM) planners across **Craftax Classic** (JAX/Flax) and **MiniHack** (PyTorch). Every tested Craftax fine-tuning condition finishes below the imitation-pretrained DAgger checkpoint (`11.81 → 8.22`). Gradient decomposition and matched rollout/evaluation sampling show that sampling mismatch—rather than reward weighting alone—accounts for most of the degradation (`3.68 → 0.26` drop).

[OpenReview Paper →](https://openreview.net/forum?id=VGyjG8Gy29) · [Craftax (JAX/Flax) →](https://github.com/mathisweil/craftax-ReMDM-planner) · [MiniHack (PyTorch) →](https://github.com/mathisweil/minihack-ReMDM-planner)

<br/>

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/ak0345/masters-diss">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="assets/mol-guidance-dark.svg">
          <source media="(prefers-color-scheme: light)" srcset="assets/mol-guidance-light.svg">
          <img alt="When Does Atom-Level Guidance Steer a Frozen Molecular Generator?" src="assets/mol-guidance-dark.svg" width="100%">
        </picture>
      </a>
      <br/><br/>
      <strong>MSc Dissertation · UCL AI Centre (Prof. Brooks Paige)</strong><br/>
      <em>"When Does Atom-Level Guidance Steer a Frozen Molecular Generator?"</em>
      <p>
        Cross-architecture study of GFlowNet/RTB guides (<code>LogitGuide</code>, <code>TempGainGuide</code>, <code>HiddenGuide</code>) on frozen GEOM-Drugs priors (<strong>Quetzal</strong> 3D, <strong>MolGPT</strong> 1D, <strong>G2PT</strong> 2D). Shows that atom-level guidance surpasses Best-of-10k on local atom targets (<code>+0.14</code> on nitrogen) while hitting a hard prior-support ceiling on multi-property drug MPOs.
      </p>
      <a href="https://github.com/ak0345/masters-diss">Code &amp; ablations (<code>masters-diss</code>) →</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/ak0345/catan-RL">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="assets/catan-rl-dark.svg">
          <source media="(prefers-color-scheme: light)" srcset="assets/catan-rl-light.svg">
          <img alt="Mini-Catan Multi-Agent RL" src="assets/catan-rl-dark.svg" width="100%">
        </picture>
      </a>
      <br/><br/>
      <strong>BSc Dissertation · KCL (First-Class Honours)</strong><br/>
      <em>Mini-Catan Multi-Agent RL</em>
      <p>
        Built a configurable hexagonal board engine and OpenAI Gym environment from scratch in Python/PyTorch. Trained 6-head self-play DQN agents achieving an <strong>88.9% win rate vs. random</strong>, while diagnosing why model-free policies accumulate resources without reliably converting them into victories against greedy play—motivating learned world models in MARL.
      </p>
      <a href="https://github.com/ak0345/catan-RL">Environment &amp; agents (<code>catan-RL</code>) →</a>
    </td>
  </tr>
</table>

---

## Elsewhere

- **Pakistan National Disaster Management Authority (NDMA)** — Built hybrid LSTM + CNN models forecasting urban smog from three years of satellite air-quality data (~8% MSE) on `xarray`/`rioxarray` geospatial pipelines processing billions of data points; deployed in NDMA's real-time alert system and expanding toward a nationwide spatio-temporal framework.
- **Community & Leadership** — NeurIPS 2026 Sydney · King's College London Boat Club Men's Captain (2024–25).

---

## Technical Stack

<p>
  <img src="https://img.shields.io/badge/Python-1e293b?style=flat-square&logo=python&logoColor=93c5fd&labelColor=0b0f14" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-1e293b?style=flat-square&logo=pytorch&logoColor=f97316&labelColor=0b0f14" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/JAX-1e293b?style=flat-square&logo=google&logoColor=38bdf8&labelColor=0b0f14" alt="JAX"/>
  <img src="https://img.shields.io/badge/NumPy-1e293b?style=flat-square&logo=numpy&logoColor=60a5fa&labelColor=0b0f14" alt="NumPy"/>
  <img src="https://img.shields.io/badge/SciPy-1e293b?style=flat-square&logo=scipy&logoColor=60a5fa&labelColor=0b0f14" alt="SciPy"/>
  <img src="https://img.shields.io/badge/scikit--learn-1e293b?style=flat-square&logo=scikitlearn&logoColor=fb923c&labelColor=0b0f14" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/RDKit-1e293b?style=flat-square&labelColor=0b0f14" alt="RDKit"/>
  <img src="https://img.shields.io/badge/xarray-1e293b?style=flat-square&labelColor=0b0f14" alt="xarray"/>
  <img src="https://img.shields.io/badge/Weights_%26_Biases-1e293b?style=flat-square&logo=weightsandbiases&logoColor=facc15&labelColor=0b0f14" alt="Weights & Biases"/>
  <img src="https://img.shields.io/badge/Slurm_%2F_HPC-1e293b?style=flat-square&labelColor=0b0f14" alt="Slurm / HPC"/>
  <img src="https://img.shields.io/badge/Git-1e293b?style=flat-square&logo=git&logoColor=f87171&labelColor=0b0f14" alt="Git"/>
  <img src="https://img.shields.io/badge/PostgreSQL-1e293b?style=flat-square&logo=postgresql&logoColor=60a5fa&labelColor=0b0f14" alt="PostgreSQL"/>
  <img src="https://img.shields.io/badge/Linux-1e293b?style=flat-square&logo=linux&logoColor=e2e8f0&labelColor=0b0f14" alt="Linux"/>
</p>
