# Project Roadmap

## Vision

Federated Energy Prediction aims to provide an accessible and
reproducible research platform for distributed energy forecasting
using machine learning and resource-constrained edge devices.

The long-term goal is to enable developers and researchers to
evaluate federated learning approaches across different hardware
environments, data distributions, and real-world energy applications.

## Phase 1 — Core Research and Development

**Status: Completed**

- [x] Household energy consumption data preprocessing
- [x] GRU encoder-decoder forecasting architecture
- [x] Centralized learning baseline implementation
- [x] Federated learning integration using Flower
- [x] FedAvg aggregation implementation
- [x] IID and non-IID data distribution experiments
- [x] Client count and communication round analysis
- [x] Model performance evaluation
- [x] Interactive Streamlit dashboard

## Phase 2 — Edge Computing and Hardware Validation

**Status: Completed**

- [x] Raspberry Pi 4 client deployment
- [x] Hybrid federated learning experiments
- [x] Edge device computational performance analysis
- [x] Laptop and Raspberry Pi performance comparison
- [x] Five-client hardware-in-the-loop experiments
- [x] Client availability experiments
- [x] Experimental results and reproducibility documentation

## Phase 3 — Software Engineering and Reproducibility

**Status: Planned**

- [ ] Refactor training and evaluation pipelines
- [ ] Introduce centralized experiment configuration
- [ ] Improve dependency and environment management
- [ ] Implement automated unit and integration tests
- [ ] Introduce GitHub Actions for continuous integration
- [ ] Improve cross-platform compatibility
- [ ] Provide Docker-based deployment instructions
- [ ] Expand troubleshooting documentation

## Phase 4 — Advanced Federated Learning

**Status: Proposed**

- [ ] Evaluate FedProx and alternative aggregation strategies
- [ ] Compare GRU, LSTM, and Transformer architectures
- [ ] Investigate differential privacy techniques
- [ ] Evaluate communication overhead and bandwidth usage
- [ ] Investigate model compression and quantization
- [ ] Evaluate heterogeneous client configurations
- [ ] Expand client dropout and recovery experiments

## Phase 5 — Edge Deployment and Optimization

**Status: Proposed**

- [ ] Support additional Raspberry Pi models
- [ ] Evaluate multi-device physical deployments
- [ ] Measure energy consumption during distributed training
- [ ] Optimize memory usage and inference latency
- [ ] Develop real-time resource monitoring
- [ ] Improve resilience to intermittent connectivity

## Phase 6 — Extended Applications

**Status: Future Research**

- [ ] Industrial energy consumption forecasting
- [ ] Energy anomaly detection
- [ ] Renewable energy generation forecasting
- [ ] Predictive maintenance applications
- [ ] Distributed IoT sensor analytics
- [ ] Integration with additional energy datasets

## Community Contributions

Contributions to any of the proposed development areas are welcome.

Developers and researchers are encouraged to open an issue before
starting significant changes to discuss implementation approaches,
experimental requirements, and expected outcomes.

Please refer to [CONTRIBUTING.md](CONTRIBUTING.md) for contribution
guidelines.

## Roadmap Policy

This roadmap reflects the current development direction and research
interests of the project. Priorities may evolve based on experimental
findings, available hardware, and community feedback.

Proposed features are subject to technical evaluation and do not
represent guaranteed release commitments.
