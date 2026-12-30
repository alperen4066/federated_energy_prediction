# Contributing to Federated Energy Prediction

Thank you for your interest in contributing to Federated Energy Prediction.

This project explores privacy-aware household energy forecasting through
centralized and federated learning, with a particular focus on reproducibility,
distributed training, and deployment on resource-constrained edge devices.

Contributions from developers, researchers, students, and machine learning
practitioners are welcome.

## Areas of Contribution

We welcome contributions in the following areas:

- Federated learning algorithms and aggregation strategies
- Energy consumption forecasting models
- GRU, LSTM, and Transformer-based architectures
- Raspberry Pi and edge computing optimization
- Communication efficiency and client availability
- Privacy-enhancing techniques
- Data preprocessing and feature engineering
- Experiment reproducibility and benchmarking
- Streamlit dashboard improvements
- Automated testing and documentation

## Getting Started

1. Fork the repository.

2. Clone your fork.

   ```bash
   git clone https://github.com/YOUR_USERNAME/federated_energy_prediction.git
   ```

3. Navigate to the project directory.

   ```bash
   cd federated_energy_prediction
   ```

4. Create a virtual environment.

   ```bash
   python -m venv .venv
   ```

5. Install the project dependencies after activating the environment.

   ```bash
   python -m pip install -r requirements.txt
   ```

6. Create a dedicated branch for your contribution.

   ```bash
   git checkout -b feature/your-feature-name
   ```

Please refer to the README for experiment-specific requirements,
dataset preparation, and edge deployment instructions.

## Reporting Issues

When reporting a bug, please include:

- A clear description of the problem
- Steps to reproduce the issue
- Expected and actual behavior
- Python and dependency versions
- Operating system and hardware specifications
- Relevant error messages or sanitized logs

Please remove credentials, personal information, and sensitive network
details before submitting an issue.

## Pull Request Guidelines

Before submitting a pull request:

- Keep changes focused on a specific improvement.
- Follow the existing project structure and coding conventions.
- Document new features and configuration parameters.
- Test your changes where applicable.
- Describe the purpose and impact of your contribution.
- Avoid committing local datasets or confidential information.

## Research and Reproducibility

For contributions involving machine learning experiments, please document:

- Dataset source and preprocessing steps
- Model architecture and hyperparameters
- Client count and communication rounds
- Data distribution assumptions
- Evaluation metrics and random seeds
- Hardware and software environment

Clearly distinguish simulated federated learning experiments from
physical edge-device deployments.

Where possible, compare new experimental results against the existing
baselines under equivalent conditions.

## Data Privacy

Contributors should respect dataset licensing requirements and avoid
publishing sensitive household information.

Federated learning improves data locality, but does not independently
guarantee formal privacy protection.

## License

Contributions to this project are made under the MIT License.

By submitting a contribution, you confirm that you have the right to
share it under these terms.

Thank you for helping improve open-source research in federated learning,
energy forecasting, and edge computing.
