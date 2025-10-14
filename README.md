# FOSSIL: Harnessing Feedback on Suboptimal Samples for Data-Efficient Generalisation with Imitation Learning for Embodied Vision-and-Language Tasks

[![EMNLP 2025](https://img.shields.io/badge/EMNLP-2025%20Findings-blue)](https://2025.emnlp.org/)
[![arXiv](https://img.shields.io/badge/arXiv-coming%20soon-red.svg)](https://arxiv.org/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/release/python-3110/)

## 🎉 News
- **[August 2024]** FOSSIL has been accepted to **EMNLP 2025 Findings**! 🎊
- **[Coming Today]** Paper will be available on arXiv - watch this space! 👀

## 📋 Abstract

Current approaches to embodied AI tend to learn policies from expert demonstrations. However, without a mechanism to evaluate the quality of demonstrated actions, they are limited to learning from optimal behaviour, or they risk replicating errors and inefficiencies. While reinforcement learning offers one alternative, the associated exploration typically results in sacrificing data efficiency. 

This work explores how agents trained with imitation learning can learn robust representations from both optimal and suboptimal demonstrations when given access to constructive language feedback as a means to contextualise different modes of behaviour. We directly provide language feedback embeddings as part of the input sequence into a Transformer-based policy, and optionally complement the traditional next action prediction objective with auxiliary self-supervised learning objectives for feedback prediction. 

We test our approach on a range of embodied Vision-and-Language tasks in our custom **BabyAI-XGen** environment and show significant improvements in agents' compositional generalisation abilities and robustness, suggesting that our data-efficient method allows models to successfully convert suboptimal behaviour into learning opportunities. Overall, our results suggest that language feedback is a competitive and intuitive alternative to intermediate scalar rewards for language-specified embodied tasks.

## 🚀 Quick Start

**⚠️ Code and documentation coming soon!**

This repository will contain:
- [ ] Complete implementation of FOSSIL
- [ ] BabyAI-XGen environment
- [ ] Dataset generation scripts
- [ ] Model configs
- [ ] Training and evaluation scripts
- [ ] Detailed setup instructions
- [ ] Reproducibility guidelines

## 📊 Key Contributions

- **🔄 Learning from suboptimal demonstrations**: Novel approach to actively leverage suboptimal behaviour in IL through language feedback and/or scalar rewards
- **🗣️ Language feedback integration**: Direct integration of constructive feedback into Transformer-based policies
- **🎯 Data-efficient training**: Significant improvements without the exploration overhead of traditional RL
- **🧩 Enhanced generalisation**: Improved compositional generalisation and robustness in embodied tasks
- **🌍 BabyAI-XGen environment**: Controllable training and evaluation environment for embodied vision-and-language tasks

## 🔧 Installation

```bash
# Full installation instructions coming soon
git clone https://github.com/sabraaap/fossil
cd fossil
