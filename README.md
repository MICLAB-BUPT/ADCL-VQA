<div align="center" style="font-family: charter;">

<h1>The Forgetting Curse of Autonomous Driving VLMs: A Continual Learning Approach to Visual Question Answering</h1>

<br />

<a href="https://arxiv.org/abs/2502.00843" target="_blank">
    <img alt="arXiv" src="https://img.shields.io/badge/arXiv-paper-red?logo=arxiv" height="20" />
</a>


<div>
  <a href="https://jueduilingdu.github.io/" target="_blank">Mengshi Qi</a><sup>1</sup>,
  Yuxin Lin<sup>1</sup>,
  Liang Liu<sup>1</sup>,
  Xianlin Zhang<sup>1</sup>,
  Huadong Ma<sup>1</sup>
</div>

<div>
    <sup>1</sup>Beijing University of Posts and Telecommunications&emsp;
</div>

<img src="figs/model.png" width="100%"/>
<p align="justify"><i>
Abstract—In this paper, we propose a novel approach for solving the Visual Question Answering (VQA) task in autonomous driving by integrating Vision-Language Models (VLMs) with continual learning. In autonomous driving, VQA plays a vital role in enabling the system to understand and reason about its surroundings. However, traditional models often struggle with catastrophic forgetting when sequentially exposed to new driving tasks, such as perception, prediction, and planning, each requiring different forms of knowledge. To address this challenge, we propose a novel self-evolved continual learning framework that combines VLMs with selective memory replay and self-knowledge distillation, reinforced by adaptive task-specific projection layer regularization. The self-knowledge distillation allows a previously trained model to act as a 'teacher' to guide the model through subsequent tasks, minimizing forgetting. Meanwhile, task-specific projection layers calculate the loss based on the divergence of feature representations, ensuring continuity in learning and reducing the shift between tasks. Evaluated on the DriveLM and Nuscenes-QA datasets, our framework shows substantial performance improvements, with gains ranging from 20.11% to 35.16% across various metrics. These results highlight the effectiveness of combining continual learning with VLMs in enhancing the resilience and reliability of VQA systems in autonomous driving.
</i></p>
</div>


## 📝 Results

### Performance on DriveLM
| Method | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE_L | CIDEr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Joint | 66.82 | 60.34 | 54.74 | 49.58 | 36.07 | 72.46 | 3.2 |
| Vanilla | 36.67 | 31.10 | 28.06 | 25.75 | 21.13 | 53.29 | 1.8 |
| DriveLM-Agent | - | - | - | 53.09 | 36.19 | 65.58 | 2.8 |
| LwF | 44.45 | 39.75 | 36.63 | 34.08 | 24.75 | 56.02 | 2.1 |
| EWC | 46.51 | 42.47 | 39.54 | 39.67 | 27.40 | 63.10 | 2.4 |
| DER | 65.27 | 60.74 | 56.94 | 53.29 | 38.83 | 71.44 | 3.1 |
| **Ours** | **71.25** | **66.26** | **61.84** | **57.62** | **41.24** | **75.84** | **3.4** |


## 🚀 Run
### Enviroment and Data
Environment setup follows <a href="https://github.com/akshaygopalkr/EM-VLM4AD" target="_blank">EM-VLM4AD</a>; please refer to their instructions for dependency installation and configuration.

### Train


### Evaluation


## ❤️ Acknowledgement
Our code is build upon <a href="https://github.com/akshaygopalkr/EM-VLM4AD" target="_blank">EM-VLM4AD</a>. We acknowledge their team for providing this excellent work for Autonomous Driving VLM.

## 📖 Citation
```
@article{lin2025vlm,
  title={Vlm-assisted continual learning for visual question answering in self-driving},
  author={Lin, Yuxin and Qi, Mengshi and Liu, Liang and Ma, Huadong},
  journal={arXiv preprint arXiv:2502.00843},
  year={2025}
}
```