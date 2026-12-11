
# Energy-Calibrated Task-Oriented Communication for Cooperative Multi-UAV Edge Inference

**Authors:** Exaud Tarimo†‡, Huanlai Xing†‡*, Lexi Xu§, Zonghai Zhu† and Li Feng†

† School of Computing and Artificial Intelligence, Southwest Jiaotong University, Chengdu, China  
‡ Engineering Research Center of Sustainable Urban Intelligent Transportation, Ministry of Education, Chengdu, China  
§ Research Institute, China United Network Communications Corporation, Beijing, China

**Corresponding Author:** Huanlai Xing

**Code Repository:** [ECSC-MUAV](https://github.com/exaud40/ecsc-muav)  
**Our Paper:** [ECSC-MUAV](https://ieeexplore.ieee.org/document/11841152)

---

## Proposed Architecture

![System Architecture](figures/system_architecture.png)

---

## Repository Structure

```text
ecsc-muav/
├── main.py
├── config.py
├── test_retransmission.py
├── requirements.txt
├── data/
│   └── dataloader.py
├── models/
│   ├── net.py
│   ├── retransmission.py
│   ├── encoder.py
│   ├── decoder.py
│   ├── channel.py
│   ├── views.py
│   ├── energy.py
│   └── feature_extractor.py
└── utils/
    ├── train.py
    ├── common.py
    ├── costs.py
    ├── costs_retrans.py
    ├── eval_all.py
    ├── make_tables.py
    └── plots.py
```

---

## Datasets

Download the datasets from their official sources and arrange them as follows:

```text
Datasets/
├── UCMerced_LandUse/Images/<class_name>/*.tif        # uc_merced
├── RSSCN7/<class_name>/*.jpg                         # rsscn
└── NWPU-RESISC45/
    ├── train/<class_name>/*.jpg                      # nwpu_resisc45
    └── test/<class_name>/*.jpg
```

---

## Get Started

Requires Python 3.10+ and PyTorch 2.1+.

```bash
git clone https://github.com/exaud40/ecsc-muav.git
cd ecsc-muav
pip install -r requirements.txt
```

---

## Quick Start

```bash
python main.py --dataset uc_merced --variant ecsc_muav --seed 0
```

---

## Selective Retransmission Policy

Each UAV's feature vector is split into T packets of d'/T real elements.

Transmission runs in at most T rounds. In round τ, the server:

1. Decides which UAVs send packet τ using a learned attention-based activation policy.
2. Fuses everything received so far.
3. Predicts with the round-specific head.

```bash
python main.py --dataset uc_merced --variant ecsc_muav --num_packets 2 --activation attention --eta 0.1

python main.py --dataset uc_merced --variant ecsc_muav --num_packets 2 --activation all
```

---

**Note:** Results reported in our published paper were produced with the earlier sequential early-exit code, i.e., UAV 1 followed by UAV 2 with one classifier. The current version is improved. Run training and evaluation with this version to obtain results for the proposed policy described in our paper.

---

## Reproducing the Results

```bash
for %v in (ecsc_muav cosine_distill no_teacher) do python main.py --phase all --dataset uc_merced --variant %v

for %v in (ecsc_muav cosine_distill no_teacher) do python main.py --phase all --dataset rsscn --variant %v

for %v in (ecsc_muav cosine_distill no_teacher) do python main.py --phase all --dataset nwpu_resisc45 --variant %v
```

---

## Citation

If you find this work useful, please cite:

```bibtex
@ARTICLE{11841152,
  author={Tarimo, Exaud and Xing, Huanlai and Xu, Lexi and Zhu, Zonghai and Feng, Li},
  journal={IEEE Wireless Communications Letters}, 
  title={Energy-Calibrated Task-Oriented Communication for Cooperative Multi-UAV Edge Inference}, 
  year={2026},
  volume={},
  number={},
  pages={1-1},
  keywords={Autonomous aerial vehicles;Energy;Accuracy;Modeling;Costing;Error analysis;Edge inference;UAV;semantic communications;task-oriented communications},
  doi={10.1109/LWC.2026.3762316}}

```

---

## Acknowledgement

This work is supported by the **Sichuan Science and Technology Program (2024NSFSC1472)**.
