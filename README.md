# Energy-Calibrated Task-Oriented Communication for Cooperative Multi-UAV Edge Inference

**Authors:** Exaud Tarimo†‡, Huanlai Xing†‡*, Lexi Xu§, Zonghai Zhu† and Li Feng†  
†School of Computing and Artificial Intelligence, Southwest Jiaotong University, Chengdu, China  
‡Engineering Research Center of Sustainable Urban Intelligent Transportation, Ministry of Education, Chengdu, China  
§Research Institute, China United Network Communications Corporation, Beijing, China  
**Corresponding Author:** Huanlai Xing  

*Code repository:* [ECSC-MUAV](https://github.com/exaud40/ecsc-muav)

*Our Paper:* [ECSC-MUAV](https://github.com/exaud40/ecsc-muav)

---

## Proposed Architecture

![System Architecture](figures/system_architecture.png)

---

## Repository Structure

```
ecsc-muav/
├── main_v02.py              
├── config_v03.py            
├── test_retransmission_v02.py
├── requirements.txt
├── data/
│   └── dataloader.py        
├── models/
│   ├── net_v03.py           
│   ├── retransmission_v01.py
│   ├── encoder.py           
│   ├── decoder.py           
│   ├── channel.py           
│   ├── views.py             
│   ├── energy.py            
│   └── feature_extractor.py 
└── utils/
    ├── train_v03.py
    ├── common.py                   
    ├── costs.py                 
    ├── costs_retrans_v02.py   
    ├── eval_all_v02.py
    ├── make_tables_v02.py
    └── plots_v02.py
```

---


## Datasets
Download the datasets from their official sources and arrange them as below.

```
Datasets/
├── UCMerced_LandUse/Images/<class_name>/*.tif        # uc_merced
├── RSSCN7/<class_name>/*.jpg                         # rsscn
└── NWPU-RESISC45/
    ├── train/<class_name>/*.jpg                      # nwpu_resisc45
    └── test/<class_name>/*.jpg
```


## Get Started

Requires Python 3.10+ and PyTorch 2.1+.

```bash
git clone https://github.com/exaud40/ecsc-muav.git
cd ecsc-muav
pip install -r requirements.txt
```

---

## Usage

Run everything from the repository root. `--phase` selects what to run: `train`, `eval`, or `all` (default).

### Quick start: full pipeline on one dataset

```bash
python main_v02.py --dataset uc_merced --variant ecsc_muav --seed 0
```

---

## Selective retransmission policy

Each UAV's feature vector is split into `--num_packets` (T) packets of d'/T real elements. 
Transmission runs in
at most T rounds. In round tau the server (i) decides which UAVs send packet tau with a learned attention-based
activation policy a_{k,tau} (K activation bits + 1 stop flag are fed back), (ii) fuses everything received so far
and (iii) predicts with the round-specific head. A sample stops at the first round whose maximum softmax
probability reaches the threshold `delta` (`--deltas`); `delta*` is the smallest one on validation whose accuracy
drop against the last round is at most `--delta_eps`. Loss = sum over rounds of CE + `--eta` * R_bit
+ `--lam_teacher` * teacher term + `--lam_comp` * L_comp.

```bash
python main_v02.py --dataset uc_merced --variant ecsc_muav --num_packets 2 --activation attention --eta 0.1
python main_v02.py --dataset uc_merced --variant ecsc_muav --num_packets 2 --activation all  
```

The run contains `_T{num_packets}_{activation}`. 
Latency uses the Shannon capacity as reported in our paper at the average SNR for uplink and 
feedback as ideal code & no outage, and
encoder / server times are measured on the machine that runs `eval`. 
Results with fading therefore may differ in accuracy but not in latency.

**Note.** Results reported in our paper were produced with the earlier sequential
early-exit code (UAV 1, then UAV 2, one classifier). That this version is improved. Run 
training and evaluation with this version to obtain results for the protocols described in our paper. 
The default `--eta 0.1` and `--num_packets 2` are untuned starting points.

---

### Reproducing the results

```bash
for %v in (ecsc_muav cosine_distill no_teacher) do python main_v02.py --phase all --dataset uc_merced --variant %v
for %v in (ecsc_muav cosine_distill no_teacher) do python main_v02.py --phase all --dataset rsscn --variant %v
for %v in (ecsc_muav cosine_distill no_teacher) do python main_v02.py --phase all --dataset nwpu_resisc45 --variant %v
```

---
## Citation

If you find this work useful, please cite:

```bibtex
@article{ecsc_muav_2026,
  title={Energy-Calibrated Task-Oriented Communication for Cooperative Multi-UAV Edge Inference},
  author={Tarimo, Exaud and Xing, Huanlai and Xu, Lexi and Zhu, Zonghai and Feng, Li},
  journal={TBD},
  year={2026}
}
```

## Acknowledgement

This work is supported by the **Sichuan Science and Technology Program (2024NSFSC1472)**.
