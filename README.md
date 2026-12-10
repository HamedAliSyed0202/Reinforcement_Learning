\# When Does Hindsight Help? SAC vs. SAC+HER on Sparse-Reward Fetch Tasks



CS 4180/5180 Reinforcement Learning final project, Northeastern University. Author: Syed Hamed Ali.



This code compares Soft Actor-Critic (SAC) with and without Hindsight Experience Replay (HER) on the Gymnasium-Robotics tasks FetchReach-v4 and FetchPush-v4 with sparse rewards. Within each configuration, the replay buffer is the only difference between the two methods. Every configuration is run with 5 seeds.



\## Files



| File | Purpose |

|---|---|

| `config.py` | All settings: environment IDs, training budgets, seeds, evaluation schedule, and the two hyperparameter profiles (`light`, `standard`). |

| `envs.py` | Creates Fetch environments (handles gymnasium-robotics registration). |

| `check\_env.py` | Confirms environment IDs, spaces, the 5 cm threshold, and that step rewards equal `compute\_reward`. |

| `validate\_her.py` | Independent check of HER: our own \*future\* relabeling on random data, and an audit of Stable-Baselines3's `HerReplayBuffer`. |

| `train.py` | Trains one run (`--task`, `--method sac/her`, `--seed`, `--profile`) and logs evaluations to `results/<task>/<method>/seed<N>.csv`. |

| `run\_all.py` | Runs a whole stage in parallel, skips finished runs, retries failed ones on re-run, then calls `analyze.py`. |

| `analyze.py` | Mean ± SE learning curves and summary tables (`figures/`). |

| `plot\_seeds.py` | Per-seed learning curves and the single-seed "learning phases" plot. |

| `stats.py` | Per-seed final numbers and Welch t-tests used in the report. |

| `results/` | Evaluation CSVs for every run reported in the paper. |

| `figures/` | All figures and summary tables used in the paper. |

| `logs/` | Training logs for every run. |



\## Setup



Python 3.10+.

```bash

python -m venv venv

venv\\Scripts\\activate            # macOS/Linux: source venv/bin/activate

python -m pip install -r requirements.txt

```

For the `standard` profile, install a CUDA build of PyTorch, for example:

```bash

python -m pip install torch --index-url https://download.pytorch.org/whl/cu124

```



\## Reproducing the results



```bash

python check\_env.py                                   # environment sanity check

python validate\_her.py --task push                    # HER validation (expect RESULT: PASS)



\# Light profile (CPU): FetchReach 100k steps, FetchPush 1M steps, SAC vs SAC+HER, 5 seeds each

python run\_all.py --stage required --jobs 5



\# Standard profile (GPU, RL Baselines3 Zoo settings): FetchPush, SAC vs SAC+HER, 5 seeds each.

\# The paper uses a 500k-step budget: set BUDGETS\["push"] = 500\_000 in config.py first.

python run\_all.py --stage core\_standard --jobs 5 --device cuda



\# Figures and statistics

python analyze.py --task reach --methods sac her

python analyze.py --task push --methods sac her sac\_standard her\_standard

python plot\_seeds.py --task push --method her\_standard

python plot\_seeds.py --task push --method sac\_standard

python plot\_seeds.py --task push --method her\_standard --seed 3

python stats.py

```

Re-running a stage skips runs that already finished. `--dry-run` shows what is left.



\## Profiles



| | light | standard |

|---|---|---|

| Updates per env step | 0.4 (20 per 50-step episode) | 1 |

| Networks | 2 × 256 | 3 × 512 |

| Batch size | 256 | 512 |

| γ / τ | 0.95 / 0.05 | 0.98 / 0.005 |

| FetchPush budget | 1M steps | 500k steps |



HER uses the \*future\* strategy with `n\_sampled\_goal = 4`, so 80% of sampled transitions are relabeled. Evaluation runs 50 deterministic episodes on fixed goals every 2k (Reach) or 10k (Push) environment steps.



\## Results (summary)



\- \*\*FetchReach (light):\*\* SAC+HER reaches 50% success in 18.4k ± 1.6k steps vs 55.2k ± 8.1k for SAC (about 3× faster; Welch t-test p = 0.009). Both end near 100%.

\- \*\*FetchPush (light):\*\* neither method learns within 1M steps.

\- \*\*FetchPush (standard, 500k):\*\* SAC+HER learns on 2/5 seeds, SAC on 1/5 (final success 36 ± 20% vs 21 ± 18%, p = 0.59), which is not statistically distinguishable. Learning starts only after the policy begins moving the block.



Hardware used: one laptop with 16 GB RAM and an NVIDIA RTX 4070 Laptop GPU.

