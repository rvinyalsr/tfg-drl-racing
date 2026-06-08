# TFG DRL Racing

Aquest repositori conté el codi utilitzat per entrenar i avaluar agents PPO en l'entorn CarRacing-v3.

## Estructura

```text
tfg-drl-racing/
├── configs/
│   ├── ppo_1m_seed_0.yaml
│   ├── ppo_1m_seed_1.yaml
│   ├── ppo_50k.yaml
│   ├── ppo_offroad_finetune.yaml
│   └── ppo_speed_finetune.yaml
├── models_selected/
├── results/
├── runs/
├── scripts/
│   ├── evaluate.py
│   └── train.py
├── src/drl_racing/
│   ├── envs/
│   |   ├── factory.py
│   |   └── wrappers.py
│   ├── evaluation/
│   |   ├── evaluator.py
│   |   └── metrics.py
│   ├── training/
│   |   ├── callbacks.py
│   |   ├── model.py
│   |   └── trainer.py
│   ├── config.py
│   ├── json_utils.py
│   ├── paths.py
│   └── seeds.py
├── videos/
├── README.md
└── requirements.txt
```

## Instalació ràpida

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .\.venv\Scripts\Activate.ps1  # Windows PowerShell
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

## Comprobació de l'entorn

```bash
python scripts/inspect_env.py
```

## Entrenament

Baseline per defecte:

```bash
python scripts/train.py --config configs/ppo_50k.yaml
```

Entrenament d'1M de timesteps:

```bash
python scripts/train.py --config configs/ppo_1m_seed_0.yaml
```

Sobreescriure timesteps desde consola:

```bash
python scripts/train.py --config configs/ppo_1m_seed_0.yaml --total-timesteps 500000
```

Continuar des d'un model concret:

```bash
python scripts/train.py --config configs/ppo_1m_seed_0.yaml --resume-from models_selected/exp5,2_3,5_offroad_best_model.zip
```


## Evaluació

Evaluar un model:

```bash
python scripts/evaluate.py --model models_selected/exp5,2_3,5_offroad_best_model.zip
```

Evaluar amb més episodis:

```bash
python scripts/evaluate.py --model models_selected/exp5,2_3,5_offroad_best_model.zip --episodes 30
```

Veure el render:

```bash
python scripts/evaluate.py --model models_selected/exp5,2_3,5_offroad_best_model.zip --render
```