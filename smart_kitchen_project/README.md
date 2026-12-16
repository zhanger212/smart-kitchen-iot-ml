# Smart Kitchen - Final Examination Project (code + dataset)
Data origin: SIMULATION (python generator mirroring the ESP32 node of Project 1).

    pip install -r requirements.txt
    cd code
    python simulate_kitchen_data.py --days 7 --seed 42 --out ../data
    python ml_pipeline.py --data ../data/kitchen_telemetry.csv --out ../results

Outputs: results/results.json, results/figures/*.png (best_model.joblib ~75 MB is created locally).
