import os
import joblib
import pandas as pd

import django
from django.conf import settings

base_dir = settings.BASE_DIR

# Paths to models
SCORE_MODEL_PATH = os.path.join(base_dir, 'data_pipeline', 'models', 'score_predictor.pkl')
WIN_MODEL_PATH = os.path.join(base_dir, 'data_pipeline', 'models', 'win_predictor.pkl')

score_model = None
win_model = None

def load_models():
    global score_model, win_model
    try:
        if score_model is None:
            score_model = joblib.load(SCORE_MODEL_PATH)
        if win_model is None:
            win_model = joblib.load(WIN_MODEL_PATH)
    except Exception as e:
        print(f"Error loading models: {e}")

def run_predictions(batting_team, bowling_team, venue, current_score, overs, wickets, runs_last_5, target_score=None):
    load_models()
    
    # Feature Engineering
    balls_left = 120 - (int(overs) * 6 + (overs % 1) * 10)
    wickets_left = 10 - wickets
    crr = current_score / overs if overs > 0 else 0
    
    # Prepare DataFrame for score prediction
    df_score = pd.DataFrame([{
        'batting_team': batting_team,
        'bowling_team': bowling_team,
        'venue': venue,
        'current_score': current_score,
        'balls_left': balls_left,
        'wickets_left': wickets_left,
        'crr': crr,
        'runs_last_5': runs_last_5
    }])
    
    # Predict Score
    predicted_score = int(round(score_model.predict(df_score)[0]))
    
    # Use target_score if provided, otherwise use predicted_score
    target_to_use = target_score if target_score is not None else predicted_score
    
    # Prepare DataFrame for win prediction
    df_win = pd.DataFrame([{
        'batting_team': batting_team,
        'bowling_team': bowling_team,
        'venue': venue,
        'target': target_to_use,
        'current_score': current_score,
        'balls_left': balls_left,
        'wickets_left': wickets_left,
        'crr': crr
    }])
    
    # Predict Win Prob
    win_prob = win_model.predict_proba(df_win)[0][1] # Probability of winning (class 1)
    
    return {
        'predicted_score': predicted_score,
        'score_range': f"{predicted_score - 10} to {predicted_score + 10}",
        'win_probability': round(win_prob * 100, 2),
        'is_chasing': target_score is not None,
        'target_score': target_score
    }
